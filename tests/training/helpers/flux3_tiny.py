import json
from types import SimpleNamespace

import mlx.core as mx
import PIL.Image
from mlx import nn

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.training.lora.target_injector import inject_lora_targets
from mflux.models.common.training.state.training_spec import BlockRange, LoraTargetSpec
from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator
from mflux.models.flux3.model.flux3_text_encoder.prompt_encoder import Flux3PromptEncoder
from mflux.models.flux3.model.flux3_transformer.flux3_timestep_embedder import Flux3TimestepEmbedder
from mflux.models.flux3.model.flux3_transformer.flux3_transformer import Flux3Transformer
from mflux.models.flux3.variants.flux3_klein_core import _Flux3KleinCore


class Flux3Tiny:
    # The real Flux3Transformer at toy sizes: no weights and no downloads.
    IN_CHANNELS = 8
    JOINT_DIM = 16
    PARTS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out", "ff.linear_in", "ff.linear_out")

    @staticmethod
    def transformer(
        *,
        flow_map: bool = False,
        num_layers: int = 1,
        num_single_layers: int = 2,
        heads: int = 2,
        head_dim: int = 8,
        seed: int = 0,
    ) -> Flux3Transformer:
        mx.random.seed(seed)
        transformer = Flux3Transformer(
            in_channels=Flux3Tiny.IN_CHANNELS,
            cond_in_channels=Flux3Tiny.IN_CHANNELS,
            num_layers=num_layers,
            num_single_layers=num_single_layers,
            attention_head_dim=head_dim,
            num_attention_heads=heads,
            joint_attention_dim=Flux3Tiny.JOINT_DIM,
            timestep_channels=256,
            mlp_ratio=2.0,
            axes_dims_rope=(head_dim // 4,) * 4,
            flow_map=flow_map,
        )
        mx.eval(transformer.parameters())
        return transformer

    @staticmethod
    def targets(
        *,
        num_layers: int,
        num_single_layers: int,
        mode_rank: int = 4,
        mode_alpha: float | None = None,
        single_rank: int = 4,
        single_alpha: float | None = None,
    ) -> list[LoraTargetSpec]:
        groups = [
            ("mode_blocks.image.{block}", num_layers, mode_rank, mode_alpha),
            ("txt_mode_blocks.{block}", num_layers, mode_rank, mode_alpha),
            ("single_transformer_blocks.{block}", num_single_layers, single_rank, single_alpha),
        ]
        return [
            LoraTargetSpec(
                module_path=f"{prefix}.{part}", rank=rank, blocks=BlockRange(start=0, end=count), alpha=alpha
            )
            for prefix, count, rank, alpha in groups
            for part in Flux3Tiny.PARTS
        ]

    @staticmethod
    def inject(transformer: Flux3Transformer, targets: list[LoraTargetSpec], *, b_seed: int | None = None) -> None:
        inject_lora_targets(transformer, targets)
        if b_seed is not None:
            # A zero B gives zero lora_A gradients; a non-zero B makes every LoRA matrix observable.
            for index, lora in enumerate(Flux3Tiny.loras(transformer)):
                lora.lora_B = 0.05 * mx.random.normal(lora.lora_B.shape, key=mx.random.key(b_seed + index))
        mx.eval(transformer.parameters())

    @staticmethod
    def loras(module: nn.Module) -> list[LoRALinear]:
        return [child for _, child in module.named_modules() if isinstance(child, LoRALinear)]

    @staticmethod
    def inputs(*, height: int = 4, width: int = 4, text_tokens: int = 3, sigma: float = 0.625, seed: int = 1) -> dict:
        return {
            "hidden_states": mx.random.normal((1, height * width, Flux3Tiny.IN_CHANNELS), key=mx.random.key(seed)),
            "img_ids": Flux3LatentCreator.prepare_ids(height, width),
            "encoder_hidden_states": mx.random.normal(
                (1, text_tokens, Flux3Tiny.JOINT_DIM), key=mx.random.key(seed + 1)
            ),
            "txt_ids": Flux3PromptEncoder.prepare_text_ids(text_tokens),
            "timestep": mx.array([sigma], dtype=mx.float32),
        }

    @staticmethod
    def use_float32(monkeypatch) -> None:
        # Exact comparisons need float32 streams and timestep embeddings, as in the transformer parity test.
        monkeypatch.setattr(ModelConfig, "precision", mx.float32)
        monkeypatch.setattr(Flux3TimestepEmbedder, "EMBEDDING_DTYPE", mx.float32)


class Flux3TinyKlein(nn.Module):
    # Stands in for Flux3Klein around the tiny transformer. Previews go through the real
    # _Flux3KleinCore._encode_prompt, so they read and fill prompt_cache as production previews do.
    constructed = 0

    def __init__(self, *, model_config: ModelConfig, quantize: int | None = None, model_path: str | None = None):  # noqa: ARG002
        super().__init__()
        Flux3TinyKlein.constructed += 1
        self.model_config = model_config
        self.bits = quantize
        self.prompt_cache = {}
        self.tiling_config = None
        self.tokenizers = {"qwen3_vl": object()}
        self.vae = nn.Linear(2, 2)
        self.text_encoder = nn.Linear(2, 2)
        self.transformer = Flux3Tiny.transformer(flow_map=model_config.transformer_overrides.get("flow_map", True))
        self._generate_calls = []
        self._fail_generation = False

    def generate_image(self, **kwargs):
        self._generate_calls.append(kwargs)
        _Flux3KleinCore._encode_prompt(self, kwargs["prompt"])
        _Flux3KleinCore._encode_prompt(self, "")
        if self._fail_generation:
            raise RuntimeError("preview generation failed")
        return SimpleNamespace(image=PIL.Image.new("RGB", (kwargs["width"], kwargs["height"])))


class Flux3TinyEncoders:
    # Deterministic stand-ins for the VAE encoder and the Qwen3-VL prompt encoder, at the tiny model's widths.
    TEXT_TOKENS = 3

    @staticmethod
    def install(monkeypatch) -> None:
        monkeypatch.setattr(Flux3LatentCreator, "encode_tokens", staticmethod(Flux3TinyEncoders.encode_tokens))
        monkeypatch.setattr(Flux3PromptEncoder, "encode_prompt", staticmethod(Flux3TinyEncoders.encode_prompt))

    @staticmethod
    def encode_tokens(vae, image: mx.array, tiling_config=None) -> mx.array:  # noqa: ARG004
        # (B, 3, H, W) in [-1, 1] -> (B, h * w, 8): 16x16 patch means, so the latents follow the pixels.
        batch, _, height, width = image.shape
        h, w = height // 16, width // 16
        pooled = image.reshape(batch, 3, h, 16, w, 16).mean(axis=(3, 5)).transpose(0, 2, 3, 1).reshape(batch, h * w, 3)
        return mx.concatenate([pooled, -pooled, pooled[..., :2]], axis=-1).astype(mx.bfloat16)

    @staticmethod
    def encode_prompt(*, prompt: str, tokenizer, text_encoder) -> tuple[mx.array, mx.array]:  # noqa: ARG004
        if text_encoder is None:
            raise RuntimeError("the text encoder was released")
        value = (sum(map(ord, prompt)) % 97) / 97.0
        tokens = mx.full((1, Flux3TinyEncoders.TEXT_TOKENS, Flux3Tiny.JOINT_DIM), value, dtype=mx.bfloat16)
        return tokens, Flux3PromptEncoder.prepare_text_ids(Flux3TinyEncoders.TEXT_TOKENS)


class Flux3TinyRun:
    # A data folder and an mflux-train config for the tiny model (1 per-mode block, 2 single blocks).
    @staticmethod
    def write_config(
        tmp_path,
        *,
        model: str = "flux3-image-klein-base",
        timestep_type: str | None = "sigmoid",
        num_epochs: int = 2,
        save_frequency: int = 2,
        mode_lora: tuple[int, float] = (4, 8.0),
        single_lora: tuple[int, float] = (4, 2.0),
    ) -> str:
        data = tmp_path / "data"
        data.mkdir(exist_ok=True)
        for index in range(3):
            PIL.Image.new("RGB", (48, 32), (40 + 70 * index, 20 * index, 200 - 50 * index)).save(data / f"{index}.png")
            (data / f"{index}.txt").write_text(f"a tiny training caption {index}")
        # (rank, alpha) per block group; the defaults give alpha / rank ratios of 2.0 and 0.5.
        targets = [
            {"module_path": f"{prefix}.{part}", "blocks": {"start": 0, "end": end}, "rank": rank, "alpha": alpha}
            for prefix, end, (rank, alpha) in (
                ("mode_blocks.image.{block}", 1, mode_lora),
                ("txt_mode_blocks.{block}", 1, mode_lora),
                ("single_transformer_blocks.{block}", 2, single_lora),
            )
            for part in Flux3Tiny.PARTS
        ]
        config = {
            "model": model,
            "data": str(data),
            "seed": 3,
            "steps": 4,
            "guidance": 4.0,
            "gradient_checkpointing": True,
            "training_loop": {"num_epochs": num_epochs, "batch_size": 1, "timestep_type": timestep_type},
            "optimizer": {"name": "AdamW", "learning_rate": 1e-3, "optimizer_params": {"betas": [0.9, 0.95]}},
            "checkpoint": {"save_frequency": save_frequency, "output_path": str(tmp_path / "out")},
            "lora_layers": {"targets": targets},
        }
        path = tmp_path / "train.json"
        path.write_text(json.dumps(config))
        return str(path)

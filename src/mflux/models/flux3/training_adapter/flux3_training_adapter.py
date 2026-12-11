from __future__ import annotations

import json
import math
import random
import struct
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx import nn

from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.training.adapters.base import TrainingAdapter
from mflux.models.common.training.lora.path_util import expand_module_paths_from_targets, get_at_path, set_at_path
from mflux.models.common.training.state.training_spec import TrainingSpec
from mflux.models.common.training.utils import TrainingUtil
from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator
from mflux.models.flux3.model.flux3_text_encoder.prompt_encoder import Flux3PromptEncoder
from mflux.models.flux3.variants.txt2img.flux3_klein import Flux3Klein
from mflux.utils.image_util import ImageUtil
from mflux.utils.version_util import VersionUtil


class Flux3TrainingAdapter(TrainingAdapter):
    # Plain flow matching on the Base checkpoint: x = (1 - sigma) * clean + sigma * noise, the transformer takes sigma
    # itself as its timestep (text tokens sit at time 0) and predicts the velocity noise - clean.
    # Noise levels: "sigmoid" is sigmoid(N(0, 1)), ai-toolkit's default and so the recipe BFL publishes; "shift" is
    # the Diffusers trainer's uniform draw under FLUX 3's fixed shift of 6.93; "uniform" is U(0, 1).
    TIMESTEP_TYPES = (None, "sigmoid", "shift", "uniform")
    SIGMA_SHIFT = 6.93
    # The transformer rounds its timestep to bfloat16, so sigma is rounded as well and one value drives both the
    # interpolation and the timestep. 1e-3 itself rounds down; this is the smallest bfloat16 value above it.
    SIGMA_MIN = 0.001007080078125
    SIGMA_MAX = 1.0
    # Training uses unquantized, 4-bit or 8-bit weights.
    SUPPORTED_BITS = (None, 4, 8)
    # LoRAs are saved under the BFL names that ComfyUI and ai-toolkit write; Flux3LoRAMapping reads them back.
    KEY_PREFIX = "diffusion_model."
    BLOCK_GROUPS = (
        ("mode_blocks.image.", "content_mode_blocks.image."),
        ("mode_blocks.image_cond.", "content_mode_blocks.image_cond."),
        ("txt_mode_blocks.", "txt_mode_blocks."),
        ("single_transformer_blocks.", "single_blocks."),
    )
    BLOCK_PARTS = {
        "attn.to_q": "q_proj",
        "attn.to_k": "k_proj",
        "attn.to_v": "v_proj",
        "attn.to_out": "attn_out",
        "ff.linear_in": "mlp_in",
        "ff.linear_out": "mlp_out",
    }
    GLOBAL_NAMES = {
        "context_embedder": "txt_in",
        "timestep_embedder.linear_1": "time_in.in_layer",
        "timestep_embedder.linear_2": "time_in.out_layer",
        "proj_out": "final_layer.image.linear",
        "norm_out.linear": "final_layer.image.adaLN_modulation.1",
        "x_embedders.image": "emb_in.image",
        "x_embedders.image_cond": "emb_in.image_cond",
        **{
            f"{stream}.{mode}.linear": f"{stream}.{mode}.lin"
            for stream in ("early_stream_modulations", "single_stream_modulations")
            for mode in ("image", "image_cond", "txt")
        },
    }
    # BFL stores the final modulation as (shift, scale) and MFLUX as (scale, shift), so its up rows swap halves.
    SWAPPED_UP = ("norm_out.linear",)
    # Other tools read the fp32 alpha. Resume needs the exact training scale: alpha / rank rebuilt from an fp32
    # alpha differs for decimal alphas (1.3 / 3), and so would every gradient after it.
    SCALES_METADATA_KEY = "mflux_lora_scales"

    def __init__(self, *, model_config: ModelConfig, quantize: int | None, model_path: str | None = None):
        Flux3TrainingAdapter._require_base(model_config)
        self._model_config = model_config
        self._flux3 = Flux3Klein(model_config=model_config, quantize=quantize, model_path=model_path)
        Flux3TrainingAdapter._require_supported_bits(self._flux3.bits)
        self._guidance: float | None = None
        self._timestep_type: str | None = None
        self._preview_embeds: dict[str, tuple[mx.array, mx.array]] = {}

    @staticmethod
    def validate_spec(training_spec: TrainingSpec, model_config: ModelConfig) -> None:
        # Called before any weights load, so a wrong config fails in seconds.
        Flux3TrainingAdapter._require_base(model_config)
        loop = training_spec.training_loop
        if loop.timestep_low != 0 or loop.timestep_high is not None:
            raise ValueError("FLUX 3 samples continuous noise levels. Remove timestep_low and timestep_high.")
        timestep_type = loop.timestep_type
        if timestep_type not in Flux3TrainingAdapter.TIMESTEP_TYPES:
            raise ValueError(
                f"FLUX 3 training supports timestep_type 'sigmoid' (default), 'shift' or 'uniform'; got {timestep_type!r}."
            )
        Flux3TrainingAdapter._require_supported_bits(training_spec.quantize)

    def model(self):
        return self._flux3

    def transformer(self):
        return self._flux3.transformer

    def create_config(self, training_spec: TrainingSpec, *, width: int, height: int) -> Config:
        self._guidance = training_spec.guidance
        self._timestep_type = training_spec.training_loop.timestep_type
        return Config(
            model_config=self._model_config,
            num_inference_steps=training_spec.steps,
            width=width,
            height=height,
            guidance=training_spec.guidance,
        )

    def freeze_base(self) -> None:
        self._flux3.vae.freeze()
        self._flux3.transformer.freeze()
        if self._flux3.text_encoder is not None:  # gone after release_text_encoder
            self._flux3.text_encoder.freeze()

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self._flux3.transformer.gradient_checkpointing = enabled

    def sample_sigma(self, *, rng: random.Random, image_seq_len: int) -> float:  # noqa: ARG002
        if self._timestep_type == "shift":
            u = rng.random()
            sigma = Flux3TrainingAdapter.SIGMA_SHIFT * u / (1.0 + (Flux3TrainingAdapter.SIGMA_SHIFT - 1.0) * u)
        elif self._timestep_type == "uniform":
            sigma = rng.random()
        else:
            # sigmoid(z) written with tanh, which cannot overflow for any draw
            sigma = 0.5 * (1.0 + math.tanh(0.5 * rng.gauss(0.0, 1.0)))
        sigma = Flux3TrainingAdapter._bfloat16(sigma)
        return min(max(sigma, Flux3TrainingAdapter.SIGMA_MIN), Flux3TrainingAdapter.SIGMA_MAX)

    def encode_data(
        self,
        *,
        data_id: int,  # noqa: ARG002
        image_path: Path,
        prompt: str,
        width: int,
        height: int,
        input_image_path: Path | None = None,  # noqa: ARG002
    ) -> tuple[mx.array, Any]:
        image = ImageUtil.scale_to_dimensions(
            image=ImageUtil.load_image(image_path).convert("RGB"),
            target_width=width,
            target_height=height,
        )
        tokens = Flux3LatentCreator.encode_tokens(
            self._flux3.vae, ImageUtil.to_array(image), tiling_config=self._flux3.tiling_config
        )
        clean_latents = tokens.astype(mx.float32)
        # Encoded directly, not through the model's prompt cache, which stays empty during training.
        prompt_embeds, text_ids = self._encode_prompt(prompt)
        img_ids = Flux3LatentCreator.prepare_ids(*Flux3LatentCreator.latent_shape(height, width))
        mx.eval(clean_latents, prompt_embeds, text_ids, img_ids)
        return clean_latents, {"prompt_embeds": prompt_embeds, "text_ids": text_ids, "img_ids": img_ids}

    def predict_noise(self, *, t: int, latents_t: mx.array, sigmas: mx.array, cond: Any, config: Config) -> mx.array:  # noqa: ARG002
        velocity = self._flux3.transformer(
            hidden_states=latents_t,
            img_ids=cond["img_ids"],
            encoder_hidden_states=cond["prompt_embeds"],
            txt_ids=cond["text_ids"],
            timestep=sigmas[t].reshape(1),
        )
        return velocity.astype(mx.float32)

    def release_text_encoder(self, training_spec: TrainingSpec) -> bool:
        # Previews need their prompts and "", the unconditional prompt of the Base model's classifier-free
        # guidance. Without previews nothing more is encoded.
        prompts = [] if training_spec.monitoring is None else [*training_spec.monitoring.preview_prompts, ""]
        self._preview_embeds = {prompt: self._encode_prompt(prompt) for prompt in dict.fromkeys(prompts)}
        # Evaluated first: lazy results would keep the encoder's weights alive.
        mx.eval(self._preview_embeds)
        self._flux3.text_encoder = None
        return True

    def generate_preview_image(
        self,
        *,
        seed: int,
        prompt: str,
        width: int,
        height: int,
        steps: int,
        image_paths: list[Path | str] | None = None,  # noqa: ARG002
    ):
        if self._flux3.text_encoder is None:
            if prompt not in self._preview_embeds:
                raise ValueError(f"Preview prompt was not encoded before the text encoder was released: {prompt!r}")
            self._flux3.prompt_cache = dict(self._preview_embeds)
        try:
            image = self._flux3.generate_image(
                seed=seed,
                prompt=prompt,
                num_inference_steps=steps,
                height=height,
                width=width,
                guidance=self._guidance,
            )
        finally:
            # MLX leaves the cache's tuples out of the parameters, but it stays empty during training anyway, so
            # no cached array can ever join the optimized ones.
            self._flux3.prompt_cache = {}
        return image.image

    def save_lora_adapter(self, *, path: Path, training_spec: TrainingSpec) -> None:
        weights: dict[str, mx.array] = {}
        scales: dict[str, float] = {}
        for module_path, _, _ in expand_module_paths_from_targets(training_spec.lora_layers.targets):
            lora = TrainingUtil.get_train_lora(self._flux3.transformer, module_path)
            key = Flux3TrainingAdapter.KEY_PREFIX + Flux3TrainingAdapter._bfl_path(module_path)
            up = mx.transpose(lora.lora_B)
            if module_path in Flux3TrainingAdapter.SWAPPED_UP:
                up = Flux3TrainingAdapter._swap_halves(up)
            weights[f"{key}.lora_A.weight"] = mx.transpose(lora.lora_A)
            weights[f"{key}.lora_B.weight"] = up
            weights[f"{key}.alpha"] = mx.array(lora.scale * lora.lora_A.shape[1], dtype=mx.float32)
            scales[key] = float(lora.scale)
        mx.save_safetensors(
            str(path),
            weights,
            metadata={
                "mflux_version": VersionUtil.get_mflux_version(),
                "model": training_spec.model,
                "format": "flux3-bfl-lora",
                "timestep_type": training_spec.training_loop.timestep_type or "sigmoid",
                # json writes floats in their shortest round-trip form, so the scales come back exactly
                Flux3TrainingAdapter.SCALES_METADATA_KEY: json.dumps(scales),
            },
        )

    def load_lora_adapter(self, *, path: str | Path) -> None:
        # Resume: A, B and each module's own training scale come back exactly. The generic loader folds the scale
        # into B instead, which keeps the output but changes the gradients, and so every later optimizer step.
        weights, metadata = mx.load(str(path), return_metadata=True)
        exact_scales = json.loads(metadata.get(Flux3TrainingAdapter.SCALES_METADATA_KEY, "{}"))
        for key in sorted(k for k in weights if k.endswith(".lora_A.weight")):
            base_key = key.removesuffix(".lora_A.weight")
            module_path = Flux3TrainingAdapter._mlx_path(base_key.removeprefix(Flux3TrainingAdapter.KEY_PREFIX))
            linear = get_at_path(self._flux3.transformer, module_path)
            if not isinstance(linear, (nn.Linear, nn.QuantizedLinear)):
                raise ValueError(f"Cannot resume the LoRA at {module_path}: found {type(linear).__name__}")
            up = weights[f"{base_key}.lora_B.weight"]
            if module_path in Flux3TrainingAdapter.SWAPPED_UP:
                up = Flux3TrainingAdapter._swap_halves(up)
            lora_a = mx.transpose(weights[key])
            rank = lora_a.shape[1]
            # Files without the exact scales (other tools, earlier saves) fall back to the fp32 alpha.
            scale = exact_scales.get(base_key, float(weights[f"{base_key}.alpha"].item()) / rank)
            lora = LoRALinear.from_linear(linear, r=rank, scale=scale)
            lora.lora_A = lora_a
            lora.lora_B = mx.transpose(up)
            lora._mflux_lora_role = "train"
            set_at_path(self._flux3.transformer, module_path, lora)

    def load_training_adapter(self, *, path: str | Path, scale: float = 1.0) -> None:  # noqa: ARG002
        raise ValueError("FLUX 3 training does not use an assistant adapter.")

    def _encode_prompt(self, prompt: str) -> tuple[mx.array, mx.array]:
        return Flux3PromptEncoder.encode_prompt(
            prompt=prompt,
            tokenizer=self._flux3.tokenizers["qwen3_vl"],
            text_encoder=self._flux3.text_encoder,
        )

    @staticmethod
    def _require_base(model_config: ModelConfig) -> None:
        if model_config.transformer_overrides.get("flow_map", True):
            raise ValueError(
                "FLUX 3 training needs the Base checkpoint (flux3-image-klein-base); "
                "load the trained LoRA into the distilled model for inference."
            )

    @staticmethod
    def _require_supported_bits(bits: int | None) -> None:
        if bits not in Flux3TrainingAdapter.SUPPORTED_BITS:
            raise ValueError(
                f"FLUX 3 training does not support {bits}-bit weights yet; use 4-bit, 8-bit or unquantized weights."
            )

    @staticmethod
    def _bfloat16(value: float) -> float:
        # Round to the nearest bfloat16 (ties to even) through the float32 bit pattern, without a GPU sync.
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        return struct.unpack("<f", struct.pack("<I", bits))[0]

    @staticmethod
    def _bfl_path(module_path: str) -> str:
        if module_path in Flux3TrainingAdapter.GLOBAL_NAMES:
            return Flux3TrainingAdapter.GLOBAL_NAMES[module_path]
        for mlx_prefix, bfl_prefix in Flux3TrainingAdapter.BLOCK_GROUPS:
            block, _, part = module_path.removeprefix(mlx_prefix).partition(".")
            if module_path.startswith(mlx_prefix) and block.isdigit() and part in Flux3TrainingAdapter.BLOCK_PARTS:
                return f"{bfl_prefix}{block}.{Flux3TrainingAdapter.BLOCK_PARTS[part]}"
        raise ValueError(f"No BFL/ComfyUI name for the FLUX 3 LoRA target {module_path}")

    @staticmethod
    def _mlx_path(bfl_path: str) -> str:
        for mlx_path, bfl_name in Flux3TrainingAdapter.GLOBAL_NAMES.items():
            if bfl_name == bfl_path:
                return mlx_path
        for mlx_prefix, bfl_prefix in Flux3TrainingAdapter.BLOCK_GROUPS:
            block, _, part = bfl_path.removeprefix(bfl_prefix).partition(".")
            if bfl_path.startswith(bfl_prefix) and block.isdigit():
                for mlx_part, bfl_part in Flux3TrainingAdapter.BLOCK_PARTS.items():
                    if bfl_part == part:
                        return f"{mlx_prefix}{block}.{mlx_part}"
        raise ValueError(f"Not a FLUX 3 LoRA key written by this trainer: {bfl_path}")

    @staticmethod
    def _swap_halves(tensor: mx.array) -> mx.array:
        half = tensor.shape[0] // 2
        return mx.concatenate([tensor[half:], tensor[:half]], axis=0)

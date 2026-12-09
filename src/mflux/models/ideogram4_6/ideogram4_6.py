import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from PIL import Image

from mflux.models.common.resolution.path_resolution import PathResolution
from mflux.models.common.tokenizer import TokenizerLoader
from mflux.models.common.vae.block_decoder import VAEBlockDecoder
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.common.weights.saving.model_saver import ModelSaver
from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.models.ideogram4.latent_creator import Ideogram4LatentCreator
from mflux.models.ideogram4.model.ideogram4_scheduler.scheduler import Ideogram4LogitNormalSchedule
from mflux.models.ideogram4.model.ideogram4_text_encoder.text_encoder import Ideogram4TextEncoder
from mflux.models.ideogram4_6.snapback import diff_snapback
from mflux.models.ideogram4_6.transformer import (
    LLM_TOKEN,
    OUTPUT_IMAGE,
    REFERENCE_LATENT,
    Ideogram46Config,
    Ideogram46Transformer,
)
from mflux.models.ideogram4_6.weight_definition import Ideogram46WeightDefinition

IMAGE_POSITION_OFFSET = 65536
PATCH = 2
REF_PATCH = 4
AE_SCALE = 8
MAX_REFERENCE_PIXELS = 4096 * 4096
MAX_REFERENCE_TOKENS = 20480


class Ideogram46TextEncoder(Ideogram4TextEncoder):
    # Ideogram 4.6 ships the Qwen3-VL-8B text tower in bf16; only the projection class differs from 4.0.
    def __init__(self, **kwargs):
        Qwen3TextEncoder.__init__(self, **kwargs, linear_class=nn.Linear)


class Ideogram46(nn.Module):
    def __init__(
        self,
        model_path: str = "ideogram-ai/Ideogram-4.6-dev",
        quantize: int | None = None,
        low_memory: bool = False,
    ):
        # low_memory keeps the text encoder off the GPU between prompts: it is loaded for each new prompt,
        # run once, and freed before denoising, so peak memory is the larger of the two models, not their sum.
        super().__init__()
        self.root = PathResolution.resolve(path=model_path, patterns=Ideogram46WeightDefinition.get_download_patterns())
        self.quantize = quantize
        self.low_memory = low_memory
        if low_memory:
            mx.set_cache_limit(2 * 2**30)  # freed text-encoder buffers would otherwise stay cached next to the transformer
        self.prompt_cache: dict[tuple, mx.array] = {}
        self.tokenizers = TokenizerLoader.load_all(Ideogram46WeightDefinition.get_tokenizers(), str(self.root))
        self.vae = Flux2VAE()
        self.vae.decode_mode = VAEBlockDecoder.FULL_PRECISION
        self.transformer = Ideogram46Transformer(_transformer_config(self.root / "transformer" / "config.json"))
        models = {"vae": self.vae, "transformer": self.transformer}
        if not low_memory:
            self.text_encoder = self._new_text_encoder()
            models["text_encoder"] = self.text_encoder
        self.bits = self._load(models)
        self.latent_shift, self.latent_scale = Ideogram4LatentCreator.get_latent_norm()

    def _new_text_encoder(self) -> "Ideogram46TextEncoder":
        return Ideogram46TextEncoder(**_text_encoder_kwargs(self.root / "text_encoder" / "config.json"))

    def _load(self, models: dict[str, nn.Module]) -> int | None:
        names = frozenset(models)  # never close over the modules: mflux may keep the definition class alive

        class Subset(Ideogram46WeightDefinition):
            @staticmethod
            def get_components():
                return [c for c in Ideogram46WeightDefinition.get_components() if c.name in names]

        weights = WeightLoader.load(weight_definition=Subset, model_path=str(self.root))
        bits = WeightApplier.apply_and_quantize(
            weights=weights, quantize_arg=self.quantize, weight_definition=Subset, models=models
        )
        del weights
        mx.eval([m.parameters() for m in models.values()])
        mx.clear_cache()
        return bits

    def save_model(self, base_path: str) -> None:
        ModelSaver.save_model(
            model=self, bits=self.bits, base_path=base_path, weight_definition=Ideogram46WeightDefinition
        )
        for name in ("model_index.json", "transformer/config.json", "text_encoder/config.json", "vae/config.json"):
            target = Path(base_path) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((self.root / name).read_bytes())

    def generate_image(
        self,
        prompt: str,
        *,
        seed: int,
        reference_images: list[Image.Image] | None = None,
        width: int | None = None,
        height: int | None = None,
        num_steps: int = 12,
        mu: float = 1.25,
        std: float = 2.25,
        alpha: float = 0.25,
        snapback: bool = True,
    ) -> Image.Image:
        references = [image.convert("RGB") for image in reference_images or []]
        output_size = None
        if width is None and height is None:
            if not references:
                raise ValueError("width and height are required without reference images")
            output_size = references[0].size
            width, height = snap_reference_size(output_size)
        if width is None or height is None:
            raise ValueError("pass both width and height, or neither")
        if width % (PATCH * AE_SCALE) or height % (PATCH * AE_SCALE):
            raise ValueError(f"width and height must be multiples of {PATCH * AE_SCALE}; got {width}x{height}")

        inputs = self.build_inputs(prompt, references, height=height, width=width)
        text = self.encode_text(inputs, prompt)
        num_text = text.shape[1]
        # Only text rows carry conditioning; every other row of the projection is masked to zero.
        embedded = self.transformer.embed_llm(text, inputs["indicator"][:, :num_text])
        rest = inputs["token_ids"].shape[1] - num_text
        llm_embedding = mx.concatenate([embedded, mx.zeros((1, rest, embedded.shape[-1]), dtype=embedded.dtype)], axis=1)
        mx.eval(llm_embedding)
        mx.random.seed(seed)
        z = mx.random.normal((1, inputs["num_image_tokens"], self.transformer.config.in_channels), dtype=mx.float32)
        padding = mx.zeros((1, inputs["cond_len"], z.shape[-1]), dtype=mx.float32)

        schedule = schedule_for_resolution(height, width, mu=mu, std=std, alpha=alpha)
        intervals = np.linspace(0.0, 1.0, num_steps + 1, dtype=np.float32)
        t_values, s_values = schedule(intervals[1:]), schedule(intervals[:-1])

        def velocity(z: mx.array, t: mx.array) -> mx.array:
            out = self.transformer(
                llm_embedding=llm_embedding,
                x=mx.concatenate([padding, z], axis=1),
                ref_latents=inputs["ref_latents"],
                t=t,
                position_ids=inputs["position_ids"],
                segment_ids=inputs["segment_ids"],
                indicator=inputs["indicator"],
            )
            return out[:, inputs["cond_len"] :]

        velocity = mx.compile(velocity)
        for i in range(num_steps - 1, -1, -1):
            t = mx.full((1,), float(t_values[i]), dtype=mx.float32)
            z = z + velocity(z, t) * float(s_values[i] - t_values[i])
            mx.eval(z)

        image = self.decode(z, inputs["grid_h"], inputs["grid_w"])
        if output_size is not None and output_size != image.size:
            image = image.resize(output_size, Image.Resampling.BICUBIC)
        if snapback and references and image.size == references[0].size:
            image = diff_snapback(image, references[0])
        return image

    def tokenize(self, prompt: str, *, add_generation_prompt: bool) -> np.ndarray:
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        ids = self.tokenizers["ideogram4_6"].tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) > 2048:
            raise ValueError(f"prompt has {len(ids)} tokens, exceeds 2048")
        return np.asarray(ids, dtype=np.int64)

    def build_inputs(self, prompt: str, references: list[Image.Image], *, height: int, width: int) -> dict:
        tokens = self.tokenize(prompt, add_generation_prompt=not references)
        num_text = len(tokens)
        ref_z, ref_pos = self.encode_references(references, start_position=num_text)
        num_ref = 0 if ref_z is None else ref_z.shape[0]
        grid_h, grid_w = height // (PATCH * AE_SCALE), width // (PATCH * AE_SCALE)
        cond_len = num_text + num_ref
        total = cond_len + grid_h * grid_w

        text_pos = np.repeat(np.arange(num_text, dtype=np.int64)[:, None], 3, axis=1)
        h_idx, w_idx = np.divmod(np.arange(grid_h * grid_w, dtype=np.int64), grid_w)
        image_pos = np.stack([np.zeros_like(h_idx), h_idx, w_idx], axis=1) + IMAGE_POSITION_OFFSET

        token_ids = np.zeros((1, total), dtype=np.int64)
        token_ids[0, :num_text] = tokens
        text_position_ids = np.zeros((1, total, 3), dtype=np.int64)
        text_position_ids[0, :num_text] = text_pos
        position_ids = np.concatenate([text_pos, *([ref_pos] if num_ref else []), image_pos])[None]
        indicator = np.full((1, total), OUTPUT_IMAGE, dtype=np.int64)
        indicator[0, :num_text] = LLM_TOKEN
        indicator[0, num_text:cond_len] = REFERENCE_LATENT
        ref_latents = mx.zeros((1, total, self.transformer.config.ref_in_channels), dtype=mx.float32)
        if num_ref:
            ref_latents = mx.concatenate(
                [ref_latents[:, :num_text], ref_z[None], ref_latents[:, cond_len:]], axis=1
            )
        return {
            "token_ids": mx.array(token_ids, dtype=mx.int32),
            "text_position_ids": mx.array(text_position_ids, dtype=mx.int32),
            "position_ids": mx.array(position_ids, dtype=mx.int32),
            "segment_ids": mx.ones((1, total), dtype=mx.int32),
            "indicator": mx.array(indicator, dtype=mx.int32),
            "ref_latents": ref_latents,
            "num_image_tokens": grid_h * grid_w,
            "grid_h": grid_h,
            "grid_w": grid_w,
            "cond_len": cond_len,
            "num_ref_tokens": num_ref,
        }

    def encode_text(self, inputs: dict, prompt: str) -> mx.array:
        num_text = inputs["cond_len"] - inputs["num_ref_tokens"]
        key = (prompt, num_text)
        if key in self.prompt_cache:
            return self.prompt_cache[key]
        text_encoder = self.text_encoder if not self.low_memory else self._new_text_encoder()
        if self.low_memory:
            self._load({"text_encoder": text_encoder})
        attention_mask = (inputs["indicator"] == LLM_TOKEN).astype(mx.int32)
        # Text tokens come first and attend causally, so encoding the text alone gives the same features.
        embeds = text_encoder.get_prompt_embeds(
            input_ids=inputs["token_ids"][:, :num_text],
            attention_mask=attention_mask[:, :num_text],
            position_ids=inputs["text_position_ids"][:, :num_text, 0],
        ).astype(mx.float32)
        mx.eval(embeds)
        if self.low_memory:
            del text_encoder
            mx.clear_cache()
        self.prompt_cache[key] = embeds
        return embeds

    def encode_references(self, images: list[Image.Image], *, start_position: int):
        if not images:
            return None, None
        sizes = [snap_reference_size(image.size) for image in images]
        side = AE_SCALE * REF_PATCH
        if sum((w // side) * (h // side) for w, h in sizes) > MAX_REFERENCE_TOKENS:
            raise ValueError(f"reference images need more than {MAX_REFERENCE_TOKENS} tokens at sizes {sizes}")
        latents, blocks, next_start = [], [], 0
        for image, size in zip(images, sizes):
            if size != image.size:
                image = image.resize(size, Image.Resampling.BICUBIC)
            z, grid_h, grid_w = self.encode_reference(image)
            latents.append(z)
            # Qwen-VL mRoPE over [vision_start, image tokens] per reference, as in the reference pipeline.
            offset = next_start + 1
            h_idx, w_idx = np.divmod(np.arange(grid_h * grid_w, dtype=np.int64), grid_w)
            blocks.append(np.stack([np.zeros_like(h_idx), h_idx, w_idx], axis=1) + offset)
            next_start = offset + max(grid_h, grid_w)
        pos = np.concatenate(blocks)
        return mx.concatenate(latents, axis=0), pos - pos.min() + start_position

    def encode_reference(self, image: Image.Image) -> tuple[mx.array, int, int]:
        x = mx.array(np.asarray(image, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
        z = self.vae.encode(x)
        c = z.shape[1]
        _, _, lh, lw = z.shape
        # Normalize per (2x2 patch slot, channel), the layout the latent statistics are stored in.
        shift = self.latent_shift.reshape(PATCH, PATCH, c).transpose(2, 0, 1)
        scale = self.latent_scale.reshape(PATCH, PATCH, c).transpose(2, 0, 1)
        reps = (1, lh // PATCH, lw // PATCH)
        z = (z - mx.tile(shift, reps)[None]) / mx.tile(scale, reps)[None]
        gh, gw = lh // REF_PATCH, lw // REF_PATCH
        z = z.reshape(1, c, gh, REF_PATCH, gw, REF_PATCH).transpose(0, 2, 4, 3, 5, 1)
        return z.reshape(gh * gw, c * REF_PATCH * REF_PATCH), gh, gw

    def decode(self, z: mx.array, grid_h: int, grid_w: int) -> Image.Image:
        z = z * self.latent_scale + self.latent_shift
        c = z.shape[-1] // (PATCH * PATCH)
        z = z.reshape(1, grid_h, grid_w, PATCH, PATCH, c).transpose(0, 5, 1, 3, 2, 4)
        z = z.reshape(1, c, grid_h * PATCH, grid_w * PATCH)
        decoded = self.vae.decode(z)
        decoded = mx.round((mx.clip(decoded, -1.0, 1.0) + 1.0) * 127.5).astype(mx.uint8)
        return Image.fromarray(np.array(decoded[0].transpose(1, 2, 0)))


def snap_reference_size(size: tuple[int, int]) -> tuple[int, int]:
    side = AE_SCALE * REF_PATCH
    width, height = size
    scale = min(1.0, (MAX_REFERENCE_PIXELS / float(width * height)) ** 0.5)
    return max(side, int(width * scale) // side * side), max(side, int(height * scale) // side * side)


def schedule_for_resolution(height: int, width: int, *, mu: float, std: float, alpha: float):
    mean = mu + alpha * np.log(height * width / (512 * 512))
    return Ideogram4LogitNormalSchedule(mean=float(mean), std=std)


def _transformer_config(path: Path) -> Ideogram46Config:
    c = json.loads(path.read_text())
    return Ideogram46Config(
        emb_dim=c["num_attention_heads"] * c["attention_head_dim"],
        num_layers=c["num_layers"],
        num_heads=c["num_attention_heads"],
        intermediate_size=c["intermediate_size"],
        adanln_dim=c["adaln_dim"],
        in_channels=c["in_channels"],
        ref_in_channels=c["ref_in_channels"],
        llm_features_dim=c["llm_features_dim"],
        rope_theta=c["rope_theta"],
        mrope_section=tuple(c["mrope_section"]),
        norm_eps=c["norm_eps"],
    )


def _text_encoder_kwargs(path: Path) -> dict:
    t = json.loads(path.read_text())["text_config"]
    return {
        "vocab_size": t["vocab_size"],
        "hidden_size": t["hidden_size"],
        "num_hidden_layers": t["num_hidden_layers"],
        "num_attention_heads": t["num_attention_heads"],
        "num_key_value_heads": t["num_key_value_heads"],
        "intermediate_size": t["intermediate_size"],
        "max_position_embeddings": t["max_position_embeddings"],
        "rope_theta": float(t["rope_parameters"]["rope_theta"]),
        "rms_norm_eps": t["rms_norm_eps"],
        "head_dim": t["head_dim"],
    }

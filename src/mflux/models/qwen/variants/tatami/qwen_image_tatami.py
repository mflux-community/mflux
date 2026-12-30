"""Pure Apple Silicon MLX runner and CLI for Comfy-Org/Comfy-Tatami on mflux.

Reuses mflux's QwenTransformer, QwenVAE, WeightLoader, WeightApplier, QwenWeightMapping,
QwenLoRAMapping, and QwenLatentCreator without running the Qwen2.5-VL 7B text encoder.
"""

from __future__ import annotations

import argparse
import gc
import json
import struct
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.qwen.latent_creator.qwen_latent_creator import QwenLatentCreator
from mflux.models.qwen.model.qwen_transformer.qwen_transformer import QwenTransformer
from mflux.models.qwen.model.qwen_transformer.qwen_transformer_block import QwenTransformerBlock
from mflux.models.qwen.variants.tatami.lora_manager import HotSwapLoRAManager
from mflux.models.qwen.variants.tatami.marigold_v2 import marigold_v2_postprocess
from mflux.models.qwen.variants.tatami.torus_attention import make_torus_attention_call
from mflux.models.qwen.variants.tatami.vae_utils import decode_latent_vae, encode_image_vae, load_marigold_vae
from mflux.models.qwen.weights.qwen_weight_definition import QwenWeightDefinition

MAP_SPECS: dict[str, dict[str, str]] = {
    "basecolor": {
        "lora": "loras/comfy_tatami_basecolor.safetensors",
        "vae": "vae/marigold_v2_albedo_vae.safetensors",
        "cond": "embeddings/marigold_v2_albedo_conditioning.safetensors",
        "vae_group": "albedo",
        "postprocess": "albedo",
        "mode": "rgb8",
    },
    "roughness": {
        "lora": "loras/comfy_tatami_roughness.safetensors",
        "vae": "vae/marigold_v2_albedo_vae.safetensors",
        "cond": "embeddings/marigold_v2_albedo_conditioning.safetensors",
        "vae_group": "albedo",
        "postprocess": "none",
        "mode": "gray8",
    },
    "height": {
        "lora": "loras/comfy_tatami_height.safetensors",
        "vae": "vae/marigold_v2_depth_log_stage2_vae.safetensors",
        "cond": "embeddings/marigold_v2_depth_conditioning.safetensors",
        "vae_group": "depth",
        "postprocess": "depth",
        "mode": "gray16",
    },
    "ao": {
        "lora": "loras/comfy_tatami_ao.safetensors",
        "vae": "vae/marigold_v2_depth_log_stage2_vae.safetensors",
        "cond": "embeddings/marigold_v2_depth_conditioning.safetensors",
        "vae_group": "depth",
        "postprocess": "none",
        "mode": "gray8",
    },
    "normal": {
        "lora": "loras/comfy_tatami_normal.safetensors",
        "vae": "vae/marigold_v2_normals_vae.safetensors",
        "cond": "embeddings/marigold_v2_normals_conditioning.safetensors",
        "vae_group": "normals",
        "postprocess": "normals",
        "mode": "rgb8",
    },
}

DEFAULT_MAPS = ("basecolor", "roughness", "height", "ao", "normal")


def _read_safetensors_keys(shard_path: Path, keys: list[str]) -> dict[str, mx.array]:
    """Read only requested tensor keys from a safetensors shard (supports BF16/U32/F16/F32)."""
    dtype_map = {
        "U32": (np.uint32, mx.uint32),
        "U16": (np.uint16, mx.uint16),
        "F32": (np.float32, mx.float32),
        "F16": (np.float16, mx.float16),
        "BF16": (np.uint16, mx.bfloat16),
    }
    out: dict[str, mx.array] = {}
    with shard_path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_len).decode("utf-8"))
        data_base = 8 + header_len
        for key in keys:
            meta = header[key]
            np_dt, mx_dt = dtype_map[meta["dtype"]]
            start, end = meta["data_offsets"]
            fh.seek(data_base + start)
            raw = fh.read(end - start)
            arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(meta["shape"])
            if meta["dtype"] == "BF16":
                out[key] = mx.array(arr).view(mx.bfloat16)
            else:
                out[key] = mx.array(arr).astype(mx_dt)
    return out


def patch_img_mod_linear_from_q8(transformer: QwenTransformer, q8_transformer_dir: Path) -> int:
    """Lazily replace the 60 ``img_mod_linear`` layers from 8-bit shards without loading full q8.

    Preserves 4-bit storage on all remaining layers to avoid uniform 4-bit stripe collapse.
    """
    index_path = q8_transformer_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing safetensors index: {index_path}")
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    shard_to_keys: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        if "img_mod_linear" in key or "img_mod.1" in key:
            shard_to_keys.setdefault(shard, []).append(key)

    grouped: dict[int, dict[str, mx.array]] = {}
    for shard, keys in sorted(shard_to_keys.items()):
        tensors = _read_safetensors_keys(q8_transformer_dir / shard, keys)
        for key, tensor in tensors.items():
            parts = key.split(".")
            block_idx = int(parts[1])
            grouped.setdefault(block_idx, {})[parts[-1]] = tensor

    for block_idx, leaves in sorted(grouped.items()):
        lin = transformer.transformer_blocks[block_idx].img_mod_linear
        if "weight" in leaves:
            lin.weight = leaves["weight"]
        if "scales" in leaves:
            lin.scales = leaves["scales"]
        if "biases" in leaves:
            lin.biases = leaves["biases"]
        if hasattr(lin, "bits"):
            lin.bits = 8
        mx.eval(lin.weight, lin.scales, lin.biases)
    gc.collect()
    mx.clear_cache()
    return len(grouped)


def load_transformer_only(
    model_root: Path,
    norm_out_bias_bin: Path | None = None,
    hybrid_q8_mod_path: Path | None = None,
) -> QwenTransformer:
    """Load only the quantized Qwen-Image-Edit transformer (skips 7B text encoder)."""
    components = {c.name: c for c in QwenWeightDefinition.get_components()}
    loaded = WeightLoader.load_single_local(component=components["transformer"], root_path=model_root)
    transformer = QwenTransformer()
    WeightApplier.apply_and_quantize(
        weights=loaded,
        quantize_arg=None,
        weight_definition=QwenWeightDefinition,
        models={"transformer": transformer},
    )
    if (
        norm_out_bias_bin is not None
        and norm_out_bias_bin.exists()
        and int(mx.sum(transformer.norm_out.linear.bias != 0)) == 0
    ):
        raw_b = np.frombuffer(norm_out_bias_bin.read_bytes(), dtype=np.uint16)
        bias_f32 = (raw_b.astype(np.uint32) << 16).view(np.float32)
        transformer.norm_out.linear.bias = mx.array(bias_f32).astype(mx.bfloat16)
    if hybrid_q8_mod_path is not None:
        patch_img_mod_linear_from_q8(transformer, hybrid_q8_mod_path)
    mx.eval(transformer.parameters())
    return transformer


def forward_transformer_tatami(
    transformer: QwenTransformer,
    packed_latents: mx.array,
    cond_embeds: mx.array,
    height: int,
    width: int,
    tiling: tuple[bool, bool],
    sigma: float = 0.5,
) -> mx.array:
    """Single-step ``img_to_img_velocity`` pass with optional torus seamless attention."""
    h_tok, w_tok = height // 16, width // 16
    config = Config(
        width=width,
        height=height,
        guidance=1.0,
        scheduler="linear",
        model_config=ModelConfig.qwen_image_edit(),
        num_inference_steps=1,
    )
    seq_txt = cond_embeds.shape[1]
    mask = mx.ones((1, seq_txt), dtype=mx.float32)

    hidden_states = transformer.img_in(packed_latents)
    batch_size = hidden_states.shape[0]
    timestep = mx.broadcast_to(mx.array([sigma], dtype=mx.float32), (batch_size,)).astype(hidden_states.dtype)
    encoder_hidden_states = transformer.txt_norm(cond_embeds.astype(hidden_states.dtype))
    encoder_hidden_states = transformer.txt_in(encoder_hidden_states)
    text_embeddings = transformer.time_text_embed(timestep, hidden_states)

    image_rotary_embeddings = QwenTransformer._compute_rotary_embeddings(
        encoder_hidden_states_mask=mask,
        pos_embed=transformer.pos_embed,
        config=config,
        cond_image_grid=None,
    )

    use_torus = tiling[0] or tiling[1]
    for idx, block in enumerate(transformer.transformer_blocks):
        if use_torus:
            img_mod_params = block.img_mod_linear(block.img_mod_silu(text_embeddings))
            txt_mod_params = block.txt_mod_linear(block.txt_mod_silu(text_embeddings))
            img_mod1, img_mod2 = mx.split(img_mod_params, 2, axis=-1)
            txt_mod1, txt_mod2 = mx.split(txt_mod_params, 2, axis=-1)
            img_modulated, img_gate1 = QwenTransformerBlock._modulate(block.img_norm1(hidden_states), img_mod1)
            txt_modulated, txt_gate1 = QwenTransformerBlock._modulate(block.txt_norm1(encoder_hidden_states), txt_mod1)

            torus_attn = make_torus_attention_call(block.attn, (h_tok, w_tok), tiling)
            img_attn_out, txt_attn_out = torus_attn(
                img_modulated=img_modulated,
                txt_modulated=txt_modulated,
                encoder_hidden_states_mask=mask,
                image_rotary_emb=image_rotary_embeddings,
                block_idx=idx,
            )
            hidden_states = hidden_states + img_gate1 * img_attn_out
            encoder_hidden_states = encoder_hidden_states + txt_gate1 * txt_attn_out

            img_modulated2, img_gate2 = QwenTransformerBlock._modulate(block.img_norm2(hidden_states), img_mod2)
            hidden_states = hidden_states + img_gate2 * block.img_ff(img_modulated2)
            txt_modulated2, txt_gate2 = QwenTransformerBlock._modulate(block.txt_norm2(encoder_hidden_states), txt_mod2)
            encoder_hidden_states = encoder_hidden_states + txt_gate2 * block.txt_ff(txt_modulated2)
        else:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=mask,
                text_embeddings=text_embeddings,
                image_rotary_emb=image_rotary_embeddings,
                block_idx=idx,
            )

    hidden_states = transformer.norm_out(hidden_states, text_embeddings)
    velocity = transformer.proj_out(hidden_states)
    mx.eval(velocity)
    return velocity


def save_map_png(arr: np.ndarray, mode: str, out_path: Path) -> None:
    if mode == "rgb8":
        img = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(img, mode="RGB").save(out_path)
    elif mode == "gray8":
        gray = arr.mean(axis=-1) if arr.ndim == 3 else arr
        img = np.clip(np.round(gray * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(img, mode="L").save(out_path)
    elif mode == "gray16":
        gray = arr.mean(axis=-1) if arr.ndim == 3 else arr
        img = np.clip(np.round(gray * 65535.0), 0, 65535).astype(np.uint16)
        Image.fromarray(img).save(out_path)
    else:
        raise ValueError(f"Unsupported output mode: {mode}")


class QwenImageTatami:
    """Resident Comfy-Tatami 5-map PBR generator reusing mflux's Qwen transformer & VAE."""

    def __init__(
        self,
        model_path: str | Path,
        tatami_assets: str | Path,
        hybrid_q8_mod_path: str | Path | None = None,
    ) -> None:
        self.model_path = Path(model_path).expanduser()
        self.tatami_assets = Path(tatami_assets).expanduser()
        bias_bin = self.tatami_assets / "norm_out_linear_bias.bin"
        hybrid_dir = Path(hybrid_q8_mod_path).expanduser() if hybrid_q8_mod_path else None
        self.transformer = load_transformer_only(
            self.model_path,
            norm_out_bias_bin=bias_bin if bias_bin.exists() else None,
            hybrid_q8_mod_path=hybrid_dir,
        )
        self.lora_manager = HotSwapLoRAManager(self.transformer)
        self._cond_cache: dict[str, mx.array] = {}
        self._vae_cache: dict[str, object] = {}

    def generate_maps(
        self,
        image_path: str | Path,
        output_dir: str | Path,
        maps: tuple[str, ...] = DEFAULT_MAPS,
        size: int = 1024,
        tiling: bool = True,
        vae_reuse: bool = True,
    ) -> dict[str, Path]:
        """Generate seamless PBR PNG maps and return ``{map_name: output_path}``."""
        unknown = [m for m in maps if m not in MAP_SPECS]
        if unknown:
            raise ValueError(f"Unknown Tatami maps: {unknown}. Choose from: {list(MAP_SPECS)}")
        out_dir = Path(output_dir).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        seamless = (tiling, tiling)

        src = Image.open(image_path).convert("RGB")
        if src.size != (size, size):
            src = src.resize((size, size), Image.Resampling.LANCZOS)
        img_01 = np.asarray(src, dtype=np.float32) / 255.0
        width, height = src.size

        latent_cache: dict[str, mx.array] = {}
        outputs: dict[str, Path] = {}
        for name in maps:
            spec = MAP_SPECS[name]
            grp = spec["vae_group"]
            if grp not in self._cond_cache:
                cond_raw = mx.load(str(self.tatami_assets / spec["cond"]))
                self._cond_cache[grp] = cond_raw["conditioning"].astype(mx.bfloat16)
                mx.eval(self._cond_cache[grp])
            if grp not in self._vae_cache:
                self._vae_cache[grp] = load_marigold_vae(self.tatami_assets / spec["vae"], dtype=mx.bfloat16)
            vae = self._vae_cache[grp]

            if not vae_reuse or grp not in latent_cache:
                z_in = encode_image_vae(vae, img_01, seamless=seamless, dtype=mx.bfloat16)
                z_packed = QwenLatentCreator.pack_latents(z_in, height=height, width=width, num_channels_latents=16)
                mx.eval(z_packed)
                latent_cache[grp] = z_packed
            else:
                z_packed = latent_cache[grp]

            self.lora_manager.apply(self.tatami_assets / spec["lora"], scale=1.0, dtype=mx.bfloat16)
            velocity = forward_transformer_tatami(
                transformer=self.transformer,
                packed_latents=z_packed.astype(mx.bfloat16),
                cond_embeds=self._cond_cache[grp],
                height=height,
                width=width,
                tiling=seamless,
                sigma=0.5,
            )
            z_out_packed = (z_packed.astype(mx.float32) - velocity.astype(mx.float32)).astype(mx.bfloat16)
            z_out = QwenLatentCreator.unpack_latents(z_out_packed, height=height, width=width)
            mx.eval(z_out)

            decoded = decode_latent_vae(vae, z_out, seamless=seamless, dtype=mx.bfloat16)
            pp = spec["postprocess"]
            final = marigold_v2_postprocess(decoded, pp) if pp != "none" else decoded
            out_path = out_dir / f"tatami_{name}.png"
            save_map_png(final, spec["mode"], out_path)
            outputs[name] = out_path
            mx.clear_cache()

        return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mflux-generate-tatami",
        description="Generate 5 seamless 3D PBR maps from one flat photo via Comfy-Tatami on MLX.",
    )
    parser.add_argument("--image", type=Path, required=True, help="Input flat texture photo (PNG/JPG).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for output PBR PNG maps.")
    parser.add_argument("--model-path", type=Path, required=True, help="Quantized Qwen-Image-Edit-2509 directory.")
    parser.add_argument(
        "--tatami-assets",
        type=Path,
        required=True,
        help="Directory holding Comfy-Tatami loras/, vae/, and embeddings/ folders.",
    )
    parser.add_argument(
        "--hybrid-q8-mod-path",
        type=Path,
        default=None,
        help="Optional 8-bit transformer/ folder to lazily patch the 60 img_mod_linear layers onto a 4-bit base.",
    )
    parser.add_argument("--maps", default=",".join(DEFAULT_MAPS), help="Comma-separated PBR maps to generate.")
    parser.add_argument("--size", type=int, default=1024, help="Square working resolution (default: 1024).")
    parser.add_argument("--no-tiling", action="store_true", help="Disable torus RoPE and SEAMLESS_PAD=18 wrapping.")
    parser.add_argument("--no-vae-reuse", action="store_true", help="Re-encode input image for every map.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    maps = tuple(m.strip() for m in args.maps.split(",") if m.strip())
    t0 = time.perf_counter()
    runner = QwenImageTatami(
        model_path=args.model_path,
        tatami_assets=args.tatami_assets,
        hybrid_q8_mod_path=args.hybrid_q8_mod_path,
    )
    outputs = runner.generate_maps(
        image_path=args.image,
        output_dir=args.output_dir,
        maps=maps,
        size=args.size,
        tiling=not args.no_tiling,
        vae_reuse=not args.no_vae_reuse,
    )
    elapsed = time.perf_counter() - t0
    print(f"Generated {len(outputs)} maps in {elapsed:.2f}s -> {args.output_dir}", file=sys.stderr)
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()

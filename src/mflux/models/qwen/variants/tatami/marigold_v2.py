"""Marigold v2 VAE loader (ComfyUI Wan-2.1 naming) + seamless wrap-pad/crop.

Reference: Comfy-Org/ComfyUI comfy/sd.py (SEAMLESS_PAD = 18) and
comfy_extras/nodes_marigold.py (MarigoldV2PostProcess).
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_unflatten

from mflux.models.common.weights.mapping.weight_mapper import WeightMapper
from mflux.models.qwen.model.qwen_vae.qwen_vae import QwenVAE
from mflux.models.qwen.weights.qwen_weight_mapping import QwenWeightMapping

SEAMLESS_PAD = 18  # latent cells wrapped around each tiling edge (ComfyUI comfy/sd.py)


def load_marigold_vae(vae_path: str | Path, dtype=mx.bfloat16) -> QwenVAE:
    """Load a ComfyUI-format Marigold v2 Wan/Qwen VAE into mflux's QwenVAE."""
    raw = mx.load(str(vae_path))
    diffusers_sd = {QwenWeightMapping.vae_key_from_comfy(k): v for k, v in raw.items()}
    mapped = WeightMapper.apply_mapping(diffusers_sd, QwenWeightMapping.get_vae_mapping())
    vae = QwenVAE()
    vae.update(tree_unflatten(list(mapped.items())))
    vae.set_dtype(dtype)
    mx.eval(vae.parameters())
    return vae


def seamless_wrap_pad(x: mx.array, pad_h: int, pad_w: int) -> mx.array:
    """Periodically wrap-pad a (B, C, T, H, W) tensor along H and W."""
    if pad_h > 0:
        h = x.shape[3]
        idx_h = mx.array(np.arange(-pad_h, h + pad_h) % h)
        x = mx.take(x, idx_h, axis=3)
    if pad_w > 0:
        w = x.shape[4]
        idx_w = mx.array(np.arange(-pad_w, w + pad_w) % w)
        x = mx.take(x, idx_w, axis=4)
    return x


def seamless_crop(x: mx.array, pad_h: int, pad_w: int) -> mx.array:
    """Crop periodic wrap padding from a (B, C, T, H, W) tensor."""
    h, w = x.shape[3], x.shape[4]
    y0, y1 = pad_h, h - pad_h
    x0, x1 = pad_w, w - pad_w
    return x[:, :, :, y0:y1, x0:x1]


def encode_image_vae(
    vae: QwenVAE,
    image_01_hwc: np.ndarray,
    seamless: tuple[bool, bool] = (True, True),
    dtype=mx.bfloat16,
) -> mx.array:
    """Encode an RGB float32 [0, 1] HWC image -> normalized latent (1, 16, H//8, W//8)."""
    img_m11 = (image_01_hwc * 2.0 - 1.0).astype(np.float32)
    x = mx.array(img_m11).transpose(2, 0, 1)[None, :, None, :, :].astype(dtype)
    tile_y, tile_x = seamless
    pad_lat_y = SEAMLESS_PAD if tile_y else 0
    pad_lat_x = SEAMLESS_PAD if tile_x else 0
    if pad_lat_y or pad_lat_x:
        x = seamless_wrap_pad(x, pad_lat_y * 8, pad_lat_x * 8)
    z = vae.encode(x)
    if pad_lat_y or pad_lat_x:
        z = seamless_crop(z, pad_lat_y, pad_lat_x)
    z = z[:, :, 0, :, :]  # (1, 16, H//8, W//8)
    mx.eval(z)
    return z


def decode_latent_vae(
    vae: QwenVAE,
    latent_bchw: mx.array,
    seamless: tuple[bool, bool] = (True, True),
    dtype=mx.bfloat16,
) -> np.ndarray:
    """Decode normalized latent (1, 16, H//8, W//8) -> float32 [0, 1] HWC numpy image."""
    z = latent_bchw[:, :, None, :, :].astype(dtype)
    tile_y, tile_x = seamless
    pad_lat_y = SEAMLESS_PAD if tile_y else 0
    pad_lat_x = SEAMLESS_PAD if tile_x else 0
    if pad_lat_y or pad_lat_x:
        z = seamless_wrap_pad(z, pad_lat_y, pad_lat_x)
    out = vae.decode(z)
    if pad_lat_y or pad_lat_x:
        out = seamless_crop(out, pad_lat_y * 8, pad_lat_x * 8)
    out = out[0, :, 0, :, :].transpose(1, 2, 0).astype(mx.float32)
    out = mx.clip((out + 1.0) * 0.5, 0.0, 1.0)
    mx.eval(out)
    return np.array(out, dtype=np.float32)


def marigold_v2_postprocess(image_01_hwc: np.ndarray, prediction: str) -> np.ndarray:
    """Exact port of ComfyUI MarigoldV2PostProcess (comfy_extras/nodes_marigold.py)."""
    if prediction == "normals":
        v = image_01_hwc * 2.0 - 1.0
        norm = np.linalg.norm(v, axis=-1, keepdims=True)
        v = v / np.maximum(norm, 1e-12)
        return np.clip((v + 1.0) * 0.5, 0.0, 1.0)
    if prediction == "albedo":
        lin = np.clip(image_01_hwc, 0.0, 1.0)
        return np.where(
            lin <= 0.0031308,
            lin * 12.92,
            1.055 * np.power(np.maximum(lin, 0.0031308), 1.0 / 2.4) - 0.055,
        )
    if prediction == "depth":
        d = image_01_hwc.mean(axis=-1)
        lo = float(d.min())
        hi = float(d.max())
        return (hi - d) / max(hi - lo, 1e-6)
    raise ValueError(f"Unknown prediction mode: {prediction}")

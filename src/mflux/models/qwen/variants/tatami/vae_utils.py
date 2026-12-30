"""Marigold v2 VAE loading and seamless encode/decode helpers for Comfy-Tatami."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_unflatten

from mflux.models.common.weights.mapping.weight_mapper import WeightMapper
from mflux.models.qwen.model.qwen_vae.qwen_vae import QwenVAE
from mflux.models.qwen.variants.tatami.marigold_v2 import SEAMLESS_PAD, seamless_crop, seamless_wrap_pad
from mflux.models.qwen.weights.qwen_weight_mapping import QwenWeightMapping


def load_marigold_vae(vae_path: str | Path, dtype: mx.Dtype = mx.bfloat16) -> QwenVAE:
    """Load a ComfyUI-format Marigold v2 Wan/Qwen VAE into mflux's QwenVAE."""
    raw = mx.load(str(vae_path))
    diffusers_sd = {QwenWeightMapping.vae_key_from_comfy(k): v for k, v in raw.items()}
    mapped = WeightMapper.apply_mapping(diffusers_sd, QwenWeightMapping.get_vae_mapping())
    vae = QwenVAE()
    vae.update(tree_unflatten(list(mapped.items())))
    vae.set_dtype(dtype)
    mx.eval(vae.parameters())
    return vae


def encode_image_vae(
    vae: QwenVAE,
    image_01_hwc: np.ndarray,
    seamless: tuple[bool, bool] = (True, True),
    dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Encode an RGB float32 ``[0, 1]`` HWC image to latent ``(1, 16, H//8, W//8)``."""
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
    z = z[:, :, 0, :, :]
    mx.eval(z)
    return z


def decode_latent_vae(
    vae: QwenVAE,
    latent_bchw: mx.array,
    seamless: tuple[bool, bool] = (True, True),
    dtype: mx.Dtype = mx.bfloat16,
) -> np.ndarray:
    """Decode normalized latent ``(1, 16, H//8, W//8)`` to float32 ``[0, 1]`` HWC image."""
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

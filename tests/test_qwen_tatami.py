"""Fast unit tests for Comfy-Tatami / Marigold v2 helpers on Qwen-Image."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from mflux.models.qwen.model.qwen_transformer.qwen_attention import QwenAttention
from mflux.models.qwen.model.qwen_transformer.qwen_rope import QwenEmbedRopeMLX
from mflux.models.qwen.variants.tatami.lora_manager import HotSwapLoRAManager
from mflux.models.qwen.variants.tatami.marigold_v2 import (
    marigold_v2_postprocess,
    seamless_crop,
    seamless_wrap_pad,
)
from mflux.models.qwen.variants.tatami.qwen_image_tatami import DEFAULT_MAPS, MAP_SPECS, build_parser
from mflux.models.qwen.variants.tatami.torus_attention import make_torus_attention_call
from mflux.models.qwen.weights.qwen_lora_mapping import QwenLoRAMapping


def test_qwen_lora_mapping_includes_non_block_projections() -> None:
    paths = {t.model_path for t in QwenLoRAMapping.get_mapping()}
    assert {"img_in", "txt_in", "norm_out.linear"}.issubset(paths)


def test_tatami_map_specs_and_cli_parser() -> None:
    assert tuple(MAP_SPECS.keys()) == DEFAULT_MAPS
    for spec in MAP_SPECS.values():
        assert {"lora", "vae", "cond", "vae_group", "postprocess", "mode"}.issubset(spec.keys())
    args = build_parser().parse_args(
        [
            "--image",
            "in.png",
            "--output-dir",
            "out",
            "--model-path",
            "model",
            "--tatami-assets",
            "assets",
            "--hybrid-q8-mod-path",
            "q8_tr",
            "--no-tiling",
        ]
    )
    assert args.image == Path("in.png")
    assert args.hybrid_q8_mod_path == Path("q8_tr")
    assert args.no_tiling is True
    assert args.size == 1024


def test_hotswap_lora_manager_initializes() -> None:
    import mlx.nn as nn

    class DummyTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.img_in = nn.Linear(4, 4)

    mgr = HotSwapLoRAManager(DummyTransformer())
    assert len(mgr.pattern_mappings) > 0


def test_seamless_wrap_pad_crop_roundtrip() -> None:
    rng = np.random.default_rng(0)
    x = mx.array(rng.standard_normal((1, 4, 1, 32, 32)).astype(np.float32))
    padded = seamless_wrap_pad(x, 6, 8)
    assert padded.shape == (1, 4, 1, 44, 48)
    assert np.allclose(np.array(padded[:, :, :, 6:38, :8]), np.array(x[:, :, :, :, -8:]))
    cropped = seamless_crop(padded, 6, 8)
    assert cropped.shape == x.shape
    assert np.allclose(np.array(cropped), np.array(x))


def test_marigold_v2_postprocess() -> None:
    n_in = np.array([[[0.5, 0.5, 1.0], [0.8, 0.2, 0.9]]], dtype=np.float32)
    n_out = marigold_v2_postprocess(n_in, "normals")
    norms = np.linalg.norm(n_out * 2.0 - 1.0, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    d_in = np.array([[[0.2, 0.2, 0.2], [0.8, 0.8, 0.8]]], dtype=np.float32)
    d_out = marigold_v2_postprocess(d_in, "depth")
    assert np.allclose(d_out, [[1.0, 0.0]], atol=1e-6)

    a_in = np.array([[[0.0, 0.0031308, 1.0]]], dtype=np.float32)
    a_out = marigold_v2_postprocess(a_in, "albedo")
    assert np.allclose(a_out[0, 0, 0], 0.0, atol=1e-6)
    assert np.allclose(a_out[0, 0, 2], 1.0, atol=1e-5)


def test_torus_attention_aligned_shift_invariance() -> None:
    mx.random.seed(42)
    h, w, seq_txt, dim = 32, 32, 16, 3072
    attn = QwenAttention(dim=dim, num_heads=24, head_dim=128)
    rope = QwenEmbedRopeMLX(theta=10000, axes_dim=[16, 56, 56], scale_rope=True)
    img_emb, txt_emb = rope(video_fhw=(1, h, w), txt_seq_lens=[seq_txt])

    x_img = mx.random.normal((1, h, w, dim))
    x_txt = mx.random.normal((1, seq_txt, dim))
    mask = mx.ones((1, seq_txt), dtype=mx.float32)
    torus_call = make_torus_attention_call(attn, (h, w), (True, True))

    out_0, _ = torus_call(x_img.reshape(1, h * w, dim), x_txt, mask, (img_emb, txt_emb), block_idx=0)
    out_0_np = np.array(out_0.reshape(h, w, dim))

    x_r = mx.roll(x_img, shift=(16, 16), axis=(1, 2)).reshape(1, h * w, dim)
    out_r, _ = torus_call(x_r, x_txt, mask, (img_emb, txt_emb), block_idx=0)
    out_r_np = np.array(out_r.reshape(h, w, dim))
    assert np.abs(out_r_np - np.roll(out_0_np, (16, 16), (0, 1))).max() < 1e-5

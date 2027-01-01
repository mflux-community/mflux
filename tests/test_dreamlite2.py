import mlx.core as mx
import numpy as np
import pytest

from mflux.models.common.config.model_config import AVAILABLE_MODELS, ModelConfig
from mflux.models.dreamlite2.latent_creator.dreamlite2_latent_creator import (
    DEFAULT_IMAGE_BUCKETS,
    DreamLite2LatentCreator,
)
from mflux.models.dreamlite2.model.dreamlite2_transformer.rope import (
    build_grid_positions,
    get_3d_mrope_freqs,
    pixel_shuffle_2x,
)
from mflux.models.dreamlite2.model.dreamlite2_transformer.transformer import DreamLite2Transformer2DModel
from mflux.models.dreamlite2.model.dreamlite2_vae.vae import DreamLite2TAEF2
from mflux.models.dreamlite2.weights.dreamlite2_weight_definition import DreamLite2WeightDefinition


def test_model_config_registry():
    assert "dreamlite2" in AVAILABLE_MODELS
    assert "dreamlite2-mobile" in AVAILABLE_MODELS
    assert ModelConfig.dreamlite2().supports_guidance is True
    assert ModelConfig.dreamlite2_mobile().supports_guidance is False
    assert ModelConfig.dreamlite2().model_name == "ByteDance/DreamLite2"


def test_bucket_selection_preserves_token_count():
    target, refs = DreamLite2LatentCreator.select_image_buckets(
        "compose",
        [(1024, 1024), (800, 1200), (1600, 900), (1000, 1000)],
    )
    assert target == (1024, 1024)
    assert len(refs) == 4
    expected_tokens = (target[0] // 32) * (target[1] // 32)
    for h, w in refs:
        assert (h, w) in DEFAULT_IMAGE_BUCKETS
        assert (h // 32) * (w // 32) == expected_tokens


def test_check_size_validation():
    DreamLite2LatentCreator.check_size(1024, 1024)
    with pytest.raises(ValueError):
        DreamLite2LatentCreator.check_size(1000, 1024)
    with pytest.raises(ValueError):
        DreamLite2LatentCreator.check_size(-32, 1024)


def test_3d_mrope_shapes_and_t_separation():
    t0, h0, w0 = build_grid_positions(4, 4, t_index=0)
    t1, h1, w1 = build_grid_positions(4, 4, t_index=10)
    c0, s0 = get_3d_mrope_freqs(t0, h0, w0, head_dim=32, axes_dim=(4, 6, 6))
    c1, s1 = get_3d_mrope_freqs(t1, h1, w1, head_dim=32, axes_dim=(4, 6, 6))
    assert c0.shape == (16, 32)
    assert s0.shape == (16, 32)
    assert not np.allclose(np.array(c0[:, :4]), np.array(c1[:, :4]))
    assert np.allclose(np.array(c0[:, 4:16]), np.array(c1[:, 4:16]))


def test_pixel_shuffle_2x_channel_order():
    x = mx.arange(1 * 2 * 3 * 8, dtype=mx.float32).reshape(1, 2, 3, 8)
    y = pixel_shuffle_2x(x)
    assert y.shape == (1, 4, 6, 2)
    # Channel 0 top-left/top-right/bottom-left/bottom-right come from indices 0,1,2,3
    assert float(y[0, 0, 0, 0].item()) == 0.0
    assert float(y[0, 0, 1, 0].item()) == 1.0
    assert float(y[0, 1, 0, 0].item()) == 2.0
    assert float(y[0, 1, 1, 0].item()) == 3.0
    assert float(y[0, 0, 0, 1].item()) == 4.0


def test_tiny_transformer_t2i_and_multi_ref_forward():
    model = DreamLite2Transformer2DModel(
        in_channels=32,
        out_channels=32,
        num_attention_heads=4,
        attention_head_dim=32,
        num_layers=1,
        num_cross_attention_heads=2,
        cross_attention_head_dim=64,
        cross_attention_dim=128,
        caption_channels=64,
        down_blocks=1,
        up_blocks=1,
        down_width=64,
        full_attention_layers_before=1,
        full_attention_layers_after=1,
    )
    lat = mx.random.normal((2, 32, 8, 8))
    cond = mx.random.normal((2, 6, 64))
    mask = mx.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=mx.int32)
    t = mx.array([500.0, 500.0])

    out_t2i = model(lat, cond, t, encoder_attention_mask=mask)
    mx.eval(out_t2i)
    assert out_t2i.shape == (2, 32, 8, 8)
    assert bool(mx.all(mx.isfinite(out_t2i)).item())

    # Multi-reference with mixed aspect ratios sharing the exact same middle token count (4 tokens: 2x2 vs 1x4)
    refs = [
        mx.random.normal((32, 8, 8)),
        mx.random.normal((32, 4, 16)),
        mx.random.normal((32, 8, 8)),
        mx.random.normal((32, 4, 16)),
    ]
    ref_pack = {
        "latents": refs,
        "batch_idx": [0, 0, 1, 1],
        "slot_idx": [0, 1, 0, 1],
        "batch_size": 2,
        "num_ref": 2,
    }
    out_edit = model(lat, cond, t, encoder_attention_mask=mask, ref_latents=ref_pack)
    mx.eval(out_edit)
    assert out_edit.shape == (2, 32, 8, 8)
    assert bool(mx.all(mx.isfinite(out_edit)).item())


def test_taef2_roundtrip_shapes():
    vae = DreamLite2TAEF2()
    img = mx.random.uniform(-1.0, 1.0, shape=(1, 3, 64, 64))
    z = vae.encode(img)
    rec = vae.decode(z)
    mx.eval(z, rec)
    assert z.shape == (1, 32, 8, 8)
    assert rec.shape == (1, 3, 64, 64)
    assert float(mx.min(rec).item()) >= -1.0
    assert float(mx.max(rec).item()) <= 1.0


def test_text_encoder_key_transform():
    assert DreamLite2WeightDefinition._text_encoder_key("model.language_model.embed_tokens.weight") == (
        "embed_tokens.weight"
    )
    assert DreamLite2WeightDefinition._text_encoder_key("model.visual.patch_embed.weight") is None

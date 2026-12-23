import mlx.core as mx
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from mlx import nn
from PIL import Image

from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.kandinsky_imagesr.model.kandinsky_imagesr_transformer.attention import Kandinsky5Attention
from mflux.models.kandinsky_imagesr.model.kandinsky_imagesr_transformer.transformer import (
    BAKED_TIMESTEPS,
    KandinskyImageSRTransformer,
)
from mflux.models.kandinsky_imagesr.variants.upscale.kandinsky_imagesr import KandinskyImageSR
from mflux.models.kandinsky_imagesr.variants.upscale.kandinsky_imagesr_util import (
    CREATIVITY_TIMESTEPS,
    KandinskyImageSRUtil,
)


@pytest.mark.fast
class TestKandinskyImageSRTransformerAndUtils:
    def test_4b_tiny_transformer_forward_shape_and_latent_size_validation(self):
        transformer = KandinskyImageSRTransformer(
            in_visual_dim=16,
            out_visual_dim=16,
            time_dim=64,
            model_dim=128,
            ff_dim=128,
            num_visual_blocks=2,
            axes_dims=(16, 24, 24),
            baked_timesteps=(0.15, 0.244),
            baked_latent_size=4,
        )
        hidden = mx.zeros((1, 1, 4, 4, 16), dtype=mx.bfloat16)
        out = transformer(hidden, timestep=0.244)
        mx.eval(out)
        assert out.shape == (1, 1, 4, 4, 16)

        with pytest.raises(ValueError, match="expects 4x4 latents"):
            transformer(mx.zeros((1, 1, 6, 6, 16), dtype=mx.bfloat16), timestep=0.244)

    def test_flash_tiny_transformer_forward_arbitrary_rectangular_shape(self):
        transformer = KandinskyImageSRTransformer(
            in_visual_dim=16,
            out_visual_dim=16,
            time_dim=64,
            model_dim=128,
            ff_dim=128,
            num_visual_blocks=2,
            axes_dims=(16, 24, 24),
            baked_timesteps=(0.15, 0.244),
            baked_latent_size=4,
            flash_layout=((2, 128), (1, 128)),
            bridge_block_index=1,
        )
        # Flash handles arbitrary even latent heights/widths (not restricted to baked_latent_size).
        hidden = mx.zeros((1, 1, 6, 10, 16), dtype=mx.bfloat16)
        out = transformer(hidden, timestep=0.15)
        mx.eval(out)
        assert out.shape == (1, 1, 6, 10, 16)

    def test_shifted_neighborhood_sdpa_matches_pytorch_reference(self):
        torch.manual_seed(0)
        q_pt = torch.randn(1, 18, 19, 2, 8)
        k_pt = torch.randn(1, 18, 19, 2, 8)
        v_pt = torch.randn(1, 18, 19, 2, 8)

        out_mlx = Kandinsky5Attention.neighborhood_sdpa(
            mx.array(q_pt.numpy()),
            mx.array(k_pt.numpy()),
            mx.array(v_pt.numpy()),
            window=5,
        )
        mx.eval(out_mlx)
        out_np = np.asarray(out_mlx)

        for i, j in [(0, 0), (17, 18), (15, 16), (7, 4), (1, 10)]:
            a = max(0, min(i - 2, 13))
            b = max(0, min(j - 2, 14))
            query = q_pt[:, i, j].unsqueeze(2)
            keys = k_pt[:, a : a + 5, b : b + 5].flatten(1, 2).transpose(1, 2)
            values = v_pt[:, a : a + 5, b : b + 5].flatten(1, 2).transpose(1, 2)
            expected = F.scaled_dot_product_attention(query, keys, values).squeeze(2).numpy()
            np.testing.assert_allclose(out_np[:, i, j], expected, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(("in_hw", "out_hw"), [((17, 23), (34, 46)), ((32, 32), (128, 128)), ((19, 13), (76, 52))])
    def test_bicubic_resize_matches_pytorch_interpolate(self, in_hw, out_hw):
        torch.manual_seed(42)
        src_pt = torch.rand(1, 3, in_hw[0], in_hw[1], dtype=torch.float32)
        expected = F.interpolate(src_pt, size=out_hw, mode="bicubic", align_corners=False).numpy()

        got = KandinskyImageSRUtil.bicubic_resize(mx.array(src_pt.numpy()), out_hw[0], out_hw[1])
        mx.eval(got)

        np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5, atol=1e-5)

    def test_wavelet_restores_dc_and_matches_pytorch_reference(self):
        src = mx.full((1, 3, 35, 46), 0.35, dtype=mx.float32)
        restored = KandinskyImageSRUtil.wavelet(src + 0.16, src)
        mx.eval(restored)
        np.testing.assert_allclose(np.asarray(restored), np.asarray(src), rtol=1e-5, atol=1e-5)

        torch.manual_seed(7)
        sr_pt = torch.rand(1, 3, 41, 53)
        ref_pt = torch.rand(1, 3, 41, 53)
        k = torch.tensor([0.25, 0.5, 0.25])
        kernel = torch.outer(k, k)[None, None].repeat(3, 1, 1, 1)
        delta = ref_pt - sr_pt
        for r in (1, 2, 4, 8, 16):
            delta = F.conv2d(F.pad(delta, (r, r, r, r), mode="replicate"), kernel, dilation=r, groups=3)
        expected = (sr_pt + delta).clamp(0.0, 1.0).numpy()

        got = KandinskyImageSRUtil.wavelet(mx.array(sr_pt.numpy()), mx.array(ref_pt.numpy()))
        mx.eval(got)
        np.testing.assert_allclose(np.asarray(got), expected, rtol=1e-5, atol=1e-5)

    def test_rectangular_vae_pass_preserves_latents_and_pixels(self):
        rng = np.random.default_rng(0)
        z_np = rng.random((1, 16, 24, 38), dtype=np.float32)
        z = mx.array(z_np)

        decoded = KandinskyImageSRUtil.vae_pass(
            lambda t: mx.repeat(mx.repeat(t[:, :3], 8, axis=2), 8, axis=3),
            z,
            side=128,
            overlap=0.25,
            encode=False,
        )
        mx.eval(decoded)
        expected_dec = np.repeat(np.repeat(z_np[:, :3], 8, axis=2), 8, axis=3)
        np.testing.assert_allclose(np.asarray(decoded), expected_dec, rtol=1e-5, atol=1e-5)

        big = mx.array(np.repeat(np.repeat(z_np, 8, axis=2), 8, axis=3))
        encoded = KandinskyImageSRUtil.vae_pass(
            lambda t: t[:, :, ::8, ::8],
            big,
            side=128,
            overlap=0.25,
            encode=True,
        )
        mx.eval(encoded)
        np.testing.assert_allclose(np.asarray(encoded), z_np, rtol=1e-5, atol=1e-5)

    def test_resolve_timestep_presets_and_validation(self):
        for factor, values in CREATIVITY_TIMESTEPS.items():
            assert KandinskyImageSRUtil.resolve_timestep(factor, None, None, BAKED_TIMESTEPS) == values[4]
            for level, expected in enumerate(values):
                assert KandinskyImageSRUtil.resolve_timestep(factor, None, level, BAKED_TIMESTEPS) == expected

        with pytest.raises(ValueError, match="mutually exclusive"):
            KandinskyImageSRUtil.resolve_timestep(4, 0.244, 4, BAKED_TIMESTEPS)

        with pytest.raises(ValueError, match="integer from 0 to 8"):
            KandinskyImageSRUtil.resolve_timestep(4, None, True, BAKED_TIMESTEPS)

        with pytest.raises(ValueError, match="not present in this baked model"):
            KandinskyImageSRUtil.resolve_timestep(4, 0.19, None, BAKED_TIMESTEPS)

    def test_end_to_end_pipeline_mock_4b_and_flash(self):
        class IdentityVAE:
            def encode(self, image: mx.array) -> mx.array:
                # 8x downsample (B, 3, H, W) -> (B, 16, 1, H//8, W//8)
                down = image[:, :, ::8, ::8]
                pad = mx.zeros((down.shape[0], 13, down.shape[2], down.shape[3]), dtype=down.dtype)
                return mx.concatenate([down, pad], axis=1)[:, :, None, :, :]

            def decode(self, latents: mx.array) -> mx.array:
                if latents.ndim == 5:
                    latents = latents[:, :, 0, :, :]
                up = mx.repeat(mx.repeat(latents[:, :3], 8, axis=2), 8, axis=3)
                return up[:, :, None, :, :]

        class ZeroTransformer:
            def __init__(self, is_flash: bool, baked_latent_size: int):
                self.is_flash = is_flash
                self.baked_latent_size = baked_latent_size
                self.baked_timesteps = BAKED_TIMESTEPS

            def __call__(self, hidden_states: mx.array, timestep: float) -> mx.array:
                return mx.zeros_like(hidden_states)

        # 50x30 doubles to 100x60, not a multiple of 16: the metadata must still report the true size.
        img = Image.fromarray(np.full((30, 50, 3), 128, dtype=np.uint8), mode="RGB")

        for is_flash, model_config in [
            (False, ModelConfig.kandinsky_imagesr_2_0()),
            (True, ModelConfig.kandinsky_imagesr_2_0_flash()),
        ]:
            model = KandinskyImageSR.__new__(KandinskyImageSR)
            nn.Module.__init__(model)
            model.model_config = model_config
            model.callbacks = CallbackRegistry()
            model.tiling_config = None
            model.bits = None
            model.vae = IdentityVAE()
            model.transformer = ZeroTransformer(is_flash=is_flash, baked_latent_size=8)

            result = model.generate_image(image_path=img, upscale_factor=2, creativity=4)
            assert result.image.size == (100, 60)
            assert (result.width, result.height) == (100, 60)
            assert result.generation_parameters["upscale_factor"] == 2
            assert result.generation_parameters["creativity"] == 4
            assert result.generation_parameters["one_step_t"] == 0.15

            with pytest.raises(ValueError, match="overlap must lie in"):
                model.generate_image(image_path=img, upscale_factor=2, overlap=0.0)

    @pytest.mark.parametrize("flash", [False, True])
    def test_transformer_numerical_parity_against_pytorch_reference(self, flash):
        # Independent PyTorch reference matching upstream KandinskyImageSRBakedTransformer3DModel / fast.predict.
        torch.manual_seed(123)
        model_dim = 128
        ff_dim = 256
        time_dim = 64
        axes_dims = (16, 24, 24)
        head_dim = sum(axes_dims)
        num_heads = model_dim // head_dim
        flash_layout = ((2, 128), (1, 128)) if flash else None
        h_lat, w_lat = (6, 8) if flash else (4, 4)

        mlx_model = KandinskyImageSRTransformer(
            in_visual_dim=16,
            out_visual_dim=16,
            time_dim=time_dim,
            model_dim=model_dim,
            ff_dim=ff_dim,
            num_visual_blocks=2,
            axes_dims=axes_dims,
            baked_timesteps=(0.15, 0.244),
            baked_latent_size=4,
            flash_layout=flash_layout,
            bridge_block_index=1,
        )

        # Populate realistic non-zero random weights (matching checkpoint dtypes: F32 tables/modulation, BF16 weights).
        def rand_bf16(shape):
            return (torch.randn(shape) * 0.05).to(torch.bfloat16)

        def rand_f32(shape):
            return torch.randn(shape, dtype=torch.float32) * 0.05

        state_pt: dict[str, torch.Tensor] = {
            "time_embed_table": rand_f32((2, time_dim)),
            "visual_embeddings.in_layer.weight": rand_bf16((model_dim, 64)),
            "visual_embeddings.in_layer.bias": rand_bf16((model_dim,)),
            "out_layer.modulation.out_layer.weight": rand_f32((2 * model_dim, time_dim)),
            "out_layer.modulation.out_layer.bias": rand_f32((2 * model_dim,)),
            "out_layer.out_layer.weight": rand_bf16((64, model_dim)),
            "out_layer.out_layer.bias": rand_bf16((64,)),
        }
        if flash:
            state_pt["bridge.weight"] = rand_bf16((model_dim, model_dim))
            state_pt["bridge_bias"] = rand_f32((model_dim,))

        for idx in range(2):
            prefix = f"visual_transformer_blocks.{idx}"
            state_pt[f"{prefix}.visual_modulation_table"] = rand_bf16((2, 6 * model_dim))
            state_pt[f"{prefix}.xattn_bias_table"] = rand_f32((2, model_dim))
            state_pt[f"{prefix}.self_attention.query_norm.weight"] = torch.ones(
                head_dim, dtype=torch.float32
            ) + rand_f32((head_dim,))
            state_pt[f"{prefix}.self_attention.key_norm.weight"] = torch.ones(head_dim, dtype=torch.float32) + rand_f32(
                (head_dim,)
            )
            if flash:
                b_heads, b_ff = flash_layout[idx]
                inner = b_heads * head_dim
                state_pt[f"{prefix}.self_attention.qkv.weight"] = rand_bf16((inner * 3, model_dim))
                state_pt[f"{prefix}.self_attention.qkv.bias"] = rand_bf16((inner * 3,))
                state_pt[f"{prefix}.self_attention.out_layer.weight"] = rand_bf16((model_dim, inner))
                state_pt[f"{prefix}.self_attention.out_layer.bias"] = rand_bf16((model_dim,))
                state_pt[f"{prefix}.feed_forward.in_layer.weight"] = rand_bf16((b_ff, model_dim))
                state_pt[f"{prefix}.feed_forward.out_layer.weight"] = rand_bf16((model_dim, b_ff))
            else:
                state_pt[f"{prefix}.self_attention.to_query.weight"] = rand_bf16((model_dim, model_dim))
                state_pt[f"{prefix}.self_attention.to_query.bias"] = rand_bf16((model_dim,))
                state_pt[f"{prefix}.self_attention.to_key.weight"] = rand_bf16((model_dim, model_dim))
                state_pt[f"{prefix}.self_attention.to_key.bias"] = rand_bf16((model_dim,))
                state_pt[f"{prefix}.self_attention.to_value.weight"] = rand_bf16((model_dim, model_dim))
                state_pt[f"{prefix}.self_attention.to_value.bias"] = rand_bf16((model_dim,))
                state_pt[f"{prefix}.self_attention.out_layer.weight"] = rand_bf16((model_dim, model_dim))
                state_pt[f"{prefix}.self_attention.out_layer.bias"] = rand_bf16((model_dim,))
                state_pt[f"{prefix}.feed_forward.in_layer.weight"] = rand_bf16((ff_dim, model_dim))
                state_pt[f"{prefix}.feed_forward.out_layer.weight"] = rand_bf16((model_dim, ff_dim))

        # Load identical weights into MLX model.
        from mlx.utils import tree_unflatten

        mlx_weights = []
        for k, v in state_pt.items():
            arr = mx.array(v.float().numpy())
            arr = arr.astype(mx.bfloat16) if v.dtype == torch.bfloat16 else arr.astype(mx.float32)
            mlx_weights.append((k, arr))
        mlx_model.update(tree_unflatten(mlx_weights), strict=True)

        # Forward pass in PyTorch reference.
        hidden_pt = (torch.randn(1, 1, h_lat, w_lat, 16) * 0.5).to(torch.bfloat16)
        gh, gw = h_lat // 2, w_lat // 2
        t_idx = 1

        # Patchify (pt, ph, pw, C)
        x = hidden_pt.view(1, 1, 1, gh, 2, gw, 2, 16).permute(0, 1, 3, 5, 2, 4, 6, 7).flatten(4, 7)
        x = F.linear(x, state_pt["visual_embeddings.in_layer.weight"], state_pt["visual_embeddings.in_layer.bias"])
        x = x.reshape(1, gh * gw, model_dim)
        if flash:
            x = x.float()

        # RoPE
        half_t, half_h, half_w = axes_dims[0] // 2, axes_dims[1] // 2, axes_dims[2] // 2
        freq_h = torch.exp((-np.log(10000.0) / half_h) * torch.arange(half_h, dtype=torch.float32))
        freq_w = torch.exp((-np.log(10000.0) / half_w) * torch.arange(half_w, dtype=torch.float32))
        angles = torch.zeros((gh, gw, head_dim // 2), dtype=torch.float32)
        angles[:, :, half_t : half_t + half_h] = torch.arange(gh)[:, None, None] * freq_h
        angles[:, :, half_t + half_h :] = torch.arange(gw)[None, :, None] * freq_w
        c, s = angles.cos(), angles.sin()
        rope = torch.stack((c, -s, s, c), -1).view(1, gh * gw, 1, head_dim // 2, 2, 2)

        def pt_rotate(t, w_norm):
            t = F.rms_norm(t.float(), (head_dim,), w_norm.float(), eps=torch.finfo(torch.float32).eps).bfloat16()
            return (rope * t.float().unflatten(-1, (head_dim // 2, 2)).unsqueeze(-2)).sum(-1).flatten(-2).bfloat16()

        for idx in range(2):
            prefix = f"visual_transformer_blocks.{idx}"
            if flash and idx == 1:
                x = x + F.linear(x.bfloat16(), state_pt["bridge.weight"]).float() + state_pt["bridge_bias"]
            m = state_pt[f"{prefix}.visual_modulation_table"][t_idx : t_idx + 1].view(1, 1, -1).chunk(6, dim=-1)
            bias = state_pt[f"{prefix}.xattn_bias_table"][t_idx : t_idx + 1].view(1, 1, -1)

            inp = (F.layer_norm(x.float(), (model_dim,)) * (1.0 + m[1].float()) + m[0].float()).bfloat16()
            if flash:
                q, k, v = F.linear(
                    inp,
                    state_pt[f"{prefix}.self_attention.qkv.weight"],
                    state_pt[f"{prefix}.self_attention.qkv.bias"],
                ).chunk(3, dim=-1)
                b_heads = flash_layout[idx][0]
            else:
                q = F.linear(
                    inp,
                    state_pt[f"{prefix}.self_attention.to_query.weight"],
                    state_pt[f"{prefix}.self_attention.to_query.bias"],
                )
                k = F.linear(
                    inp,
                    state_pt[f"{prefix}.self_attention.to_key.weight"],
                    state_pt[f"{prefix}.self_attention.to_key.bias"],
                )
                v = F.linear(
                    inp,
                    state_pt[f"{prefix}.self_attention.to_value.weight"],
                    state_pt[f"{prefix}.self_attention.to_value.bias"],
                )
                b_heads = num_heads

            q = pt_rotate(
                q.reshape(1, gh * gw, b_heads, head_dim), state_pt[f"{prefix}.self_attention.query_norm.weight"]
            )
            k = pt_rotate(
                k.reshape(1, gh * gw, b_heads, head_dim), state_pt[f"{prefix}.self_attention.key_norm.weight"]
            )
            v = v.reshape(1, gh * gw, b_heads, head_dim)
            # For tiny grid <= 31x31, Flash neighborhood window equals min(31, gh, gw) (made odd).
            if flash:
                win = min(31, gh, gw)
                win -= 1 - win % 2
                q4, k4, v4 = q.unflatten(1, (gh, gw)), k.unflatten(1, (gh, gw)), v.unflatten(1, (gh, gw))
                y4 = torch.empty_like(q4)
                for ii in range(gh):
                    a_i = max(0, min(ii - win // 2, gh - win))
                    for jj in range(gw):
                        b_j = max(0, min(jj - win // 2, gw - win))
                        y_ij = F.scaled_dot_product_attention(
                            q4[:, ii, jj].unsqueeze(2),
                            k4[:, a_i : a_i + win, b_j : b_j + win].flatten(1, 2).transpose(1, 2),
                            v4[:, a_i : a_i + win, b_j : b_j + win].flatten(1, 2).transpose(1, 2),
                        )
                        y4[:, ii, jj] = y_ij.squeeze(2)
                y = y4.reshape(1, gh * gw, -1)
            else:
                y = (
                    F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
                    .transpose(1, 2)
                    .reshape(1, gh * gw, -1)
                )

            attn_out = F.linear(
                y,
                state_pt[f"{prefix}.self_attention.out_layer.weight"],
                state_pt[f"{prefix}.self_attention.out_layer.bias"],
            )
            if flash:
                x = x + m[2].float() * attn_out.float() + bias
            else:
                x = (x.float() + m[2].float() * attn_out.float()).bfloat16()
                x = (x.float() + bias).bfloat16()

            ff_in = (F.layer_norm(x.float(), (model_dim,)) * (1.0 + m[4].float()) + m[3].float()).bfloat16()
            ff_out = F.linear(
                F.gelu(F.linear(ff_in, state_pt[f"{prefix}.feed_forward.in_layer.weight"])),
                state_pt[f"{prefix}.feed_forward.out_layer.weight"],
            )
            if flash:
                x = x + m[5].float() * ff_out.float()
            else:
                x = (x.float() + m[5].float() * ff_out.float()).bfloat16()

        # OutLayer
        time_embed = state_pt["time_embed_table"][t_idx : t_idx + 1]
        mod = F.linear(
            F.silu(time_embed),
            state_pt["out_layer.modulation.out_layer.weight"],
            state_pt["out_layer.modulation.out_layer.bias"],
        )
        shift, scale = mod.unsqueeze(1).chunk(2, dim=-1)
        x = x.reshape(1, 1, gh, gw, model_dim)
        x = (
            F.layer_norm(x.float(), (model_dim,)) * (scale.float()[:, None, None] + 1.0) + shift.float()[:, None, None]
        ).bfloat16()
        x = F.linear(x, state_pt["out_layer.out_layer.weight"], state_pt["out_layer.out_layer.bias"])
        expected_pt = (
            x.view(1, 1, gh, gw, 16, 1, 2, 2)
            .permute(0, 1, 5, 2, 6, 3, 7, 4)
            .flatten(1, 2)
            .flatten(2, 3)
            .flatten(3, 4)
            .float()
            .numpy()
        )

        # Forward pass in MLX.
        got_mlx = mlx_model(mx.array(hidden_pt.float().numpy()).astype(mx.bfloat16), timestep=0.244)
        mx.eval(got_mlx)
        got_np = np.asarray(got_mlx.astype(mx.float32))

        np.testing.assert_allclose(got_np, expected_pt, rtol=2e-2, atol=2e-2)

    def test_to_srgb_leaves_an_srgb_tagged_image_unchanged(self):
        from PIL import ImageCms

        pixels = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        image.info["icc_profile"] = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

        result = KandinskyImageSRUtil.to_srgb(image)

        np.testing.assert_array_equal(np.asarray(result), pixels)
        assert "icc_profile" not in result.info

    @pytest.mark.parametrize("overlap", [0.05, 0.25, 0.75])
    def test_vae_grid_tiles_are_distinct_and_overlap_at_the_allowed_bounds(self, overlap):
        for length in range(1040, 4112, 16):
            positions, tile_len = KandinskyImageSRUtil.vae_grid(length, 1024, overlap)
            assert len(set(positions)) == len(positions)
            assert positions[-1] + tile_len >= length
            assert all(b - a < tile_len for a, b in zip(positions, positions[1:]))

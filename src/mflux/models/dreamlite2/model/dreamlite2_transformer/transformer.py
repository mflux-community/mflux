from collections.abc import Mapping
from typing import Any

import mlx.core as mx
from mlx import nn

from mflux.models.dreamlite.model.dreamlite_unet.timestep_embedding import DreamLiteTimestepEmbedding
from mflux.models.dreamlite2.model.dreamlite2_transformer.blocks import (
    DreamLite2AdaLayerNormSingle,
    DreamLite2ConvNeXtBlock,
    DreamLite2RMSNorm,
    DreamLite2TextProjection,
    DreamLite2TransformerBlock,
)
from mflux.models.dreamlite2.model.dreamlite2_transformer.rope import (
    build_grid_positions,
    get_3d_mrope_freqs,
    pixel_shuffle_2x,
)


class DreamLite2Transformer2DModel(nn.Module):
    def __init__(
        self,
        in_channels: int = 32,
        out_channels: int | None = 32,
        num_attention_heads: int = 36,
        attention_head_dim: int = 32,
        num_layers: int = 16,
        num_cross_attention_heads: int = 16,
        cross_attention_head_dim: int = 72,
        cross_attention_dim: int = 1152,
        caption_channels: int = 1024,
        mlp_ratio: float = 2.5,
        attention_bias: bool = False,
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-6,
        qk_norm: str | None = "rms_norm",
        timestep_scale: float = 1.0,
        down_blocks: int = 3,
        up_blocks: int = 3,
        down_width: int = 384,
        down_kernel_size: int = 7,
        down_ffn_ratio: int = 3,
        use_rope: bool = True,
        rope_theta: float = 10000.0,
        rope_axes_dim: tuple[int, int, int] | None = (4, 6, 6),
        full_attention_layers_before: int = 2,
        full_attention_layers_after: int = 2,
        full_attention_layer_indices: list[int] | None = None,
        ref_t_scale: int = 10,
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        inner_dim = num_attention_heads * attention_head_dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.inner_dim = inner_dim
        self.attention_head_dim = attention_head_dim
        self.timestep_scale = float(timestep_scale)
        self.use_rope = bool(use_rope)
        self.rope_theta = float(rope_theta)
        self.rope_axes_dim = tuple(rope_axes_dim) if rope_axes_dim is not None else None
        self.ref_t_scale = int(ref_t_scale)
        self.full_attention_layer_indices = sorted({int(i) for i in (full_attention_layer_indices or [])})
        self._rope_cache: dict[tuple, tuple[mx.array, mx.array]] = {}

        self.time_embed = DreamLite2AdaLayerNormSingle(inner_dim)
        self.caption_projection = DreamLite2TextProjection(caption_channels, inner_dim)
        self.caption_norm = DreamLite2RMSNorm(inner_dim, eps=1e-5, elementwise_affine=True)

        block_kwargs = dict(
            dim=inner_dim,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            num_cross_attention_heads=num_cross_attention_heads,
            cross_attention_head_dim=cross_attention_head_dim,
            cross_attention_dim=cross_attention_dim,
            attention_bias=attention_bias,
            norm_elementwise_affine=norm_elementwise_affine,
            norm_eps=norm_eps,
            mlp_ratio=mlp_ratio,
            qk_norm=qk_norm,
        )
        self.transformer_blocks = [
            DreamLite2TransformerBlock(**block_kwargs, full_attention=False) for _ in range(num_layers)
        ]
        self.full_attention_blocks_before = [
            DreamLite2TransformerBlock(**block_kwargs, full_attention=True) for _ in range(full_attention_layers_before)
        ]
        self.full_attention_blocks_after = [
            DreamLite2TransformerBlock(**block_kwargs, full_attention=True) for _ in range(full_attention_layers_after)
        ]
        self.full_attention_blocks_interleaved = [
            DreamLite2TransformerBlock(**block_kwargs, full_attention=True) for _ in self.full_attention_layer_indices
        ]

        self.dl2_patch_embed = nn.Conv2d(in_channels, down_width, kernel_size=1)
        self.dl2_down_blocks_L0 = [
            DreamLite2ConvNeXtBlock(down_width, down_kernel_size, down_ffn_ratio, inner_dim) for _ in range(down_blocks)
        ]
        self.dl2_downsample0 = [
            nn.GroupNorm(num_groups=32, dims=down_width, pytorch_compatible=True),
            nn.Conv2d(down_width, down_width, kernel_size=2, stride=2),
        ]
        self.dl2_down_blocks_L1 = [
            DreamLite2ConvNeXtBlock(down_width, down_kernel_size, down_ffn_ratio, inner_dim) for _ in range(down_blocks)
        ]
        self.dl2_downsample1 = [
            nn.GroupNorm(num_groups=32, dims=down_width, pytorch_compatible=True),
            nn.Conv2d(down_width, inner_dim, kernel_size=2, stride=2),
        ]
        self.dl2_upsample1 = [nn.Conv2d(inner_dim, down_width * 4, kernel_size=1)]
        self.dl2_up_blocks_L1 = [
            DreamLite2ConvNeXtBlock(down_width, down_kernel_size, down_ffn_ratio, inner_dim) for _ in range(up_blocks)
        ]
        self.dl2_skip_fuse_L1 = [nn.Conv2d(down_width * 2, down_width, kernel_size=1) for _ in range(up_blocks)]
        self.dl2_upsample0 = [nn.Conv2d(down_width, down_width * 4, kernel_size=1)]
        self.dl2_up_blocks_L0 = [
            DreamLite2ConvNeXtBlock(down_width, down_kernel_size, down_ffn_ratio, inner_dim) for _ in range(up_blocks)
        ]
        self.dl2_skip_fuse_L0 = [nn.Conv2d(down_width * 2, down_width, kernel_size=1) for _ in range(up_blocks)]
        self.dl2_unpatch = nn.Conv2d(down_width, out_channels, kernel_size=1)
        # Index 0 holds the stateless sinusoidal basis slot so linear weights keep checkpoint indices 1 and 3
        self.dl2_time_mlp = [
            nn.Identity(),
            nn.Linear(256, inner_dim),
            nn.SiLU(),
            nn.Linear(inner_dim, inner_dim),
        ]

    def _get_image_rope(self, height: int, width: int, t_index: int) -> tuple[mx.array, mx.array]:
        key = (int(t_index), int(height), int(width))
        if key not in self._rope_cache:
            t_pos, h_pos, w_pos = build_grid_positions(height, width, t_index=t_index)
            cos, sin = get_3d_mrope_freqs(
                t_pos,
                h_pos,
                w_pos,
                self.attention_head_dim,
                axes_dim=self.rope_axes_dim,
                theta=self.rope_theta,
                dtype=mx.float32,
            )
            mx.eval(cos, sin)
            self._rope_cache[key] = (cos, sin)
        return self._rope_cache[key]

    def _get_packed_edit_rope(
        self,
        batch_size: int,
        target_height: int,
        target_width: int,
        reference_grids: list[list[tuple[int, int]]],
    ) -> tuple[mx.array, mx.array]:
        target_cos, target_sin = self._get_image_rope(target_height, target_width, t_index=0)
        batch_cos = []
        batch_sin = []
        for batch_index in range(batch_size):
            cos_parts = [target_cos]
            sin_parts = [target_sin]
            for slot_index, (ref_h, ref_w) in enumerate(reference_grids[batch_index]):
                ref_cos, ref_sin = self._get_image_rope(ref_h, ref_w, t_index=self.ref_t_scale * (slot_index + 1))
                cos_parts.append(ref_cos)
                sin_parts.append(ref_sin)
            batch_cos.append(mx.concatenate(cos_parts, axis=0))
            batch_sin.append(mx.concatenate(sin_parts, axis=0))
        return mx.stack(batch_cos, axis=0), mx.stack(batch_sin, axis=0)

    def _run_down_wing(self, x_nhwc: mx.array, film_t: mx.array, save_skips: bool):
        h = self.dl2_patch_embed(x_nhwc)
        skips_l0 = []
        for block in self.dl2_down_blocks_L0:
            h = block(h, film_t)
            if save_skips:
                skips_l0.append(h)
        h = self.dl2_downsample0[1](self.dl2_downsample0[0](h))
        skips_l1 = []
        for block in self.dl2_down_blocks_L1:
            h = block(h, film_t)
            if save_skips:
                skips_l1.append(h)
        h = self.dl2_downsample1[1](self.dl2_downsample1[0](h))
        return h, skips_l0, skips_l1

    def __call__(
        self,
        hidden_states: mx.array,
        encoder_hidden_states: mx.array,
        timestep: mx.array,
        encoder_attention_mask: mx.array | None = None,
        ref_latents: Mapping[str, Any] | None = None,
    ) -> mx.array:
        # hidden_states: NCHW [B, C, H, W]
        batch_size, _, height, width = hidden_states.shape
        if height % 4 or width % 4:
            raise ValueError(f"DreamLite2 requires latent H, W divisible by 4, got {height}x{width}")

        weight_dtype = self.dl2_patch_embed.weight.dtype
        x_nhwc = hidden_states.transpose(0, 2, 3, 1).astype(weight_dtype)
        cond_in = encoder_hidden_states.astype(weight_dtype)
        t_arr = timestep.astype(mx.float32)

        attn_bias = None
        if encoder_attention_mask is not None:
            if encoder_attention_mask.ndim == 2:
                attn_bias = (1.0 - encoder_attention_mask.astype(weight_dtype)) * (-10000.0)
            else:
                attn_bias = encoder_attention_mask.astype(weight_dtype)

        timestep_proj, _ = self.time_embed(t_arr, hidden_dtype=weight_dtype)
        film_sin = DreamLiteTimestepEmbedding.sinusoidal(t_arr, 256).astype(weight_dtype)
        film_t = self.dl2_time_mlp[3](self.dl2_time_mlp[2](self.dl2_time_mlp[1](film_sin)))

        cond = mx.fast.layer_norm(cond_in, None, None, 1e-6)
        cond = self.caption_projection(cond)
        cond = self.caption_norm(cond)

        h, skips_l0, skips_l1 = self._run_down_wing(x_nhwc, film_t, save_skips=True)
        mid_h, mid_w = h.shape[1], h.shape[2]
        target_tokens = mid_h * mid_w
        tokens = h.reshape(batch_size, target_tokens, self.inner_dim)

        has_refs = ref_latents is not None
        if has_refs:
            lat_list = ref_latents["latents"]
            batch_idx = [int(v) for v in ref_latents["batch_idx"]]
            slot_idx = [int(v) for v in ref_latents["slot_idx"]]
            num_ref = int(ref_latents["num_ref"])
            ref_grids: list[list[tuple[int, int] | None]] = [[None] * num_ref for _ in range(batch_size)]
            ref_toks: list[list[mx.array | None]] = [[None] * num_ref for _ in range(batch_size)]

            shape_groups: dict[tuple[int, int], list[int]] = {}
            for flat_i, lat in enumerate(lat_list):
                shape = (int(lat.shape[1]), int(lat.shape[2]))
                shape_groups.setdefault(shape, []).append(flat_i)

            for indices in shape_groups.values():
                # latents in ref_latents are CHW; convert to NHWC for the shared Down wing
                group = mx.stack([lat_list[i].transpose(1, 2, 0) for i in indices], axis=0).astype(weight_dtype)
                owners = mx.array([batch_idx[i] for i in indices], dtype=mx.int32)
                group_mid, _, _ = self._run_down_wing(group, film_t[owners], save_skips=False)
                rh, rw = int(group_mid.shape[1]), int(group_mid.shape[2])
                if rh * rw != target_tokens:
                    raise ValueError(
                        f"Reference middle grid {rh}x{rw} ({rh * rw}) != target {mid_h}x{mid_w} ({target_tokens})"
                    )
                g_toks = group_mid.reshape(len(indices), target_tokens, self.inner_dim)
                for g_i, flat_i in enumerate(indices):
                    ob, os_ = batch_idx[flat_i], slot_idx[flat_i]
                    ref_grids[ob][os_] = (rh, rw)
                    ref_toks[ob][os_] = g_toks[g_i]

            packed = [mx.concatenate([tokens[b], *ref_toks[b]], axis=0) for b in range(batch_size)]
            tokens = mx.stack(packed, axis=0)
            rope = self._get_packed_edit_rope(batch_size, mid_h, mid_w, ref_grids)  # type: ignore[arg-type]
        else:
            rope = self._get_image_rope(mid_h, mid_w, t_index=0) if self.use_rope else None

        if self.full_attention_layer_indices:
            interleaved = dict(zip(self.full_attention_layer_indices, self.full_attention_blocks_interleaved))
            for idx, block in enumerate(self.transformer_blocks):
                if idx in interleaved:
                    tokens = interleaved[idx](tokens, cond, attn_bias, timestep_proj, rope)
                tokens = block(tokens, cond, attn_bias, timestep_proj, rope)
        else:
            for block in self.full_attention_blocks_before:
                tokens = block(tokens, cond, attn_bias, timestep_proj, rope)
            for block in self.transformer_blocks:
                tokens = block(tokens, cond, attn_bias, timestep_proj, rope)
            for block in self.full_attention_blocks_after:
                tokens = block(tokens, cond, attn_bias, timestep_proj, rope)

        if has_refs:
            tokens = tokens[:, :target_tokens, :]
        h = tokens.reshape(batch_size, mid_h, mid_w, self.inner_dim)

        h = pixel_shuffle_2x(self.dl2_upsample1[0](h))
        for block, fuse, skip in zip(self.dl2_up_blocks_L1, self.dl2_skip_fuse_L1, reversed(skips_l1)):
            h = block(fuse(mx.concatenate([h, skip], axis=-1)), film_t)

        h = pixel_shuffle_2x(self.dl2_upsample0[0](h))
        for block, fuse, skip in zip(self.dl2_up_blocks_L0, self.dl2_skip_fuse_L0, reversed(skips_l0)):
            h = block(fuse(mx.concatenate([h, skip], axis=-1)), film_t)

        out = self.dl2_unpatch(h)
        return out.transpose(0, 3, 1, 2)

import mlx.core as mx
from mlx import nn

from mflux.models.kandinsky_imagesr.model.kandinsky_imagesr_transformer.attention import Kandinsky5Attention
from mflux.models.kandinsky_imagesr.model.kandinsky_imagesr_transformer.feed_forward import Kandinsky5FeedForward


class KandinskyImageSRBakedBlock(nn.Module):
    _FFN_CHUNK_SIZE = 32768

    def __init__(
        self,
        model_dim: int,
        ff_dim: int,
        head_dim: int,
        num_timesteps: int,
        num_heads: int | None = None,
        fused_qkv: bool = False,
    ):
        super().__init__()
        self.visual_modulation_table = mx.zeros((num_timesteps, 6 * model_dim), dtype=mx.bfloat16)
        self.xattn_bias_table = mx.zeros((num_timesteps, model_dim), dtype=mx.float32)
        self.self_attention = Kandinsky5Attention(
            num_channels=model_dim,
            head_dim=head_dim,
            num_heads=num_heads,
            fused_qkv=fused_qkv,
        )
        self.feed_forward = Kandinsky5FeedForward(model_dim, ff_dim)

    def __call__(
        self,
        visual_embed: mx.array,
        rotary_emb: tuple[mx.array, mx.array],
        timestep_index: int,
        spatial_shape: tuple[int, int] | None = None,
        flash: bool = False,
    ) -> mx.array:
        modulation = self.visual_modulation_table[timestep_index : timestep_index + 1][:, None, :]
        shift_sa, scale_sa, gate_sa, shift_ff, scale_ff, gate_ff = mx.split(modulation, 6, axis=-1)
        baked_bias = self.xattn_bias_table[timestep_index : timestep_index + 1][:, None, :]

        compute_dtype = mx.bfloat16
        residual_dtype = mx.float32 if flash else visual_embed.dtype

        x = visual_embed.astype(mx.float32)
        visual_out = (
            mx.fast.layer_norm(x, None, None, 1e-5) * (scale_sa.astype(mx.float32) + 1.0) + shift_sa.astype(mx.float32)
        ).astype(compute_dtype)
        visual_out = self.self_attention(
            visual_out,
            rotary_emb=rotary_emb,
            spatial_shape=spatial_shape,
            neighborhood=flash,
        )
        x = x + gate_sa.astype(mx.float32) * visual_out.astype(mx.float32)
        if not flash:
            x = x.astype(residual_dtype).astype(mx.float32)
        x = x + baked_bias.astype(mx.float32)
        if not flash:
            x = x.astype(residual_dtype).astype(mx.float32)

        if flash and x.shape[1] > self._FFN_CHUNK_SIZE:
            ff_chunks: list[mx.array] = []
            for start in range(0, x.shape[1], self._FFN_CHUNK_SIZE):
                chunk = x[:, start : start + self._FFN_CHUNK_SIZE]
                chunk_norm = (
                    mx.fast.layer_norm(chunk, None, None, 1e-5) * (scale_ff.astype(mx.float32) + 1.0)
                    + shift_ff.astype(mx.float32)
                ).astype(compute_dtype)
                ff_chunks.append(chunk + gate_ff.astype(mx.float32) * self.feed_forward(chunk_norm).astype(mx.float32))
            return mx.concatenate(ff_chunks, axis=1).astype(residual_dtype)

        visual_out = (
            mx.fast.layer_norm(x, None, None, 1e-5) * (scale_ff.astype(mx.float32) + 1.0) + shift_ff.astype(mx.float32)
        ).astype(compute_dtype)
        visual_out = self.feed_forward(visual_out)
        return (x + gate_ff.astype(mx.float32) * visual_out.astype(mx.float32)).astype(residual_dtype)

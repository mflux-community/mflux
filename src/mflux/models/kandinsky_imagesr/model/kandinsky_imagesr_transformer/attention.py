import mlx.core as mx
import numpy as np
from mlx import nn

from mflux.models.kandinsky_imagesr.model.kandinsky_imagesr_transformer.rope import Kandinsky5RoPE3D


class Kandinsky5Attention(nn.Module):
    _FP32_EPS = float(np.finfo(np.float32).eps)

    def __init__(
        self,
        num_channels: int,
        head_dim: int,
        num_heads: int | None = None,
        fused_qkv: bool = False,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.num_heads = num_channels // head_dim if num_heads is None else num_heads
        self.inner_dim = self.num_heads * head_dim
        self.fused_qkv = fused_qkv
        self.scale = head_dim**-0.5

        if fused_qkv:
            self.qkv = nn.Linear(num_channels, self.inner_dim * 3, bias=True)
        else:
            self.to_query = nn.Linear(num_channels, self.inner_dim, bias=True)
            self.to_key = nn.Linear(num_channels, self.inner_dim, bias=True)
            self.to_value = nn.Linear(num_channels, self.inner_dim, bias=True)

        self.query_norm = nn.RMSNorm(head_dim, eps=self._FP32_EPS)
        self.key_norm = nn.RMSNorm(head_dim, eps=self._FP32_EPS)
        self.out_layer = nn.Linear(self.inner_dim, num_channels, bias=True)

    def __call__(
        self,
        hidden_states: mx.array,
        rotary_emb: tuple[mx.array, mx.array],
        spatial_shape: tuple[int, int] | None = None,
        neighborhood: bool = False,
    ) -> mx.array:
        batch_size, seq_len, _ = hidden_states.shape

        if self.fused_qkv:
            qkv = self.qkv(hidden_states)
            query, key, value = mx.split(qkv, 3, axis=-1)
        else:
            query = self.to_query(hidden_states)
            key = self.to_key(hidden_states)
            value = self.to_value(hidden_states)

        query = query.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        key = key.reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        value = value.reshape(batch_size, seq_len, self.num_heads, self.head_dim)

        query = self._norm_qk(query, self.query_norm)
        key = self._norm_qk(key, self.key_norm)

        cos, sin = rotary_emb
        query = Kandinsky5RoPE3D.apply_rotary(query, cos, sin)
        key = Kandinsky5RoPE3D.apply_rotary(key, cos, sin)

        if neighborhood:
            if spatial_shape is None:
                raise ValueError("spatial_shape is required for neighborhood attention")
            h, w = spatial_shape
            window = min(31, h, w)
            window -= 1 - window % 2
            attn_out = self.neighborhood_sdpa(
                query.reshape(batch_size, h, w, self.num_heads, self.head_dim),
                key.reshape(batch_size, h, w, self.num_heads, self.head_dim),
                value.reshape(batch_size, h, w, self.num_heads, self.head_dim),
                window=window,
            ).reshape(batch_size, seq_len, self.inner_dim)
        else:
            query = query.transpose(0, 2, 1, 3)
            key = key.transpose(0, 2, 1, 3)
            value = value.transpose(0, 2, 1, 3)
            attn_out = mx.fast.scaled_dot_product_attention(query, key, value, scale=self.scale)
            attn_out = attn_out.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.inner_dim)

        return self.out_layer(attn_out)

    @staticmethod
    def neighborhood_sdpa(
        q: mx.array,
        k: mx.array,
        v: mx.array,
        window: int,
    ) -> mx.array:
        # Exact non-causal 2D neighborhood attention with shifted edge windows over 16x16 query tiles.
        batch_size, h, w, heads, head_dim = q.shape
        scale = head_dim**-0.5
        row_blocks: list[mx.array] = []

        for i in range(0, h, 16):
            end_i, left_r, right_r, mr = Kandinsky5Attention._span_1d(i, h, window)
            q_h = end_i - i
            k_h = right_r - left_r
            col_blocks: list[mx.array] = []

            for j in range(0, w, 16):
                end_j, left_c, right_c, mc = Kandinsky5Attention._span_1d(j, w, window)
                q_w = end_j - j
                k_w = right_c - left_c

                mask = (mr[:, None, :, None] & mc[None, :, None, :]).reshape(1, 1, q_h * q_w, k_h * k_w)
                q_tile = q[:, i:end_i, j:end_j].reshape(batch_size, q_h * q_w, heads, head_dim).transpose(0, 2, 1, 3)
                k_tile = (
                    k[:, left_r:right_r, left_c:right_c]
                    .reshape(batch_size, k_h * k_w, heads, head_dim)
                    .transpose(0, 2, 1, 3)
                )
                v_tile = (
                    v[:, left_r:right_r, left_c:right_c]
                    .reshape(batch_size, k_h * k_w, heads, head_dim)
                    .transpose(0, 2, 1, 3)
                )
                y = mx.fast.scaled_dot_product_attention(q_tile, k_tile, v_tile, scale=scale, mask=mask)
                col_blocks.append(y.transpose(0, 2, 1, 3).reshape(batch_size, q_h, q_w, heads, head_dim))

            row_blocks.append(mx.concatenate(col_blocks, axis=2))

        return mx.concatenate(row_blocks, axis=1)

    @staticmethod
    def _span_1d(start: int, size: int, window: int) -> tuple[int, int, int, mx.array]:
        end = min(start + 16, size)
        anchor = mx.clip(mx.arange(start, end) - window // 2, 0, size - window)
        left = max(0, min(start - window // 2, size - window))
        right = max(window, min(end + window // 2, size))
        delta = mx.arange(left, right)[None, :] - anchor[:, None]
        mask = (delta >= 0) & (delta < window)
        return end, left, right, mask

    @staticmethod
    def _norm_qk(x: mx.array, norm: nn.RMSNorm) -> mx.array:
        return mx.fast.rms_norm(
            x.astype(mx.float32),
            norm.weight.astype(mx.float32),
            Kandinsky5Attention._FP32_EPS,
        ).astype(x.dtype)

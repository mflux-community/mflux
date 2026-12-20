import math

import mlx.core as mx
from mlx import nn


class Kandinsky5RoPE3D(nn.Module):
    def __init__(
        self,
        axes_dims: tuple[int, int, int] = (32, 48, 48),
        max_period: float = 10000.0,
    ):
        super().__init__()
        self.axes_dims = axes_dims
        self.max_period = max_period

    def __call__(
        self,
        height: int,
        width: int,
        duration: int = 1,
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> tuple[mx.array, mx.array]:
        freqs_t = self._get_freqs(self.axes_dims[0] // 2)
        freqs_h = self._get_freqs(self.axes_dims[1] // 2)
        freqs_w = self._get_freqs(self.axes_dims[2] // 2)

        args_t = (mx.arange(duration, dtype=mx.float32)[:, None] * freqs_t[None, :]) / scale_factor[0]
        args_h = (mx.arange(height, dtype=mx.float32)[:, None] * freqs_h[None, :]) / scale_factor[1]
        args_w = (mx.arange(width, dtype=mx.float32)[:, None] * freqs_w[None, :]) / scale_factor[2]

        args_t = mx.broadcast_to(args_t[None, :, None, None, :], (1, duration, height, width, freqs_t.shape[0]))
        args_h = mx.broadcast_to(args_h[None, None, :, None, :], (1, duration, height, width, freqs_h.shape[0]))
        args_w = mx.broadcast_to(args_w[None, None, None, :, :], (1, duration, height, width, freqs_w.shape[0]))

        angles = mx.concatenate([args_t, args_h, args_w], axis=-1).reshape(1, duration * height * width, 1, -1)
        return mx.cos(angles), mx.sin(angles)

    @staticmethod
    def apply_rotary(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        x_f32 = x.astype(mx.float32)
        x_even = x_f32[..., 0::2]
        x_odd = x_f32[..., 1::2]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        out = mx.stack([out_even, out_odd], axis=-1).reshape(x.shape)
        return out.astype(x.dtype)

    def _get_freqs(self, dim: int) -> mx.array:
        return mx.exp(-math.log(self.max_period) * mx.arange(dim, dtype=mx.float32) / dim)

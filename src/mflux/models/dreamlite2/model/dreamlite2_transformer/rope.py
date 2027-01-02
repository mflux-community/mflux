import mlx.core as mx
from mlx import nn


def build_grid_positions(height: int, width: int, t_index: int = 0) -> tuple[mx.array, mx.array, mx.array]:
    rows = mx.arange(height, dtype=mx.int32)
    columns = mx.arange(width, dtype=mx.int32)
    grid_h = mx.broadcast_to(rows[:, None], (height, width)).reshape(-1)
    grid_w = mx.broadcast_to(columns[None, :], (height, width)).reshape(-1)
    grid_t = mx.full((height * width,), int(t_index), dtype=mx.int32)
    return grid_t, grid_h, grid_w


def get_3d_mrope_freqs(
    t_pos: mx.array,
    h_pos: mx.array,
    w_pos: mx.array,
    head_dim: int,
    axes_dim: tuple[int, int, int] | None = None,
    theta: float = 10000.0,
    dtype: mx.Dtype = mx.float32,
) -> tuple[mx.array, mx.array]:
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    half = head_dim // 2
    if axes_dim is None:
        time_dim = half // 3
        remainder = half - time_dim
        height_dim = remainder // 2
        width_dim = remainder - height_dim
        axes_dim = (time_dim, height_dim, width_dim)
    if sum(axes_dim) != half:
        raise ValueError(f"axes_dim {axes_dim} must sum to head_dim//2 = {half}")

    def axis_freqs(position: mx.array, dimension: int) -> mx.array:
        if dimension == 0:
            return mx.zeros((position.shape[0], 0), dtype=mx.float32)
        inverse = 1.0 / (theta ** (mx.arange(0, dimension, dtype=mx.float32) / dimension))
        return position.astype(mx.float32)[:, None] * inverse[None, :]

    angles = mx.concatenate(
        [
            axis_freqs(t_pos, axes_dim[0]),
            axis_freqs(h_pos, axes_dim[1]),
            axis_freqs(w_pos, axes_dim[2]),
        ],
        axis=-1,
    )
    embedding = mx.concatenate([angles, angles], axis=-1)
    return mx.cos(embedding).astype(dtype), mx.sin(embedding).astype(dtype)


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_rope(
    query: mx.array,
    key: mx.array,
    cosine: mx.array,
    sine: mx.array,
) -> tuple[mx.array, mx.array]:
    if cosine.ndim == 2 and sine.ndim == 2:
        cos = cosine[None, None].astype(query.dtype)
        sin = sine[None, None].astype(query.dtype)
    elif cosine.ndim == 3 and sine.ndim == 3:
        cos = cosine[:, None].astype(query.dtype)
        sin = sine[:, None].astype(query.dtype)
    else:
        raise ValueError(f"RoPE cosine/sine must both be [N,D] or [B,N,D], got {cosine.shape} and {sine.shape}")
    return (
        query * cos + _rotate_half(query) * sin,
        key * cos + _rotate_half(key) * sin,
    )


def pixel_shuffle_2x(x: mx.array) -> mx.array:
    # NHWC (B, H, W, C*4) matching PyTorch NCHW PixelShuffle(2) channel layout (C, r, r)
    batch, height, width, channels_x4 = x.shape
    channels = channels_x4 // 4
    x = x.reshape(batch, height, width, channels, 2, 2)
    x = x.transpose(0, 1, 4, 2, 5, 3)
    return x.reshape(batch, height * 2, width * 2, channels)


class PlainFFN(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 2.5):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(self.act(self.fc1(x)))

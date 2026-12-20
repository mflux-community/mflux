import math

import mlx.core as mx
from mlx import nn


class Kandinsky5VisualEmbeddings(nn.Module):
    def __init__(
        self,
        visual_dim: int,
        model_dim: int,
        patch_size: tuple[int, int, int] = (1, 2, 2),
    ):
        super().__init__()
        self.patch_size = patch_size
        self.in_layer = nn.Linear(math.prod(patch_size) * visual_dim, model_dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        batch_size, duration, height, width, dim = x.shape
        pt, ph, pw = self.patch_size
        x = (
            x.reshape(batch_size, duration // pt, pt, height // ph, ph, width // pw, pw, dim)
            .transpose(0, 1, 3, 5, 2, 4, 6, 7)
            .reshape(batch_size, duration // pt, height // ph, width // pw, pt * ph * pw * dim)
        )
        return self.in_layer(x)

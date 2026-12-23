import math

import mlx.core as mx
from mlx import nn


class Kandinsky5Modulation(nn.Module):
    def __init__(self, time_dim: int, model_dim: int, num_params: int):
        super().__init__()
        self.out_layer = nn.Linear(time_dim, num_params * model_dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.out_layer(nn.silu(x))


class Kandinsky5OutLayer(nn.Module):
    def __init__(
        self,
        model_dim: int,
        time_dim: int,
        visual_dim: int,
        patch_size: tuple[int, int, int] = (1, 2, 2),
    ):
        super().__init__()
        self.patch_size = patch_size
        self.visual_dim = visual_dim
        self.modulation = Kandinsky5Modulation(time_dim, model_dim, 2)
        self.out_layer = nn.Linear(model_dim, math.prod(patch_size) * visual_dim, bias=True)

    def __call__(self, visual_embed: mx.array, time_embed: mx.array) -> mx.array:
        mod = self.modulation(time_embed.astype(mx.float32))
        shift, scale = mx.split(mod, 2, axis=-1)
        shift = shift[:, None, None, None, :].astype(mx.float32)
        scale = scale[:, None, None, None, :].astype(mx.float32)

        normed = mx.fast.layer_norm(visual_embed.astype(mx.float32), None, None, 1e-5)
        visual_embed = (normed * (scale + 1.0) + shift).astype(mx.bfloat16)

        x = self.out_layer(visual_embed)
        batch_size, duration, height, width, _ = x.shape
        pt, ph, pw = self.patch_size
        # OutLayer unpacks (C, pt, ph, pw), distinct from VisualEmbeddings' (pt, ph, pw, C).
        return (
            x.reshape(batch_size, duration, height, width, self.visual_dim, pt, ph, pw)
            .transpose(0, 1, 5, 2, 6, 3, 7, 4)
            .reshape(batch_size, duration * pt, height * ph, width * pw, self.visual_dim)
        )

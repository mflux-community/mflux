import mlx.core as mx
from mlx import nn


class DreamLite2TinyBlock(nn.Module):
    def __init__(self, channels: int, use_midblock_gn: bool = False):
        super().__init__()
        # Odd indices keep diffusers' ReLU positions so conv.0/2/4 names match the checkpoint
        self.conv = [
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        ]
        self.pool = None
        if use_midblock_gn:
            hidden = channels * 4
            self.pool = [
                nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups=4, dims=hidden, pytorch_compatible=True),
                nn.ReLU(),
                nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            ]

    def __call__(self, x: mx.array) -> mx.array:
        if self.pool is not None:
            pooled = x
            for layer in self.pool:
                pooled = layer(pooled)
            x = x + pooled
        residual = x
        for layer in self.conv:
            x = layer(x)
        return nn.relu(x + residual)


class DreamLite2TinyEncoder(nn.Module):
    def __init__(self, channels: int, latent_channels: int):
        super().__init__()
        self.layers: list[nn.Module] = [
            nn.Conv2d(3, channels, kernel_size=3, padding=1),
            DreamLite2TinyBlock(channels),
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, bias=False),
            DreamLite2TinyBlock(channels),
            DreamLite2TinyBlock(channels),
            DreamLite2TinyBlock(channels),
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, bias=False),
            DreamLite2TinyBlock(channels),
            DreamLite2TinyBlock(channels),
            DreamLite2TinyBlock(channels),
            nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1, bias=False),
            DreamLite2TinyBlock(channels, use_midblock_gn=True),
            DreamLite2TinyBlock(channels, use_midblock_gn=True),
            DreamLite2TinyBlock(channels, use_midblock_gn=True),
            nn.Conv2d(channels, latent_channels, kernel_size=3, padding=1),
        ]

    def __call__(self, x: mx.array) -> mx.array:
        hidden = (x + 1.0) * 0.5
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden


class DreamLite2TinyDecoder(nn.Module):
    def __init__(self, channels: int, latent_channels: int):
        super().__init__()
        # Clamp is stateless tanh(x/3)*3 in forward; diffusers layers.* starts at Conv2d(32, 64)
        self.layers: list[nn.Module] = [
            nn.Conv2d(latent_channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            DreamLite2TinyBlock(channels, use_midblock_gn=True),
            DreamLite2TinyBlock(channels, use_midblock_gn=True),
            DreamLite2TinyBlock(channels, use_midblock_gn=True),
            nn.Upsample(scale_factor=2.0, mode="nearest"),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            DreamLite2TinyBlock(channels),
            DreamLite2TinyBlock(channels),
            DreamLite2TinyBlock(channels),
            nn.Upsample(scale_factor=2.0, mode="nearest"),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            DreamLite2TinyBlock(channels),
            DreamLite2TinyBlock(channels),
            DreamLite2TinyBlock(channels),
            nn.Upsample(scale_factor=2.0, mode="nearest"),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            DreamLite2TinyBlock(channels),
            nn.Conv2d(channels, 3, kernel_size=3, padding=1),
        ]

    def __call__(self, latents: mx.array) -> mx.array:
        hidden = mx.tanh(latents / 3.0) * 3.0
        for layer in self.layers:
            hidden = layer(hidden)
        return mx.clip(hidden * 2.0 - 1.0, -1.0, 1.0)


class DreamLite2TAEF2(nn.Module):
    CHANNELS = 64
    latent_channels = 32
    spatial_scale = 8
    scaling_factor = 1.137
    shift_factor = 0.0
    supports_implicit_tiling = False

    def __init__(self, scaling_factor: float = 1.137, shift_factor: float = 0.0):
        super().__init__()
        self.scaling_factor = float(scaling_factor)
        self.shift_factor = float(shift_factor)
        self.encoder = DreamLite2TinyEncoder(self.CHANNELS, self.latent_channels)
        self.decoder = DreamLite2TinyDecoder(self.CHANNELS, self.latent_channels)

    def encode(self, image: mx.array) -> mx.array:
        dtype = self.encoder.layers[0].weight.dtype
        out = self.encoder(image.astype(dtype).transpose(0, 2, 3, 1)).transpose(0, 3, 1, 2)
        return out.astype(image.dtype)

    def decode(self, latents: mx.array) -> mx.array:
        dtype = self.decoder.layers[0].weight.dtype
        out = self.decoder(latents.astype(dtype).transpose(0, 2, 3, 1)).transpose(0, 3, 1, 2)
        return out.astype(latents.dtype)

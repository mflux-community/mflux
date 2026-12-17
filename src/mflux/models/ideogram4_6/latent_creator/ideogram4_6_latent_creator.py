import mlx.core as mx

from mflux.models.ideogram4.latent_creator import Ideogram4LatentCreator


class Ideogram46LatentCreator:
    PATCH = 2
    AE_SCALE = 8
    MIN_DIMENSION = 256
    MAX_DIMENSION = 8192
    MAX_PIXELS = 4096 * 4096
    MAX_ASPECT_RATIO = 6
    DIMENSION_STEP = PATCH * AE_SCALE

    @staticmethod
    def validate_dimensions(*, width: int, height: int) -> None:
        cls = Ideogram46LatentCreator
        for label, value in (("width", width), ("height", height)):
            if not cls.MIN_DIMENSION <= value <= cls.MAX_DIMENSION:
                raise ValueError(f"{label} must be in [{cls.MIN_DIMENSION}, {cls.MAX_DIMENSION}], got {value}")
            if value % cls.DIMENSION_STEP:
                raise ValueError(f"{label} must be a multiple of {cls.DIMENSION_STEP}, got {value}")
        if width * height > cls.MAX_PIXELS:
            raise ValueError(f"width x height must be at most 4096 x 4096 pixels in total, got {width}x{height}")
        if max(width, height) > cls.MAX_ASPECT_RATIO * min(width, height):
            raise ValueError(f"the aspect ratio must be at most {cls.MAX_ASPECT_RATIO}:1, got {width}x{height}")

    @staticmethod
    def grid_shape(*, height: int, width: int) -> tuple[int, int]:
        step = Ideogram46LatentCreator.DIMENSION_STEP
        return height // step, width // step

    @staticmethod
    def create_noise(seed: int, height: int, width: int, latent_dim: int = 128) -> mx.array:
        return Ideogram4LatentCreator.create_noise(seed=seed, height=height, width=width, latent_dim=latent_dim)

    @staticmethod
    def pack_latents(latents: mx.array, height: int, width: int) -> mx.array:
        # VAE latents (B, C, H/8, W/8) -> normalized tokens (B, H/16 * W/16, 4C), the inverse of unpack_latents.
        if latents.ndim == 5:
            latents = latents[:, :, 0]
        batch_size, channels = latents.shape[0], latents.shape[1]
        grid_h, grid_w = Ideogram46LatentCreator.grid_shape(height=height, width=width)
        patch = Ideogram46LatentCreator.PATCH
        shift, scale = Ideogram4LatentCreator.get_latent_norm()
        latents = latents.astype(mx.float32).reshape(batch_size, channels, grid_h, patch, grid_w, patch)
        latents = latents.transpose(0, 2, 4, 3, 5, 1).reshape(batch_size, grid_h * grid_w, patch * patch * channels)
        return (latents - shift[None, None, :]) / scale[None, None, :]

    @staticmethod
    def unpack_latents(latents: mx.array, height: int, width: int) -> mx.array:
        # Float32, not the bf16 of Ideogram 4: the 4.6 VAE decodes in float32.
        batch_size = latents.shape[0]
        grid_h, grid_w = Ideogram46LatentCreator.grid_shape(height=height, width=width)
        patch = Ideogram46LatentCreator.PATCH
        shift, scale = Ideogram4LatentCreator.get_latent_norm()
        latents = latents.astype(mx.float32) * scale[None, None, :] + shift[None, None, :]
        channels = latents.shape[-1] // (patch * patch)
        latents = latents.reshape(batch_size, grid_h, grid_w, patch, patch, channels).transpose(0, 5, 1, 3, 2, 4)
        return latents.reshape(batch_size, channels, grid_h * patch, grid_w * patch)

import mlx.core as mx
import numpy as np
import PIL.Image

from mflux.models.common.vae.tiling_config import TilingConfig
from mflux.models.common.vae.vae_util import VAEUtil
from mflux.models.ideogram4.latent_creator import Ideogram4LatentCreator
from mflux.models.ideogram4_6.latent_creator.ideogram4_6_latent_creator import Ideogram46LatentCreator


class Ideogram46ReferenceImages:
    REF_PATCH = 4
    SIDE_STEP = Ideogram46LatentCreator.AE_SCALE * REF_PATCH
    MAX_REFERENCE_PIXELS = 4096 * 4096
    MAX_REFERENCE_TOKENS = 20480

    @staticmethod
    def snap_size(size: tuple[int, int]) -> tuple[int, int]:
        # (width, height) scaled down to at most 4096 x 4096 pixels in total, each side a multiple of 32.
        step = Ideogram46ReferenceImages.SIDE_STEP
        width, height = size
        limit = Ideogram46ReferenceImages.MAX_REFERENCE_PIXELS
        scale = min(1.0, (limit / float(width * height)) ** 0.5)
        width, height = max(step, int(width * scale) // step * step), max(step, int(height * scale) // step * step)
        # A side raised to the 32-pixel minimum can put a very thin image over the limit again: shorten the long side.
        if width * height > limit:
            if width >= height:
                width = max(step, limit // height // step * step)
            else:
                height = max(step, limit // width // step * step)
        return width, height

    @staticmethod
    def auto_output_size(size: tuple[int, int]) -> tuple[int, int]:
        # The size an edit is generated at when it follows the first reference: the 32-pixel grid of the reference
        # tokens. When that breaks an output limit (272 x 1632 becomes 256 x 1632, over 6:1), the 16-pixel output grid,
        # and when only the rounding put a reference of at most 6:1 over the aspect limit, the long side cut to that
        # limit (271 x 1626 becomes 256 x 1616, then 256 x 1536). A reference over 6:1 itself is left to be rejected.
        snapped = Ideogram46ReferenceImages.snap_size(size)
        step = Ideogram46LatentCreator.DIMENSION_STEP
        ratio = Ideogram46LatentCreator.MAX_ASPECT_RATIO
        scale = min(1.0, (Ideogram46LatentCreator.MAX_PIXELS / float(size[0] * size[1])) ** 0.5)
        width, height = int(size[0] * scale) // step * step, int(size[1] * scale) // step * step
        fine = (width, height)
        if max(size) <= ratio * min(size):
            fine = (min(width, ratio * height), min(height, ratio * width))
        for width, height in (snapped, fine):
            try:
                Ideogram46LatentCreator.validate_dimensions(width=width, height=height)
            except ValueError:
                continue
            return width, height
        return snapped

    @staticmethod
    def check_token_budget(sizes: list[tuple[int, int]]) -> list[tuple[int, int]]:
        step = Ideogram46ReferenceImages.SIDE_STEP
        snapped = [Ideogram46ReferenceImages.snap_size(size) for size in sizes]
        tokens = sum((width // step) * (height // step) for width, height in snapped)
        if tokens > Ideogram46ReferenceImages.MAX_REFERENCE_TOKENS:
            raise ValueError(
                f"The reference images need {tokens} tokens at sizes {snapped}; "
                f"the limit is {Ideogram46ReferenceImages.MAX_REFERENCE_TOKENS}. Use fewer or smaller images."
            )
        return snapped

    @staticmethod
    def generation_size(
        reference_sizes: list[tuple[int, int]], width: int | None, height: int | None
    ) -> tuple[int, int]:
        # The size the model runs at, checked together with the reference token budget. Needs no weights, so the
        # command calls it before it loads any.
        if (width is None) != (height is None):
            raise ValueError("pass both width and height, or neither")
        Ideogram46ReferenceImages.check_token_budget(reference_sizes)
        if width is None or height is None:
            width, height = Ideogram46ReferenceImages.auto_output_size(reference_sizes[0])
        Ideogram46LatentCreator.validate_dimensions(width=width, height=height)
        return width, height

    @staticmethod
    def prepare(images: list[PIL.Image.Image]) -> list[PIL.Image.Image]:
        sizes = Ideogram46ReferenceImages.check_token_budget([image.size for image in images])
        return [
            image if size == image.size else image.resize(size, PIL.Image.Resampling.BICUBIC)
            for image, size in zip(images, sizes)
        ]

    @staticmethod
    def encode(
        vae,
        references: list[PIL.Image.Image],
        start_position: int,
        tiling_config: TilingConfig | None = None,
    ) -> tuple[mx.array, np.ndarray]:
        # Returns the reference tokens (N, 512) and their 3-axis positions (N, 3), which follow the text positions.
        latents, blocks, next_start = [], [], 0
        for reference in references:
            tokens, grid_h, grid_w = Ideogram46ReferenceImages._encode_one(vae, reference, tiling_config)
            latents.append(tokens)
            # Qwen-VL mRoPE over [vision_start, image tokens] per reference, as in the reference pipeline.
            offset = next_start + 1
            h_idx, w_idx = np.divmod(np.arange(grid_h * grid_w, dtype=np.int64), grid_w)
            blocks.append(np.stack([np.zeros_like(h_idx), h_idx, w_idx], axis=1) + offset)
            next_start = offset + max(grid_h, grid_w)
        positions = np.concatenate(blocks)
        ref_latents = mx.concatenate(latents, axis=0)
        mx.eval(ref_latents)
        return ref_latents, positions - positions.min() + start_position

    @staticmethod
    def _encode_one(vae, reference: PIL.Image.Image, tiling_config: TilingConfig | None) -> tuple[mx.array, int, int]:
        image = mx.array(np.asarray(reference, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
        z = VAEUtil.encode(vae=vae, image=image, tiling_config=tiling_config)
        if z.ndim == 5:
            z = z[:, :, 0]
        z = z.astype(mx.float32)
        _, channels, latent_h, latent_w = z.shape
        patch, ref_patch = Ideogram46LatentCreator.PATCH, Ideogram46ReferenceImages.REF_PATCH
        # Normalize per (2x2 patch slot, channel), the layout the latent statistics are stored in.
        shift, scale = Ideogram4LatentCreator.get_latent_norm()
        shift = shift.reshape(patch, patch, channels).transpose(2, 0, 1)
        scale = scale.reshape(patch, patch, channels).transpose(2, 0, 1)
        reps = (1, latent_h // patch, latent_w // patch)
        z = (z - mx.tile(shift, reps)[None]) / mx.tile(scale, reps)[None]
        grid_h, grid_w = latent_h // ref_patch, latent_w // ref_patch
        z = z.reshape(1, channels, grid_h, ref_patch, grid_w, ref_patch).transpose(0, 2, 4, 3, 5, 1)
        return z.reshape(grid_h * grid_w, channels * ref_patch * ref_patch), grid_h, grid_w

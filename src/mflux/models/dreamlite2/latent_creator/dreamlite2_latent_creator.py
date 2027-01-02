import math
from typing import Sequence

import mlx.core as mx
import numpy as np
from PIL import Image

from mflux.models.dreamlite2.model.dreamlite2_vae.vae import DreamLite2TAEF2

VAE_SCALE_FACTOR = 8
TOKEN_DOWNSAMPLE_FACTOR = VAE_SCALE_FACTOR * 4

DEFAULT_IMAGE_BUCKETS: tuple[tuple[int, int], ...] = (
    (1024, 1024),
    (928, 1088),
    (832, 1184),
    (768, 1280),
    (704, 1408),
    (640, 1536),
    (608, 1696),
    (544, 1824),
    (512, 2048),
    (1088, 928),
    (1184, 832),
    (1280, 768),
    (1408, 704),
    (1536, 640),
    (1696, 608),
    (1824, 544),
    (2048, 512),
)


class DreamLite2LatentCreator:
    CHANNELS = 32
    VAE_SCALE_FACTOR = VAE_SCALE_FACTOR
    SIZE_MULTIPLE = TOKEN_DOWNSAMPLE_FACTOR

    @staticmethod
    def create_noise(seed: int, height: int, width: int) -> mx.array:
        shape = (1, DreamLite2LatentCreator.CHANNELS, height // VAE_SCALE_FACTOR, width // VAE_SCALE_FACTOR)
        return mx.random.normal(shape=shape, key=mx.random.key(seed), dtype=mx.float32)

    @staticmethod
    def check_size(height: int, width: int) -> None:
        if height <= 0 or width <= 0:
            raise ValueError(f"width and height must be positive, got {width}x{height}")
        if height % TOKEN_DOWNSAMPLE_FACTOR or width % TOKEN_DOWNSAMPLE_FACTOR:
            raise ValueError(f"width and height must be multiples of {TOKEN_DOWNSAMPLE_FACTOR}, got {width}x{height}")

    @staticmethod
    def nearest_bucket(image_size: tuple[int, int], buckets: Sequence[tuple[int, int]]) -> tuple[int, int]:
        width, height = image_size
        image_log_ratio = math.log(width / height)
        return min(buckets, key=lambda bucket: abs(math.log(bucket[1] / bucket[0]) - image_log_ratio))

    @staticmethod
    def select_image_buckets(
        task: str,
        reference_sizes: Sequence[tuple[int, int]],
        *,
        height: int | None = None,
        width: int | None = None,
    ) -> tuple[tuple[int, int], tuple[tuple[int, int], ...]]:
        task_norm = task.strip().lower()
        if (height is None) != (width is None):
            raise ValueError("height and width must be provided together")
        if height is not None and width is not None:
            target = (int(height), int(width))
            if target[0] <= 0 or target[1] <= 0:
                raise ValueError("height and width must be positive")
            if task_norm != "t2i":
                target = DreamLite2LatentCreator.nearest_bucket((target[1], target[0]), DEFAULT_IMAGE_BUCKETS)
        elif task_norm == "t2i":
            target = DEFAULT_IMAGE_BUCKETS[0]
        else:
            target = DreamLite2LatentCreator.nearest_bucket(reference_sizes[0], DEFAULT_IMAGE_BUCKETS)

        if target[0] % TOKEN_DOWNSAMPLE_FACTOR or target[1] % TOKEN_DOWNSAMPLE_FACTOR:
            raise ValueError(f"Target bucket {target} must be divisible by {TOKEN_DOWNSAMPLE_FACTOR}")
        target_tokens = (target[0] // TOKEN_DOWNSAMPLE_FACTOR) * (target[1] // TOKEN_DOWNSAMPLE_FACTOR)
        if not reference_sizes:
            return target, ()
        compatible = tuple(
            bucket
            for bucket in DEFAULT_IMAGE_BUCKETS
            if bucket[0] % TOKEN_DOWNSAMPLE_FACTOR == 0
            and bucket[1] % TOKEN_DOWNSAMPLE_FACTOR == 0
            and (bucket[0] // TOKEN_DOWNSAMPLE_FACTOR) * (bucket[1] // TOKEN_DOWNSAMPLE_FACTOR) == target_tokens
        )
        return target, (
            target,
            *(DreamLite2LatentCreator.nearest_bucket(size, compatible) for size in reference_sizes[1:]),
        )

    @staticmethod
    def encode_reference_images(
        vae: DreamLite2TAEF2,
        images: list[Image.Image],
        buckets: Sequence[tuple[int, int]],
        dtype: mx.Dtype = mx.bfloat16,
    ) -> list[mx.array]:
        references: list[mx.array] = []
        shift = vae.shift_factor
        scale = vae.scaling_factor
        for image, (ref_h, ref_w) in zip(images, buckets):
            resized = image.convert("RGB").resize((ref_w, ref_h), Image.Resampling.LANCZOS)
            arr = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
            pixels = mx.array(np.transpose(arr, (2, 0, 1))[None, ...], dtype=mx.float32)
            latent = vae.encode(pixels)
            scaled = ((latent - shift) * scale)[0].astype(dtype)
            mx.eval(scaled)
            references.append(scaled)
        return references

    @staticmethod
    def build_reference_pack(references: list[mx.array], branches: int) -> dict:
        num_ref = len(references)
        flat_latents = list(references) * branches
        if branches > 1:
            flat_latents[:num_ref] = [mx.zeros_like(ref) for ref in references]
        batch_idx = [b for b in range(branches) for _ in range(num_ref)]
        slot_idx = [s for _ in range(branches) for s in range(num_ref)]
        return {
            "latents": flat_latents,
            "batch_idx": batch_idx,
            "slot_idx": slot_idx,
            "batch_size": branches,
            "num_ref": num_ref,
        }

    @staticmethod
    def unpack_latents(latents: mx.array, height: int, width: int) -> mx.array:  # noqa: ARG004
        return latents / DreamLite2TAEF2.scaling_factor + DreamLite2TAEF2.shift_factor

    @staticmethod
    def decode_latents(vae: DreamLite2TAEF2, latents: mx.array) -> mx.array:
        decoded = vae.decode(latents / vae.scaling_factor + vae.shift_factor)
        mx.eval(decoded)
        return decoded

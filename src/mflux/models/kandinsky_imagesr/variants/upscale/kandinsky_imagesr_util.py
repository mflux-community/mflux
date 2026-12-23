import io
import math
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, ImageCms, ImageOps

UPSCALE_FACTORS: tuple[int, ...] = (1, 2, 4)
CREATIVITY_TIMESTEPS: dict[int, tuple[float, ...]] = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
# Below 0.05 the 16px tile alignment can leave a zero-weight seam; above 0.75 the tile count explodes.
MIN_OVERLAP = 0.05
MAX_OVERLAP = 0.75
DEFAULT_TIMESTEPS: dict[int, float] = {factor: values[4] for factor, values in CREATIVITY_TIMESTEPS.items()}


class KandinskyImageSRUtil:
    _ICC_RENDERING_INTENT = ImageCms.Intent.RELATIVE_COLORIMETRIC
    _ICC_GRAY_MODES = ("L", "LA")
    _BICUBIC_A = -0.75

    @staticmethod
    def resolve_timestep(
        upscale_factor: int,
        one_step_t: float | None,
        creativity: int | None,
        baked_timesteps: tuple[float, ...],
    ) -> float:
        if upscale_factor not in UPSCALE_FACTORS:
            raise ValueError(f"upscale_factor must be one of {UPSCALE_FACTORS}, got {upscale_factor}")
        if one_step_t is not None and creativity is not None:
            raise ValueError("one_step_t and creativity are mutually exclusive")
        if creativity is not None:
            if type(creativity) is not int or not 0 <= creativity <= 8:
                raise ValueError(f"creativity must be an integer from 0 to 8, got {creativity!r}")
            timestep = CREATIVITY_TIMESTEPS[upscale_factor][creativity]
        else:
            timestep = DEFAULT_TIMESTEPS[upscale_factor] if one_step_t is None else float(one_step_t)

        if not 0.0 < timestep < 1.0:
            raise ValueError(f"one_step_t must lie in (0, 1), got {timestep}")
        if not any(abs(timestep - candidate) <= 1e-6 for candidate in baked_timesteps):
            raise ValueError(
                f"one_step_t={timestep} is not present in this baked model; available values: {list(baked_timesteps)}"
            )
        return timestep

    @staticmethod
    def validate_overlap(overlap: float) -> None:
        if not MIN_OVERLAP <= overlap <= MAX_OVERLAP:
            raise ValueError(f"overlap must lie in [{MIN_OVERLAP}, {MAX_OVERLAP}], got {overlap}")

    @staticmethod
    def to_srgb(image: Image.Image) -> Image.Image:
        image = ImageOps.exif_transpose(image)
        profile_bytes = image.info.get("icc_profile")
        if not profile_bytes:
            return image.convert("RGB")
        image.load()
        try:
            rgb = KandinskyImageSRUtil._apply_icc(image, profile_bytes)
        except ImageCms.PyCMSError:
            rgb = image.convert("RGB")
        rgb.info.pop("icc_profile", None)
        return rgb

    @staticmethod
    def load_image_tensor(image: str | Path | Image.Image) -> mx.array:
        if isinstance(image, (str, Path)):
            with Image.open(image) as opened:
                rgb = KandinskyImageSRUtil.to_srgb(opened)
        elif isinstance(image, Image.Image):
            rgb = KandinskyImageSRUtil.to_srgb(image)
        else:
            raise TypeError(f"unsupported image type: {type(image).__name__}")

        array = np.asarray(rgb, dtype=np.float32) / 255.0
        tensor = np.transpose(array, (2, 0, 1))[None, ...]
        return mx.array(np.ascontiguousarray(tensor), dtype=mx.float32)

    @staticmethod
    def pad_to_min_tile(image: mx.array, tile: int) -> tuple[mx.array, int, int]:
        _, _, height, width = image.shape
        pad_h = max(0, tile - height)
        pad_w = max(0, tile - width)
        if pad_h == 0 and pad_w == 0:
            return image, height, width
        padded = mx.pad(image, [(0, 0), (0, 0), (0, pad_h), (0, pad_w)], mode="edge")
        return padded, height, width

    @staticmethod
    def tile_positions(length: int, tile: int, stride: int) -> list[int]:
        if length <= tile:
            return [0]
        positions = list(range(0, length - tile, stride))
        if positions[-1] + tile < length:
            positions.append(length - tile)
        return positions

    @staticmethod
    def boundary_aware_window(
        height: int,
        width: int,
        *,
        top: bool,
        bottom: bool,
        left: bool,
        right: bool,
    ) -> mx.array:
        wy = 0.5 - 0.5 * mx.cos(2.0 * math.pi * mx.arange(height, dtype=mx.float32) / height)
        wx = 0.5 - 0.5 * mx.cos(2.0 * math.pi * mx.arange(width, dtype=mx.float32) / width)
        if top:
            wy = mx.concatenate([mx.ones((height // 2,), dtype=mx.float32), wy[height // 2 :]])
        if bottom:
            wy = mx.concatenate([wy[: height // 2], mx.ones((height - height // 2,), dtype=mx.float32)])
        if left:
            wx = mx.concatenate([mx.ones((width // 2,), dtype=mx.float32), wx[width // 2 :]])
        if right:
            wx = mx.concatenate([wx[: width // 2], mx.ones((width - width // 2,), dtype=mx.float32)])
        return wy[:, None] * wx[None, :]

    @staticmethod
    def bicubic_resize(image: mx.array, out_h: int, out_w: int) -> mx.array:
        # Matches torch.nn.functional.interpolate(..., mode="bicubic", align_corners=False).
        _, _, in_h, in_w = image.shape
        x = image.astype(mx.float32)
        if in_h != out_h:
            x = KandinskyImageSRUtil._bicubic_1d(x, out_h, axis=2)
        if in_w != out_w:
            x = KandinskyImageSRUtil._bicubic_1d(x, out_w, axis=3)
        return x

    @staticmethod
    def vae_grid(length: int, side: int, overlap: float) -> tuple[list[int], int]:
        if length <= side:
            return [0], length
        count = 1 + math.ceil((length - side) / (side * (1.0 - overlap)))
        tile_len = min(side, math.ceil((length + (count - 1) * side * overlap) / count / 16) * 16)
        positions = [round(i * (length - tile_len) / (count - 1) / 16) * 16 for i in range(count)]
        return positions, tile_len

    @staticmethod
    def vae_pass(
        fn: Callable[[mx.array], mx.array],
        tensor: mx.array,
        side: int,
        overlap: float,
        encode: bool,
    ) -> mx.array:
        src, dst = (1, 8) if encode else (8, 1)
        h = tensor.shape[-2] * src
        w = tensor.shape[-1] * src
        ys, th = KandinskyImageSRUtil.vae_grid(h, side, overlap)
        xs, tw = KandinskyImageSRUtil.vae_grid(w, side, overlap)
        if len(ys) == 1 and len(xs) == 1:
            return fn(tensor)

        out_channels = 16 if encode else 3
        acc = np.zeros((1, out_channels, h // dst, w // dst), dtype=np.float32)
        weights = np.zeros((1, 1, h // dst, w // dst), dtype=np.float32)
        for y in ys:
            for x in xs:
                tile_in = tensor[:, :, y // src : (y + th) // src, x // src : (x + tw) // src]
                tile_out = fn(tile_in).astype(mx.float32)
                win = KandinskyImageSRUtil.boundary_aware_window(
                    th // dst,
                    tw // dst,
                    top=y == 0,
                    bottom=y + th == h,
                    left=x == 0,
                    right=x + tw == w,
                )[None, None]
                mx.eval(tile_out, win)
                rows = slice(y // dst, (y + th) // dst)
                cols = slice(x // dst, (x + tw) // dst)
                win_np = np.asarray(win)
                acc[:, :, rows, cols] += np.asarray(tile_out) * win_np
                weights[:, :, rows, cols] += win_np
        return mx.array(acc / np.maximum(weights, 1e-8), dtype=mx.float32)

    @staticmethod
    def wavelet(sr: mx.array, ref: mx.array) -> mx.array:
        # Five levels of the undecimated binomial filter telescope to a low-pass difference.
        k1d = mx.array([0.25, 0.5, 0.25], dtype=mx.float32)
        k2d = k1d[:, None] * k1d[None, :]
        kernel = mx.broadcast_to(k2d[None, :, :, None], (3, 3, 3, 1))
        delta = (ref - sr).astype(mx.float32).transpose(0, 2, 3, 1)
        for dilation in (1, 2, 4, 8, 16):
            padded = mx.pad(delta, [(0, 0), (dilation, dilation), (dilation, dilation), (0, 0)], mode="edge")
            delta = mx.conv2d(padded, kernel, dilation=dilation, groups=3)
        return mx.clip(sr.astype(mx.float32) + delta.transpose(0, 3, 1, 2), 0.0, 1.0)

    @staticmethod
    def _bicubic_1d(x: mx.array, out_size: int, axis: int) -> mx.array:
        in_size = x.shape[axis]
        scale = in_size / out_size
        real_x = (mx.arange(out_size, dtype=mx.float32) + 0.5) * scale - 0.5
        base = mx.floor(real_x).astype(mx.int32)
        t = real_x - base.astype(mx.float32)

        a = KandinskyImageSRUtil._BICUBIC_A
        t_inv = 1.0 - t
        w0 = a * (t_inv * t_inv) * t
        w1 = ((a + 2.0) * t - (a + 3.0)) * (t * t) + 1.0
        w2 = ((a + 2.0) * t_inv - (a + 3.0)) * (t_inv * t_inv) + 1.0
        w3 = a * (t * t) * t_inv

        i0 = mx.clip(base - 1, 0, in_size - 1)
        i1 = mx.clip(base, 0, in_size - 1)
        i2 = mx.clip(base + 1, 0, in_size - 1)
        i3 = mx.clip(base + 2, 0, in_size - 1)

        if axis == 2:
            shape = (1, 1, out_size, 1)
            return (
                x[:, :, i0, :] * w0.reshape(shape)
                + x[:, :, i1, :] * w1.reshape(shape)
                + x[:, :, i2, :] * w2.reshape(shape)
                + x[:, :, i3, :] * w3.reshape(shape)
            )
        shape = (1, 1, 1, out_size)
        return (
            x[:, :, :, i0] * w0.reshape(shape)
            + x[:, :, :, i1] * w1.reshape(shape)
            + x[:, :, :, i2] * w2.reshape(shape)
            + x[:, :, :, i3] * w3.reshape(shape)
        )

    @staticmethod
    def _apply_icc(image: Image.Image, profile_bytes: bytes) -> Image.Image:
        source = ImageCms.getOpenProfile(io.BytesIO(profile_bytes))
        if image.mode in KandinskyImageSRUtil._ICC_GRAY_MODES:
            image = image.convert("L")
        elif image.mode not in ("RGB", "CMYK"):
            image = image.convert("RGB")
        return ImageCms.profileToProfile(
            image,
            source,
            ImageCms.createProfile("sRGB"),
            renderingIntent=KandinskyImageSRUtil._ICC_RENDERING_INTENT,
            outputMode="RGB",
        )

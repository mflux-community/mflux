import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from PIL import Image

from mflux.callbacks.shutdown_state import ShutdownState
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.flux.model.flux_vae.vae import VAE
from mflux.models.kandinsky_imagesr.kandinsky_imagesr_initializer import KandinskyImageSRInitializer
from mflux.models.kandinsky_imagesr.model.kandinsky_imagesr_transformer.transformer import (
    KandinskyImageSRTransformer,
)
from mflux.models.kandinsky_imagesr.variants.upscale.kandinsky_imagesr_util import KandinskyImageSRUtil
from mflux.models.kandinsky_imagesr.weights.kandinsky_imagesr_weight_definition import (
    KandinskyImageSRWeightDefinition,
)
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.image_util import ImageUtil
from mflux.utils.metadata_reader import MetadataReader


class KandinskyImageSR(nn.Module):
    vae: VAE
    transformer: KandinskyImageSRTransformer

    DEFAULT_TILE_SIZE = 1024
    DEFAULT_OVERLAP = 0.25

    def __init__(
        self,
        quantize: int | None = None,
        model_path: str | None = None,
        model_config: ModelConfig = ModelConfig.kandinsky_imagesr_2_0(),
    ):
        super().__init__()
        KandinskyImageSRInitializer.init(
            model=self,
            quantize=quantize,
            model_path=model_path,
            model_config=model_config,
        )

    def generate_image(
        self,
        image_path: str | Path | Image.Image,
        upscale_factor: int = 4,
        creativity: int | None = None,
        one_step_t: float | None = None,
        overlap: float = DEFAULT_OVERLAP,
        seed: int = 0,
    ) -> GeneratedImage:
        start_time = time.perf_counter()
        upscale_factor = int(upscale_factor)
        KandinskyImageSRUtil.validate_overlap(overlap)

        tile_size = self.transformer.baked_latent_size * 8
        timestep = KandinskyImageSRUtil.resolve_timestep(
            upscale_factor=upscale_factor,
            one_step_t=one_step_t,
            creativity=creativity,
            baked_timesteps=self.transformer.baked_timesteps,
        )

        input_tensor = KandinskyImageSRUtil.load_image_tensor(image_path)
        _, _, original_h, original_w = input_tensor.shape
        out_h = original_h * upscale_factor
        out_w = original_w * upscale_factor

        # Config only accepts multiples of 16 (it warns and rounds); the true output size is set on the result below.
        config = Config(
            width=out_w // 16 * 16,
            height=out_h // 16 * 16,
            guidance=1.0,
            num_inference_steps=1,
            image_path=image_path if isinstance(image_path, (str, Path)) else None,
            model_config=self.model_config,
        )

        if self.transformer.is_flash:
            output_01 = self._run_flash(
                input_tensor=input_tensor,
                upscale_factor=upscale_factor,
                timestep=timestep,
                tile_size=tile_size,
                overlap=overlap,
                config=config,
                seed=seed,
            )
        else:
            output_01 = self._run_tiled(
                input_tensor=input_tensor,
                upscale_factor=upscale_factor,
                timestep=timestep,
                tile_size=tile_size,
                overlap=overlap,
                config=config,
                seed=seed,
            )

        elapsed = time.perf_counter() - start_time
        init_metadata = MetadataReader.read_all_metadata(image_path) if isinstance(image_path, (str, Path)) else None
        generation_parameters: dict[str, int | float] = {
            "upscale_factor": upscale_factor,
            "one_step_t": timestep,
            "overlap": overlap,
        }
        if creativity is not None:
            generation_parameters["creativity"] = creativity

        result = ImageUtil.to_image(
            seed=seed,
            prompt="",
            config=config,
            quantization=self.bits,
            decoded_latents=output_01 * 2.0 - 1.0,
            generation_time=elapsed,
            image_path=image_path if isinstance(image_path, (str, Path)) else None,
            init_metadata=init_metadata,
            generation_parameters=generation_parameters,
        )
        result.width, result.height = out_w, out_h
        return result

    def save_model(self, base_path: str) -> None:
        from mflux.models.common.weights.saving.model_saver import ModelSaver

        ModelSaver.save_model(
            model=self,
            bits=self.bits,
            base_path=base_path,
            weight_definition=KandinskyImageSRWeightDefinition.resolve(self.model_config),
        )

    def _encode(self, pixels: mx.array) -> mx.array:
        vae_input = (pixels * 2.0 - 1.0).astype(ModelConfig.precision)
        encoded = self.vae.encode(vae_input)
        if encoded.ndim == 5 and encoded.shape[2] == 1:
            encoded = encoded[:, :, 0, :, :]
        return encoded.astype(mx.float32)

    def _decode(self, latents: mx.array) -> mx.array:
        decoded = self.vae.decode(latents.astype(ModelConfig.precision))
        if decoded.ndim == 5 and decoded.shape[2] == 1:
            decoded = decoded[:, :, 0, :, :]
        return (mx.clip(decoded.astype(mx.float32), -1.0, 1.0) + 1.0) * 0.5

    def _predict_latents(self, lq: mx.array, timestep: float) -> mx.array:
        hidden_states = lq.transpose(0, 2, 3, 1)[:, None, :, :, :]
        prediction = self.transformer(hidden_states=hidden_states, timestep=timestep)
        prediction = prediction[:, 0, :, :, :].transpose(0, 3, 1, 2).astype(mx.float32)
        return lq - timestep * prediction

    def _run_tiled(
        self,
        input_tensor: mx.array,
        upscale_factor: int,
        timestep: float,
        tile_size: int,
        overlap: float,
        config: Config,
        seed: int,
    ) -> mx.array:
        lq_tile = tile_size // upscale_factor
        stride = max(1, int(lq_tile * (1.0 - overlap)))
        padded, original_h, original_w = KandinskyImageSRUtil.pad_to_min_tile(input_tensor, lq_tile)
        tops = KandinskyImageSRUtil.tile_positions(padded.shape[-2], lq_tile, stride)
        lefts = KandinskyImageSRUtil.tile_positions(padded.shape[-1], lq_tile, stride)

        output_h = padded.shape[-2] * upscale_factor
        output_w = padded.shape[-1] * upscale_factor
        accumulator = np.zeros((1, 3, output_h, output_w), dtype=np.float32)
        weights = np.zeros((1, 1, output_h, output_w), dtype=np.float32)

        ctx = self.callbacks.start(seed=seed, prompt="", config=config)
        started = False
        last_latent: mx.array | None = None

        for row, top in enumerate(tops):
            for col, left in enumerate(lefts):
                ShutdownState.raise_if_requested()
                tile = padded[:, :, top : top + lq_tile, left : left + lq_tile]
                if upscale_factor != 1:
                    tile = KandinskyImageSRUtil.bicubic_resize(tile, tile_size, tile_size)
                tile = mx.clip(tile, 0.0, 1.0)

                lq = self._encode(tile)
                if not started:
                    ctx.before_loop(lq)
                    started = True

                corrected = self._predict_latents(lq, timestep)
                last_latent = corrected
                decoded = self._decode(corrected)
                window = KandinskyImageSRUtil.boundary_aware_window(
                    tile_size,
                    tile_size,
                    top=row == 0,
                    bottom=row == len(tops) - 1,
                    left=col == 0,
                    right=col == len(lefts) - 1,
                )[None, None]
                mx.eval(decoded, window)

                top_hr = top * upscale_factor
                left_hr = left * upscale_factor
                window_np = np.asarray(window)
                accumulator[:, :, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size] += (
                    np.asarray(decoded) * window_np
                )
                weights[:, :, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size] += window_np

        if last_latent is not None:
            ctx.in_loop(0, last_latent)
            ctx.after_loop(last_latent)

        blended = accumulator / np.maximum(weights, 1e-6)
        cropped = blended[:, :, : original_h * upscale_factor, : original_w * upscale_factor]
        return mx.array(np.ascontiguousarray(cropped), dtype=mx.float32)

    def _run_flash(
        self,
        input_tensor: mx.array,
        upscale_factor: int,
        timestep: float,
        tile_size: int,
        overlap: float,
        config: Config,
        seed: int,
    ) -> mx.array:
        _, _, original_h, original_w = input_tensor.shape
        out_h = original_h * upscale_factor
        out_w = original_w * upscale_factor
        if upscale_factor != 1:
            ref = mx.clip(KandinskyImageSRUtil.bicubic_resize(input_tensor, out_h, out_w), 0.0, 1.0)
        else:
            ref = input_tensor

        pad_h = max(496 - out_h, (-out_h) % 16)
        pad_w = max(496 - out_w, (-out_w) % 16)
        padded = mx.pad(ref, [(0, 0), (0, 0), (0, pad_h), (0, pad_w)], mode="edge") if (pad_h or pad_w) else ref

        latent = KandinskyImageSRUtil.vae_pass(self._encode, padded, tile_size, overlap, encode=True)
        ctx = self.callbacks.start(seed=seed, prompt="", config=config)
        ctx.before_loop(latent)

        corrected = self._predict_latents(latent, timestep)
        mx.eval(corrected)
        ctx.in_loop(0, corrected)
        ctx.after_loop(corrected)

        decoded = KandinskyImageSRUtil.vae_pass(self._decode, corrected, tile_size, overlap, encode=False)
        decoded = decoded[:, :, :out_h, :out_w]
        return KandinskyImageSRUtil.wavelet(decoded, ref)

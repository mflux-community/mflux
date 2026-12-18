from pathlib import Path
from typing import Any

import mlx.core as mx
import PIL.Image
from mlx import nn

from mflux.models.common.config import Config, ModelConfig
from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
from mflux.models.common.lora.layer.linear_lokr_layer import LoKrLinear
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.vae.vae_decode_options import VAEDecodeOptions
from mflux.models.common.vae.vae_util import VAEUtil
from mflux.models.common.weights.saving.model_saver import ModelSaver
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.models.ideogram4_6.ideogram4_6_initializer import Ideogram46Initializer
from mflux.models.ideogram4_6.latent_creator import Ideogram46LatentCreator, Ideogram46ReferenceImages
from mflux.models.ideogram4_6.model.ideogram4_6_scheduler import Ideogram46Scheduler
from mflux.models.ideogram4_6.model.ideogram4_6_text_encoder import Ideogram46PromptEncoder, Ideogram46TextEncoder
from mflux.models.ideogram4_6.model.ideogram4_6_transformer import Ideogram46Transformer
from mflux.models.ideogram4_6.weights import Ideogram46WeightDefinition
from mflux.utils.apple_silicon import AppleSiliconUtil
from mflux.utils.exceptions import StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.image_util import ImageUtil


class _Ideogram46Core(nn.Module):
    vae: Flux2VAE
    transformer: Ideogram46Transformer
    text_encoder: Ideogram46TextEncoder | None

    def __init__(
        self,
        quantize: int | None = None,
        model_path: str | None = None,
        model_config: ModelConfig | None = None,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
        bake_lora: bool = True,
    ):
        super().__init__()
        self.bake_lora = bake_lora
        Ideogram46Initializer.init(
            model=self,
            quantize=quantize,
            model_path=model_path,
            model_config=model_config or ModelConfig.ideogram4_6_dev(),
            lora_paths=lora_paths,
            lora_scales=lora_scales,
            bake_lora=bake_lora,
        )

    def save_model(self, base_path: str) -> None:
        try:
            ModelSaver.save_model(
                model=self,
                bits=self.bits,
                base_path=base_path,
                weight_definition=Ideogram46WeightDefinition,
            )
        finally:
            # The save bakes the adapters into this model too, and they stay baked when writing the files fails.
            adapters = (LoRALinear, LoKrLinear, FusedLoRALinear)
            if not any(isinstance(module, adapters) for _, module in self.named_modules()):
                self.bake_lora = True

    def _generate(
        self,
        seed: int,
        prompt: str,
        num_inference_steps: int | None,
        height: int,
        width: int,
        references: list[PIL.Image.Image] | None = None,
        image_paths: list[Path | str] | None = None,
        original_prompt: str | None = None,
    ) -> GeneratedImage:
        # Shared by the txt2img and edit variants: references are the prepared reference images (None for txt2img).
        # original_prompt is what the user wrote when prompt is its magic prompt rewrite; it is only recorded.
        Ideogram46LatentCreator.validate_dimensions(width=width, height=height)
        num_steps = Ideogram46Scheduler.NUM_STEPS if num_inference_steps is None else num_inference_steps
        config = Config(
            model_config=self.model_config,
            num_inference_steps=num_steps,
            height=height,
            width=width,
            guidance=None,
        )

        # 1. Encode the prompt and the reference images. An edit prompt has no assistant turn.
        tokens = Ideogram46PromptEncoder.tokenize(
            self.tokenizers["ideogram4_6"], prompt, add_generation_prompt=not references
        )
        ref_latents, ref_positions = None, None
        if references:
            ref_latents, ref_positions = Ideogram46ReferenceImages.encode(
                self.vae, references, start_position=len(tokens), tiling_config=self.tiling_config
            )
        inputs = Ideogram46PromptEncoder.build_inputs(
            tokens,
            height=config.height,
            width=config.width,
            ref_in_channels=self.transformer.config.ref_in_channels,
            ref_latents=ref_latents,
            ref_positions=ref_positions,
        )
        llm_embedding = self._embed_prompt(prompt, inputs)

        # 2. Prepare latents
        z = Ideogram46LatentCreator.create_noise(
            seed=seed,
            height=config.height,
            width=config.width,
            latent_dim=self.transformer.config.in_channels,
        )
        t_values, s_values = Ideogram46Scheduler.make_timesteps(num_steps, config.height, config.width)

        # 3. Denoising loop: one transformer pass per step, no guidance.
        ctx = self.callbacks.start(seed=seed, prompt=prompt, config=config)
        ctx.before_loop(z)
        predict = self._predict(self.transformer)
        time_steps = config.time_steps
        for step_index in time_steps:
            try:
                schedule_index = num_steps - 1 - step_index
                t_value, s_value = float(t_values[schedule_index]), float(s_values[schedule_index])
                velocity = predict(
                    z=z,
                    t=mx.full((1,), t_value, dtype=mx.float32),
                    llm_embedding=llm_embedding,
                    inputs=inputs,
                )
                z = z + velocity * (s_value - t_value)
                ctx.in_loop(step_index, z, time_steps=time_steps)
                mx.eval(z)
            except KeyboardInterrupt:  # noqa: PERF203
                ctx.interruption(step_index, z, time_steps=time_steps)
                raise StopImageGenerationException(
                    f"Stopping image generation at step {step_index + 1}/{config.num_inference_steps}"
                )
        # The predict closure holds the transformer. Delete it so that --low-ram can free the transformer before decode.
        del predict
        ctx.after_loop(z)

        # 4. Decode latents
        latents = Ideogram46LatentCreator.unpack_latents(z, config.height, config.width)
        decoded = VAEUtil.decode(vae=self.vae, latent=latents, tiling_config=self.tiling_config)
        return ImageUtil.to_image(
            decoded_latents=decoded,
            config=config,
            seed=seed,
            prompt=prompt,
            quantization=self.bits,
            image_paths=image_paths,
            lora_paths=self.lora_paths,
            lora_scales=self.lora_scales,
            generation_time=time_steps.format_dict["elapsed"],
            generation_parameters={
                **VAEDecodeOptions.generation_parameters(self),
                # Merged and runtime LoRAs give different images, so a LoRA run records which one it used.
                **({"bake_lora": self.bake_lora} if self.lora_paths else {}),
                **({} if original_prompt is None else {"original_prompt": original_prompt}),
            },
        )

    def _embed_prompt(self, prompt: str, inputs: dict[str, Any]) -> mx.array:
        # The projected text features, padded with zero rows for the reference and image tokens. The projection
        # does not depend on the timestep, so it runs once per image.
        if prompt not in self.prompt_cache:
            if self.text_encoder is None:
                raise ValueError("The text encoder was released (--low-ram); only the cached prompt can be reused.")
            self.prompt_cache[prompt] = Ideogram46PromptEncoder.encode_prompt(self.text_encoder, inputs)
        text = self.prompt_cache[prompt]
        num_text = inputs["num_text_tokens"]
        embedded = self.transformer.embed_llm(text, inputs["indicator"][:, :num_text])
        rest = inputs["indicator"].shape[1] - num_text
        padding = mx.zeros((1, rest, embedded.shape[-1]), dtype=embedded.dtype)
        llm_embedding = mx.concatenate([embedded, padding], axis=1)
        mx.eval(llm_embedding)
        return llm_embedding

    @staticmethod
    def _predict(transformer: Ideogram46Transformer):
        def predict(*, z: mx.array, t: mx.array, llm_embedding: mx.array, inputs: dict[str, Any]) -> mx.array:
            cond_len = int(inputs["cond_len"])
            padding = mx.zeros((1, cond_len, z.shape[-1]), dtype=mx.float32)
            out = transformer(
                llm_embedding=llm_embedding,
                x=mx.concatenate([padding, z], axis=1),
                ref_latents=inputs["ref_latents"],
                t=t,
                position_ids=inputs["position_ids"],
                indicator=inputs["indicator"],
            )
            return out[:, cond_len:]

        if AppleSiliconUtil.is_m1_or_m2():
            return predict
        return mx.compile(predict)

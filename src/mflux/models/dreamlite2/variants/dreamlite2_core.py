import time
from copy import copy
from pathlib import Path

import mlx.core as mx
from mlx import nn
from PIL import Image

from mflux.cli.defaults.defaults import model_inference_steps
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.schedulers.flow_match_euler_discrete_scheduler import FlowMatchEulerDiscreteScheduler
from mflux.models.common.weights.saving.model_saver import ModelSaver
from mflux.models.common_models.qwen3_5 import Qwen35TextModel
from mflux.models.dreamlite2.dreamlite2_initializer import DreamLite2Initializer
from mflux.models.dreamlite2.latent_creator.dreamlite2_latent_creator import DreamLite2LatentCreator
from mflux.models.dreamlite2.model.dreamlite2_text_encoder.prompt_encoder import DreamLite2PromptEncoder
from mflux.models.dreamlite2.model.dreamlite2_transformer.transformer import DreamLite2Transformer2DModel
from mflux.models.dreamlite2.model.dreamlite2_vae.vae import DreamLite2TAEF2
from mflux.models.dreamlite2.weights.dreamlite2_weight_definition import DreamLite2WeightDefinition
from mflux.utils.apple_silicon import AppleSiliconUtil
from mflux.utils.exceptions import StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.image_util import ImageUtil


class _DreamLite2Core(nn.Module):
    DEFAULT_GUIDANCE = 7.5
    DEFAULT_TEXT_GUIDANCE = 4.0
    DEFAULT_IMAGE_GUIDANCE = 1.5

    vae: DreamLite2TAEF2
    transformer: DreamLite2Transformer2DModel
    text_encoder: Qwen35TextModel

    def __init__(
        self,
        quantize: int | None = None,
        model_path: str | None = None,
        model_config: ModelConfig | None = None,
        compute_precision: mx.Dtype | None = None,
    ):
        super().__init__()
        DreamLite2Initializer.init(
            model=self,
            quantize=quantize,
            model_path=model_path,
            model_config=model_config or ModelConfig.dreamlite2(),
            compute_precision=compute_precision,
        )
        self.last_timings: dict[str, float] = {}

    def save_model(self, base_path: str) -> None:
        ModelSaver.save_model(
            model=self,
            bits=self.bits,
            base_path=base_path,
            weight_definition=DreamLite2WeightDefinition,
        )

    def _resolve_sampling(
        self,
        num_inference_steps: int | None,
        guidance: float | None,
        text_guidance: float | None,
        image_guidance: float | None,
        is_edit: bool,
    ) -> tuple[int, float, float, float]:
        if num_inference_steps is None:
            lookup_name = self.model_config.aliases[0] if self.model_config.aliases else self.model_config.model_name
            num_inference_steps = model_inference_steps(lookup_name, self.model_config.base_model)
        if not self.model_config.supports_guidance:
            return num_inference_steps, 1.0, 1.0, 1.0
        g = _DreamLite2Core.DEFAULT_GUIDANCE if guidance is None else float(guidance)
        tg = _DreamLite2Core.DEFAULT_TEXT_GUIDANCE if text_guidance is None else float(text_guidance)
        ig = _DreamLite2Core.DEFAULT_IMAGE_GUIDANCE if image_guidance is None else float(image_guidance)
        if is_edit and (tg < 0 or ig < 0):
            raise ValueError("Edit guidance scales must be non-negative")
        return num_inference_steps, g, tg, ig

    def _generate(
        self,
        seed: int,
        prompt: str,
        num_inference_steps: int | None = None,
        height: int | None = None,
        width: int | None = None,
        guidance: float | None = None,
        text_guidance: float | None = None,
        image_guidance: float | None = None,
        negative_prompt: str | None = None,
        images: list[Image.Image] | None = None,
        image_paths: list[Path | str] | None = None,
        initial_latents: mx.array | None = None,
        use_compile: bool = False,
    ) -> GeneratedImage:
        t_wall_start = time.perf_counter()
        prompt_clean = prompt.strip()
        if not prompt_clean:
            raise ValueError("prompt must not be empty")

        is_edit = bool(images)
        cfg_free = not self.model_config.supports_guidance
        num_inference_steps, g_scale, tg_scale, ig_scale = self._resolve_sampling(
            num_inference_steps, guidance, text_guidance, image_guidance, is_edit=is_edit
        )
        if is_edit:
            task = "edit" if len(images) == 1 else "compose"  # type: ignore[arg-type]
            target_bucket, ref_buckets = DreamLite2LatentCreator.select_image_buckets(
                task,
                [img.size for img in images],
                height=height,
                width=width,  # type: ignore[arg-type]
            )
            run_height, run_width = target_bucket
        else:
            run_height = 1024 if height is None else height
            run_width = 1024 if width is None else width
            ref_buckets = ()
            DreamLite2LatentCreator.check_size(run_height, run_width)

        effective_guidance = 1.0 if cfg_free else (tg_scale if is_edit else g_scale)
        metadata_model_config = self.model_config
        if cfg_free and self.model_config.base_model is None and self.model_config.aliases:
            metadata_model_config = copy(self.model_config)
            metadata_model_config.base_model = self.model_config.aliases[0]
        config = Config(
            model_config=metadata_model_config,
            num_inference_steps=num_inference_steps,
            height=run_height,
            width=run_width,
            guidance=effective_guidance,
            scheduler="flow_match_euler_discrete",
        )
        config.scheduler.set_mu(FlowMatchEulerDiscreteScheduler._compute_linear_mu(config.image_seq_len))
        work_dtype = self.transformer.dl2_patch_embed.weight.dtype
        negative = negative_prompt or ""

        # 1. Text encoding (Qwen3.5-0.8B text backbone)
        t_te0 = time.perf_counter()
        if is_edit:
            prompts = [prompt_clean] if cfg_free else [negative, negative, prompt_clean]
            prompt_embeds, prompt_mask = DreamLite2PromptEncoder.encode_prompts(
                prompts, self.tokenizer, self.text_encoder, edit=True, dtype=work_dtype
            )
        else:
            use_cfg = (not cfg_free) and (g_scale > 1.0)
            prompts = [negative, prompt_clean] if use_cfg else [prompt_clean]
            prompt_embeds, prompt_mask = DreamLite2PromptEncoder.encode_prompts(
                prompts, self.tokenizer, self.text_encoder, edit=False, dtype=work_dtype
            )
        text_encoder_s = time.perf_counter() - t_te0

        # 2. Reference VAE encoding
        t_ve0 = time.perf_counter()
        ref_pack = None
        branches = 1 if cfg_free else (3 if is_edit else (2 if g_scale > 1.0 else 1))
        if is_edit:
            ref_latents = DreamLite2LatentCreator.encode_reference_images(
                self.vae,
                images,
                ref_buckets,
                dtype=work_dtype,  # type: ignore[arg-type]
            )
            ref_pack = DreamLite2LatentCreator.build_reference_pack(ref_latents, branches)
        vae_encode_s = time.perf_counter() - t_ve0

        # 3. Denoising loop
        latents = (
            initial_latents.astype(mx.float32)
            if initial_latents is not None
            else DreamLite2LatentCreator.create_noise(seed, run_height, run_width)
        )
        timestep_scale = self.transformer.timestep_scale
        do_t2i_cfg = (not is_edit) and (not cfg_free) and (g_scale > 1.0)
        do_edit_cfg = is_edit and (not cfg_free)

        def step_fn(lat: mx.array, t_val: mx.array) -> mx.array:
            lat_in = mx.repeat(lat, branches, axis=0).astype(work_dtype) if branches > 1 else lat.astype(work_dtype)
            t_in = mx.broadcast_to((t_val * timestep_scale).astype(work_dtype), (branches,))
            pred = self.transformer(
                lat_in,
                prompt_embeds,
                t_in,
                encoder_attention_mask=prompt_mask,
                ref_latents=ref_pack,
            ).astype(mx.float32)
            if do_t2i_cfg:
                uncond, cond = mx.split(pred, 2, axis=0)
                return uncond + g_scale * (cond - uncond)
            if do_edit_cfg:
                uncond, img_only, txt_and_img = mx.split(pred, 3, axis=0)
                return uncond + tg_scale * (txt_and_img - img_only) + ig_scale * (img_only - uncond)
            return pred

        runner = (
            mx.compile(step_fn) if (use_compile and not AppleSiliconUtil.is_m1_or_m2() and not is_edit) else step_fn
        )

        t_den0 = time.perf_counter()
        ctx = self.callbacks.start(seed=seed, prompt=prompt_clean, config=config)
        ctx.before_loop(latents)
        for t in config.time_steps:
            try:
                velocity = runner(latents, config.scheduler.timesteps[t])
                latents = config.scheduler.step(noise=velocity, timestep=t, latents=latents)
                mx.eval(latents)
                ctx.in_loop(t, latents)
            except KeyboardInterrupt:  # noqa: PERF203
                ctx.interruption(t, latents)
                raise StopImageGenerationException(
                    f"Stopping image generation at step {t + 1}/{config.num_inference_steps}"
                )
        ctx.after_loop(latents)
        denoise_s = time.perf_counter() - t_den0

        # 4. Decode via TAEF2
        t_vd0 = time.perf_counter()
        decoded = DreamLite2LatentCreator.decode_latents(self.vae, latents)
        vae_decode_s = time.perf_counter() - t_vd0
        total_s = time.perf_counter() - t_wall_start

        self.last_timings = {
            "text_encoder_s": round(text_encoder_s, 4),
            "vae_encode_s": round(vae_encode_s, 4),
            "denoise_s": round(denoise_s, 4),
            "vae_decode_s": round(vae_decode_s, 4),
            "total_s": round(total_s, 4),
            "steps": num_inference_steps,
            "branches": branches,
            "num_refs": len(images) if images else 0,
            "height": run_height,
            "width": run_width,
        }

        return ImageUtil.to_image(
            decoded_latents=decoded,
            config=config,
            seed=seed,
            prompt=prompt_clean,
            quantization=self.bits,
            generation_time=total_s,
            negative_prompt=negative_prompt,
            image_paths=image_paths,
            generation_parameters={
                **({"text_guidance": tg_scale, "image_guidance": ig_scale} if do_edit_cfg else {}),
                **self.compute_precision.generation_parameters(),
            },
        )

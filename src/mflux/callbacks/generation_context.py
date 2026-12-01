from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import mlx.core as mx
import PIL.Image
import tqdm

from mflux.cli.graceful_shutdown import GracefulShutdown

if TYPE_CHECKING:
    from mflux.callbacks.callback_registry import CallbackRegistry
    from mflux.models.common.config.config import Config


class GenerationContext:
    _OPT_IN_KINDS = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)

    def __init__(
        self,
        registry: CallbackRegistry,
        seed: int,
        prompt: str,
        config: Config,
    ):
        self._registry = registry
        self._seed = seed
        self._prompt = prompt
        self._config = config
        self._last_step: int | None = None
        self._last_time_steps: tqdm | None = None

    def before_loop(
        self,
        latents: mx.array,
        *,
        canny_image: PIL.Image.Image | None = None,
        depth_image: PIL.Image.Image | None = None,
        control_images: list[PIL.Image.Image] | None = None,
    ) -> None:
        GracefulShutdown.raise_if_requested()
        for subscriber in self._registry.before_loop_callbacks():
            subscriber.call_before_loop(
                seed=self._seed,
                prompt=self._prompt,
                latents=latents,
                config=self._config,
                canny_image=canny_image,
                depth_image=depth_image,
                control_images=control_images,
            )

    def in_loop(
        self,
        t: int,
        latents: mx.array,
        time_steps: tqdm = None,
        denoised: mx.array | None = None,
    ) -> None:
        time_steps = time_steps or self._config.time_steps
        if GracefulShutdown.is_requested():
            self.interruption(t, latents, time_steps=time_steps)
            GracefulShutdown.raise_if_requested(step=t, total_steps=self._config.num_inference_steps)
        self._last_step = t
        self._last_time_steps = time_steps
        for subscriber in self._registry.in_loop_callbacks():
            # Opt-in by declaring `denoised`; `**kwargs` alone does not opt in, so a decorator
            # without `functools.wraps` or a bare Mock stays untouched.
            extra = {"denoised": denoised} if GenerationContext._accepts_denoised(subscriber) else {}
            subscriber.call_in_loop(
                t=t,
                seed=self._seed,
                prompt=self._prompt,
                latents=latents,
                config=self._config,
                time_steps=time_steps,
                **extra,
            )

    def after_loop(self, latents: mx.array) -> None:
        if GracefulShutdown.is_requested():
            if self._last_step is not None:
                self.interruption(self._last_step, latents, time_steps=self._last_time_steps)
                GracefulShutdown.raise_if_requested(
                    step=self._last_step,
                    total_steps=self._config.num_inference_steps,
                )
            GracefulShutdown.raise_if_requested()
        for subscriber in self._registry.after_loop_callbacks():
            subscriber.call_after_loop(
                seed=self._seed,
                prompt=self._prompt,
                latents=latents,
                config=self._config,
            )

    def interruption(self, t: int, latents: mx.array, time_steps: tqdm = None) -> None:
        time_steps = time_steps or self._config.time_steps
        for subscriber in self._registry.interrupt_callbacks():
            subscriber.call_interrupt(
                t=t,
                seed=self._seed,
                prompt=self._prompt,
                latents=latents,
                config=self._config,
                time_steps=time_steps,
            )

    @staticmethod
    def _accepts_denoised(subscriber) -> bool:
        try:
            parameters = inspect.signature(subscriber.call_in_loop).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(p.name == "denoised" and p.kind in GenerationContext._OPT_IN_KINDS for p in parameters)

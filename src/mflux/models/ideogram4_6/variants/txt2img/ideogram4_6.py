from mflux.models.ideogram4_6.variants.ideogram4_6_core import _Ideogram46Core
from mflux.utils.generated_image import GeneratedImage


class Ideogram46(_Ideogram46Core):
    def generate_image(
        self,
        seed: int,
        prompt: str,
        num_inference_steps: int | None = None,
        height: int = 1024,
        width: int = 1024,
        original_prompt: str | None = None,
    ) -> GeneratedImage:
        return self._generate(
            seed=seed,
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            height=height,
            width=width,
            original_prompt=original_prompt,
        )

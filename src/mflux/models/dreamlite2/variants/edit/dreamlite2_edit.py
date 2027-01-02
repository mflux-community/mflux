from pathlib import Path

from PIL import Image

from mflux.models.dreamlite2.variants.dreamlite2_core import _DreamLite2Core
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.image_util import ImageUtil


class DreamLite2Edit(_DreamLite2Core):
    def generate_image(
        self,
        seed: int,
        prompt: str,
        image_paths: list[Path | str],
        num_inference_steps: int | None = None,
        height: int | None = None,
        width: int | None = None,
        text_guidance: float | None = None,
        image_guidance: float | None = None,
        negative_prompt: str | None = None,
    ) -> GeneratedImage:
        if not image_paths:
            raise ValueError("DreamLite2Edit requires at least one image path")
        if len(image_paths) > 4:
            raise ValueError(
                f"DreamLite2 supports up to 4 input images (source + 3 references), got {len(image_paths)}"
            )
        loaded = [ImageUtil.load_image(path) for path in image_paths]
        output_size = (loaded[0].width if width is None else width, loaded[0].height if height is None else height)
        if min(output_size) <= 0:
            raise ValueError(f"width and height must be positive, got {output_size[0]}x{output_size[1]}")
        bucket_height = None if (width is None and height is None) else output_size[1]
        bucket_width = None if (width is None and height is None) else output_size[0]
        generated = self._generate(
            seed=seed,
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            height=bucket_height,
            width=bucket_width,
            text_guidance=text_guidance,
            image_guidance=image_guidance,
            negative_prompt=negative_prompt,
            images=loaded,
            image_paths=image_paths,
        )
        if generated.image.size != output_size:
            generated.image = generated.image.resize(output_size, Image.Resampling.LANCZOS)
            generated.width, generated.height = output_size
        return generated

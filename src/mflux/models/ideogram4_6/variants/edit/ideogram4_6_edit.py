from pathlib import Path

import PIL.Image

from mflux.models.ideogram4_6.latent_creator import Ideogram46ReferenceImages
from mflux.models.ideogram4_6.variants.edit.snapback import diff_snapback
from mflux.models.ideogram4_6.variants.ideogram4_6_core import _Ideogram46Core
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.image_util import ImageUtil


class Ideogram46Edit(_Ideogram46Core):
    def generate_image(
        self,
        seed: int,
        prompt: str,
        image_paths: list[Path | str],
        num_inference_steps: int | None = None,
        height: int | None = None,
        width: int | None = None,
        snapback: bool = True,
    ) -> GeneratedImage:
        # width/height None -> the output comes back at the size of the first reference image. Snapback then
        # restores the pixels the edit did not change from that reference.
        if not image_paths:
            raise ValueError("Ideogram 4.6 editing needs at least one reference image")
        if (width is None) != (height is None):
            raise ValueError("pass both width and height, or neither")
        images = [ImageUtil.load_image(path).convert("RGB") for path in image_paths]
        output_size = None
        if width is None:
            output_size = images[0].size
            width, height = Ideogram46ReferenceImages.snap_size(output_size)
        generated = self._generate(
            seed=seed,
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            height=height,
            width=width,
            references=Ideogram46ReferenceImages.prepare(images),
            image_paths=image_paths,
        )
        image = generated.image
        if output_size is not None and output_size != image.size:
            image = image.resize(output_size, PIL.Image.Resampling.BICUBIC)
        if snapback and image.size == images[0].size:
            image = diff_snapback(image, images[0])
        generated.image = image
        generated.width, generated.height = image.size
        return generated

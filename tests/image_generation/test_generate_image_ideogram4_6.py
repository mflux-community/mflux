import pytest

from mflux.models.common.config import ModelConfig
from mflux.models.ideogram4_6 import Ideogram46, Ideogram46Edit
from tests.image_generation.helpers.image_generation_test_helper import ImageGeneratorTestHelper


class TestImageGeneratorIdeogram46:
    @pytest.mark.slow
    def test_ideogram4_6_bakery_sign(self):
        ImageGeneratorTestHelper.assert_matches_reference_image(
            reference_image_path="reference_ideogram4_6_bakery_sign.png",
            output_image_path="output_ideogram4_6_bakery_sign.png",
            model_class=Ideogram46,
            model_config=ModelConfig.ideogram4_6_dev(),
            quantize=None,
            steps=12,
            seed=42,
            height=512,
            width=512,
            prompt='A hand-painted wooden shop sign that reads "FRESH BREAD" hanging above a bakery door, morning light',
            mismatch_threshold=0.15,
        )

    @pytest.mark.slow
    def test_ideogram4_6_edit_night(self):
        ImageGeneratorTestHelper.assert_matches_reference_image(
            reference_image_path="reference_ideogram4_6_edit_night.png",
            output_image_path="output_ideogram4_6_edit_night.png",
            model_class=Ideogram46Edit,
            model_config=ModelConfig.ideogram4_6_dev(),
            quantize=None,
            steps=12,
            seed=42,
            height=512,
            width=320,
            image_paths=["unsplash_dog.jpg"],
            prompt="Change the scene to night under a full moon. Keep the puppy and the tulip the same.",
            mismatch_threshold=0.15,
        )

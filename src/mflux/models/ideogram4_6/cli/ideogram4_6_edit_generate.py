from argparse import Namespace
from pathlib import Path

from mflux.callbacks.callback_manager import CallbackManager
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.cli.parser.parsers import CommandLineParser
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.common.vae.vae_decode_options import VAEDecodeOptions
from mflux.models.ideogram4_6.latent_creator import Ideogram46LatentCreator
from mflux.models.ideogram4_6.variants.edit.ideogram4_6_edit import Ideogram46Edit
from mflux.utils.dimension_resolver import DimensionResolver
from mflux.utils.exceptions import PromptFileReadError, StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.prompt_util import PromptUtil
from mflux.utils.scale_factor import ScaleFactor

DEFAULT_MODEL = "ideogram-4.6-dev"

IGNORED_OPTIONS = {
    "--guidance": "Ideogram 4.6 samples without classifier-free guidance.",
    "--scheduler": "Ideogram 4.6 always runs the logit-normal schedule of its V4_6_TURBO_12 preset.",
}

CONDITIONAL_OPTIONS = {
    **VAEDecodeOptions.conditional_options(),
}

REJECTED_OPTIONS = {
    "--negative-prompt": "Ideogram 4.6 takes no negative prompt; the CLI exits with an error when this is set.",
}


def build_parser() -> CommandLineParser:
    parser = CommandLineParser(
        description=(
            "Edit images with Ideogram 4.6 using one or more reference images. Without --width and --height the "
            "output has the size of the first reference image. Refer to the images by position in the prompt "
            '("image 1", "image 2").'
        )
    )
    parser.add_general_arguments()
    parser.add_model_arguments(require_model_arg=False, default_model=DEFAULT_MODEL)
    parser.add_image_paths_arguments()
    parser.add_image_generator_arguments(supports_metadata_config=True, supports_dimension_scale_factor=True)
    parser.add_output_arguments()
    parser.add_argument(
        "--no-snapback",
        action="store_true",
        help="Keep the raw model output. By default, when the output has the size of the first reference image, "
        "the pixels the edit did not change are restored from that reference.",
    )
    return parser


class Ideogram46EditCommand:
    latent_creator = Ideogram46LatentCreator

    @staticmethod
    def validate(args: Namespace) -> ModelConfig:
        # Keyed on the option, not the value: a metadata sidecar can restore a negative prompt nobody typed.
        if CommandLineParser._option_was_provided("--negative-prompt"):
            raise ValueError("--negative-prompt is not supported for Ideogram 4.6. Describe what you want instead.")
        if not args.image_paths:
            raise ValueError("--image-paths takes at least one image")
        if Ideogram46EditCommand._is_auto(args.width) != Ideogram46EditCommand._is_auto(args.height):
            raise ValueError("pass both --width and --height, or neither")
        return ConfigResolution.resolve_restricted(args.model, DEFAULT_MODEL, model_path=args.model_path)

    @staticmethod
    def load(args: Namespace) -> Ideogram46Edit:
        return Ideogram46Edit(
            model_config=Ideogram46EditCommand.validate(args),
            quantize=args.quantize,
            model_path=args.model_path,
        )

    @staticmethod
    def generate(model: Ideogram46Edit, args: Namespace, seed: int, prompt: str) -> GeneratedImage:
        image_paths = [Path(path) for path in args.image_paths]
        width, height = Ideogram46EditCommand._explicit_size(args.width, args.height, image_paths[0])
        return model.generate_image(
            seed=seed,
            prompt=prompt,
            image_paths=image_paths,
            num_inference_steps=args.steps,
            width=width,
            height=height,
            snapback=not args.no_snapback,
        )

    @staticmethod
    def _is_auto(value: int | ScaleFactor) -> bool:
        return isinstance(value, ScaleFactor) and value.value == 1

    @staticmethod
    def _explicit_size(
        width: int | ScaleFactor, height: int | ScaleFactor, image_path: Path
    ) -> tuple[int | None, int | None]:
        # "auto" (1x) means: come back at the size of the first reference. Any other scale applies to that size.
        if Ideogram46EditCommand._is_auto(width) and Ideogram46EditCommand._is_auto(height):
            return None, None
        return DimensionResolver.resolve(width=width, height=height, reference_image_path=image_path)


@GracefulShutdown.cli_entrypoint
def main():
    parser = build_parser()
    args = parser.parse_args()

    try:
        Ideogram46EditCommand.validate(args)
    except ValueError as error:
        parser.error(str(error))
    CommandLineParser.warn_ignored_options(IGNORED_OPTIONS)
    VAEDecodeOptions.warn_encode_only_tiling()

    model = Ideogram46EditCommand.load(args)

    memory_saver = CallbackManager.register_callbacks(
        args=args,
        model=model,
        latent_creator=Ideogram46EditCommand.latent_creator,
    )

    try:
        for seed in args.seed:
            image = Ideogram46EditCommand.generate(model, args, seed, PromptUtil.read_prompt(args))
            image.save(path=args.output.format(seed=seed), export_json_metadata=args.metadata)
    except (StopImageGenerationException, PromptFileReadError) as exc:
        print(exc)
    finally:
        if memory_saver:
            print(memory_saver.memory_stats())


if __name__ == "__main__":
    main()

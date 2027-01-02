import warnings
from argparse import Namespace

from mflux.callbacks.callback_manager import CallbackManager
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.cli.parser.parsers import CommandLineParser, positive_float
from mflux.models.common.compute_precision import ComputePrecision
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.dreamlite2.cli.dreamlite2_generate import (
    COMPUTE_PRECISION_HELP,
    DEFAULT_MLX_CACHE_LIMIT_GB,
    DEFAULT_MODEL,
    FAMILY_MODELS,
    IGNORED_OPTIONS as BASE_IGNORED_OPTIONS,
)
from mflux.models.dreamlite2.latent_creator.dreamlite2_latent_creator import DreamLite2LatentCreator
from mflux.models.dreamlite2.variants.edit.dreamlite2_edit import DreamLite2Edit
from mflux.utils.dimension_resolver import DimensionResolver
from mflux.utils.exceptions import PromptFileReadError, StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.prompt_util import PromptUtil

IGNORED_OPTIONS = {
    **BASE_IGNORED_OPTIONS,
    "--guidance": "DreamLite2 edit uses --text-guidance and --image-guidance instead of --guidance.",
}

DEFAULT_TEXT_GUIDANCE = DreamLite2Edit.DEFAULT_TEXT_GUIDANCE
DEFAULT_IMAGE_GUIDANCE = DreamLite2Edit.DEFAULT_IMAGE_GUIDANCE


def build_parser() -> CommandLineParser:
    parser = CommandLineParser(
        description=(
            "Edit or compose images (1 to 4 inputs) with DreamLite2. "
            "Pass source image first, followed by up to 3 reference images."
        )
    )
    parser.add_general_arguments()
    parser.add_model_arguments(require_model_arg=False, default_model=DEFAULT_MODEL)
    parser.add_image_paths_arguments()
    parser.add_image_generator_arguments(supports_metadata_config=True, supports_dimension_scale_factor=True)
    parser.add_argument(
        "--text-guidance",
        type=positive_float,
        default=None,
        help=f"Text CFG weight for DreamLite2-base edits (default: {DEFAULT_TEXT_GUIDANCE}). Ignored on mobile.",
    )
    parser.add_argument(
        "--image-guidance",
        type=positive_float,
        default=None,
        help=f"Image CFG weight for DreamLite2-base edits (default: {DEFAULT_IMAGE_GUIDANCE}). Ignored on mobile.",
    )
    parser.add_compute_precision_arguments(help_text=COMPUTE_PRECISION_HELP)
    parser.add_output_arguments()
    parser.set_defaults(mlx_cache_limit_gb=DEFAULT_MLX_CACHE_LIMIT_GB)
    return parser


class DreamLite2EditCommand:
    latent_creator = DreamLite2LatentCreator

    @staticmethod
    def validate(args: Namespace) -> ModelConfig:
        if not args.image_paths or len(args.image_paths) > 4:
            raise ValueError(f"--image-paths takes 1 to 4 images for DreamLite2, got {len(args.image_paths)}.")
        for option, value in (("--width", args.width), ("--height", args.height)):
            if isinstance(value, int) and value <= 0:
                raise ValueError(f"{option} must be positive, got {value}.")
        return ConfigResolution.resolve_restricted(
            args.model,
            DEFAULT_MODEL,
            model_path=args.model_path,
            extra_keys=FAMILY_MODELS,
            base_model=args.base_model,
        )

    @staticmethod
    def load(args: Namespace) -> DreamLite2Edit:
        return DreamLite2Edit(
            model_config=DreamLite2EditCommand.validate(args),
            quantize=args.quantize,
            model_path=args.model_path,
            compute_precision=ComputePrecision.dtype_for(args.compute_precision),
        )

    @staticmethod
    def generate(model: DreamLite2Edit, args: Namespace, seed: int, prompt: str) -> GeneratedImage:
        image_path = args.image_paths[0]
        width, height = DimensionResolver.resolve(
            width=args.width,
            height=args.height,
            reference_image_path=image_path,
        )
        return model.generate_image(
            seed=seed,
            prompt=prompt,
            image_paths=list(args.image_paths),
            negative_prompt=PromptUtil.read_negative_prompt(args),
            width=width,
            height=height,
            text_guidance=args.text_guidance,
            image_guidance=args.image_guidance,
            num_inference_steps=args.steps,
        )


@GracefulShutdown.cli_entrypoint
def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        model_config = DreamLite2EditCommand.validate(args)
    except ValueError as exc:
        parser.error(str(exc))
    CommandLineParser.warn_ignored_options(IGNORED_OPTIONS)
    if not model_config.supports_guidance and (
        CommandLineParser._option_was_provided("--text-guidance")
        or CommandLineParser._option_was_provided("--image-guidance")
    ):
        warnings.warn("DreamLite2-mobile is CFG-free; --text-guidance and --image-guidance are ignored.", stacklevel=2)
    model = DreamLite2EditCommand.load(args)
    memory_saver = CallbackManager.register_callbacks(
        args=args,
        model=model,
        latent_creator=DreamLite2EditCommand.latent_creator,
    )
    try:
        for seed in args.seed:
            image = DreamLite2EditCommand.generate(model, args, seed, PromptUtil.read_prompt(args))
            image.save(path=args.output.format(seed=seed), export_json_metadata=args.metadata)
    except (StopImageGenerationException, PromptFileReadError) as exc:
        print(exc)
    finally:
        if memory_saver:
            print(memory_saver.memory_stats())


if __name__ == "__main__":
    main()

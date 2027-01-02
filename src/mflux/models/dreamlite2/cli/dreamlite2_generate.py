import warnings
from argparse import Namespace

from mflux.callbacks.callback_manager import CallbackManager
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.cli.parser.parsers import CommandLineParser
from mflux.models.common.compute_precision import ComputePrecision
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.dreamlite2.latent_creator.dreamlite2_latent_creator import DreamLite2LatentCreator
from mflux.models.dreamlite2.variants.txt2img.dreamlite2 import DreamLite2
from mflux.utils.dimension_resolver import DimensionResolver
from mflux.utils.exceptions import PromptFileReadError, StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.prompt_util import PromptUtil

DEFAULT_MODEL = "dreamlite2"
FAMILY_MODELS = ("dreamlite2-mobile",)
DEFAULT_MLX_CACHE_LIMIT_GB = 1.0

IGNORED_OPTIONS = {
    "--scheduler": "DreamLite2 always runs the flow-match Euler schedule it was trained with.",
    "--vae-tiling": "DreamLite2 decodes with a tiny autoencoder (TAEF2); tiling is not needed.",
    "--vae-tile-size": "DreamLite2 decodes with a tiny autoencoder (TAEF2); tiling is not needed.",
}

MOBILE_GUIDANCE_WARNING = "DreamLite2-mobile is distilled to run without guidance; the value is ignored."
COMPUTE_PRECISION_HELP = "Run the DreamLite2 transformer in this precision (float16); the text encoder and VAE keep their own."

GUIDANCE_OPTIONS = {
    "--negative-prompt": {
        "condition": "guidance above 1.0",
        "reason": "the negative prompt is guidance's second pass, so at guidance 1.0 it is never encoded.",
    },
}


def build_parser() -> CommandLineParser:
    parser = CommandLineParser(
        description="Generate an image using DreamLite2 (20 steps with CFG; DreamLite2-mobile runs 4 CFG-free steps)."
    )
    parser.add_general_arguments()
    parser.add_model_arguments(require_model_arg=False, default_model=DEFAULT_MODEL)
    parser.add_image_generator_arguments(supports_metadata_config=True)
    parser.add_compute_precision_arguments(help_text=COMPUTE_PRECISION_HELP)
    parser.add_output_arguments()
    parser.set_defaults(mlx_cache_limit_gb=DEFAULT_MLX_CACHE_LIMIT_GB)
    return parser


class DreamLite2Command:
    latent_creator = DreamLite2LatentCreator

    @staticmethod
    def validate(args: Namespace) -> ModelConfig:
        model_config = ConfigResolution.resolve_restricted(
            args.model,
            DEFAULT_MODEL,
            model_path=args.model_path,
            extra_keys=FAMILY_MODELS,
            base_model=args.base_model,
        )
        width, height = DimensionResolver.resolve(width=args.width, height=args.height)
        DreamLite2LatentCreator.check_size(height=height, width=width)
        return model_config

    @staticmethod
    def load(args: Namespace) -> DreamLite2:
        return DreamLite2(
            model_config=DreamLite2Command.validate(args),
            quantize=args.quantize,
            model_path=args.model_path,
            compute_precision=ComputePrecision.dtype_for(args.compute_precision),
        )

    @staticmethod
    def warn_guidance_on_mobile(args: Namespace, model_config: ModelConfig) -> None:
        if not model_config.supports_guidance and CommandLineParser._option_was_provided("--guidance"):
            warnings.warn(f"--guidance {args.guidance}: {MOBILE_GUIDANCE_WARNING}", stacklevel=2)

    @staticmethod
    def generate(model: DreamLite2, args: Namespace, seed: int, prompt: str) -> GeneratedImage:
        width, height = DimensionResolver.resolve(width=args.width, height=args.height)
        return model.generate_image(
            seed=seed,
            prompt=prompt,
            negative_prompt=PromptUtil.read_negative_prompt(args),
            width=width,
            height=height,
            guidance=args.guidance,
            num_inference_steps=args.steps,
        )


@GracefulShutdown.cli_entrypoint
def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        model_config = DreamLite2Command.validate(args)
    except ValueError as exc:
        parser.error(str(exc))
    CommandLineParser.warn_ignored_options(IGNORED_OPTIONS)
    DreamLite2Command.warn_guidance_on_mobile(args, model_config)
    model = DreamLite2Command.load(args)
    memory_saver = CallbackManager.register_callbacks(
        args=args,
        model=model,
        latent_creator=DreamLite2Command.latent_creator,
    )
    try:
        for seed in args.seed:
            image = DreamLite2Command.generate(model, args, seed, PromptUtil.read_prompt(args))
            image.save(path=args.output.format(seed=seed), export_json_metadata=args.metadata)
    except (StopImageGenerationException, PromptFileReadError) as exc:
        print(exc)
    finally:
        if memory_saver:
            print(memory_saver.memory_stats())


if __name__ == "__main__":
    main()

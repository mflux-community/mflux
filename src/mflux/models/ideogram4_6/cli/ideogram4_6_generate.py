from argparse import Namespace

from mflux.callbacks.callback_manager import CallbackManager
from mflux.callbacks.shutdown_state import ShutdownState
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.cli.parser.parsers import CommandLineParser, lora_init_kwargs_from_args
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.common.vae.vae_decode_options import VAEDecodeOptions
from mflux.models.ideogram4_6.cli.ideogram4_6_magic_prompt import Ideogram46MagicPromptOption
from mflux.models.ideogram4_6.latent_creator import Ideogram46LatentCreator
from mflux.models.ideogram4_6.variants.txt2img.ideogram4_6 import Ideogram46
from mflux.utils.dimension_resolver import DimensionResolver
from mflux.utils.exceptions import PromptFileReadError, StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.prompt_util import PromptUtil

DEFAULT_MODEL = "ideogram-4.6-dev"

# Single source of truth for options this CLI accepts but cannot honour: the runtime
# warning and the mflux-capabilities dump both read it.
IGNORED_OPTIONS = {
    **VAEDecodeOptions.ignored_options(),
    "--guidance": "Ideogram 4.6 samples without classifier-free guidance.",
    "--scheduler": "Ideogram 4.6 always runs the logit-normal schedule of its V4_6_TURBO_12 preset.",
}

REJECTED_OPTIONS = {
    "--negative-prompt": "Ideogram 4.6 takes no negative prompt; the CLI exits with an error when this is set.",
}


def build_parser() -> CommandLineParser:
    parser = CommandLineParser(description="Generate an image using Ideogram 4.6.")
    parser.add_general_arguments()
    parser.add_model_arguments(require_model_arg=False, default_model=DEFAULT_MODEL)
    parser.add_lora_arguments()
    parser.add_image_generator_arguments(supports_metadata_config=True)
    parser.add_output_arguments()
    Ideogram46MagicPromptOption.add_argument(parser)
    return parser


class Ideogram46Command:
    latent_creator = Ideogram46LatentCreator

    @staticmethod
    def validate(args: Namespace) -> ModelConfig:
        # Keyed on the option, not the value: a metadata sidecar can restore a negative prompt nobody typed.
        if CommandLineParser._option_was_provided("--negative-prompt"):
            raise ValueError("--negative-prompt is not supported for Ideogram 4.6. Describe what you want instead.")
        Ideogram46LatentCreator.validate_dimensions(width=args.width, height=args.height)
        return ConfigResolution.resolve_restricted(
            args.model, DEFAULT_MODEL, model_path=args.model_path, base_model=args.base_model
        )

    @staticmethod
    def load(args: Namespace) -> Ideogram46:
        return Ideogram46(
            model_config=Ideogram46Command.validate(args),
            quantize=args.quantize,
            model_path=args.model_path,
            **lora_init_kwargs_from_args(args),
        )

    @staticmethod
    def generate(
        model: Ideogram46, args: Namespace, seed: int, prompt: str, caption: str | None = None
    ) -> GeneratedImage:
        # caption is the magic prompt rewrite of prompt, when --magic-prompt made one.
        width, height = DimensionResolver.resolve(width=args.width, height=args.height, reference_image_path=None)
        return model.generate_image(
            seed=seed,
            prompt=caption or prompt,
            num_inference_steps=args.steps,
            width=width,
            height=height,
            original_prompt=prompt if caption else None,
        )

    @staticmethod
    def magic_prompt(args: Namespace, prompt: str) -> str | None:
        width, height = DimensionResolver.resolve(width=args.width, height=args.height, reference_image_path=None)
        return Ideogram46MagicPromptOption.rewrite(args, prompt, width=width, height=height)


@GracefulShutdown.cli_entrypoint
def main():
    parser = build_parser()
    args = parser.parse_args()

    try:
        Ideogram46Command.validate(args)
    except ValueError as error:
        parser.error(str(error))
    CommandLineParser.warn_ignored_options(IGNORED_OPTIONS)

    # With --magic-prompt the prompt is read once, here: the caption belongs to that text for every seed.
    # Without it the seed loop does all the reading, and stdin can be read only once.
    try:
        typed = PromptUtil.read_prompt(args) if args.magic_prompt else None
    except (StopImageGenerationException, PromptFileReadError) as exc:
        print(exc)
        return
    caption = Ideogram46Command.magic_prompt(args, typed) if typed is not None else None
    model = Ideogram46Command.load(args)

    memory_saver = CallbackManager.register_callbacks(
        args=args,
        model=model,
        latent_creator=Ideogram46Command.latent_creator,
    )

    try:
        for seed in args.seed:
            ShutdownState.raise_if_requested()  # A stop during the last seed's save ends here.
            prompt = typed if typed is not None else PromptUtil.read_prompt(args)
            image = Ideogram46Command.generate(model, args, seed, prompt, caption)
            image.save(path=args.output.format(seed=seed), export_json_metadata=args.metadata)
    except (StopImageGenerationException, PromptFileReadError) as exc:
        print(exc)
    finally:
        if memory_saver:
            print(memory_saver.memory_stats())


if __name__ == "__main__":
    main()

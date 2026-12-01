from argparse import Namespace

from mflux.callbacks.callback_manager import CallbackManager
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.cli.parser.parsers import CommandLineParser, lora_init_kwargs_from_args
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.common.vae.vae_decode_options import VAEDecodeOptions
from mflux.models.ideogram4.latent_creator import Ideogram4LatentCreator
from mflux.models.ideogram4.model.ideogram4_scheduler import Ideogram4Scheduler
from mflux.models.ideogram4.variants.txt2img.ideogram4 import Ideogram4
from mflux.utils.dimension_resolver import DimensionResolver
from mflux.utils.exceptions import PromptFileReadError, StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.prompt_util import PromptUtil

# The model this CLI runs when --model is omitted. --steps is ignored at generation time
# (the preset owns the step count), but the parser still writes the resolved value into
# the metadata sidecar, so it has to name this model rather than fall back to FLUX.1-dev.
DEFAULT_MODEL = "ideogram4"

# Single source of truth for options this CLI accepts but cannot honour: the runtime
# warning and the mflux-capabilities dump both read it.
IGNORED_OPTIONS = {
    **VAEDecodeOptions.ignored_options(),
    "--steps": "Ideogram 4 presets define the step count.",
    "--guidance": "Ideogram 4 presets define the guidance schedule.",
    "--negative-prompt": "Ideogram 4's CFG negative is the empty prompt; a user negative is never encoded.",
}


def build_parser() -> CommandLineParser:
    parser = CommandLineParser(description="Generate an image using Ideogram 4.")
    parser.add_general_arguments()
    parser.add_model_arguments(require_model_arg=False, default_model=DEFAULT_MODEL)
    parser.add_lora_arguments()
    parser.add_image_generator_arguments(supports_metadata_config=True)
    parser.add_pid_decode_arguments()
    parser.add_output_arguments()
    parser.add_vae_full_precision_arguments()
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        choices=sorted(Ideogram4Scheduler.PRESETS),
        help="Ideogram 4 sampler preset (step count, guidance schedule, and noise schedule). Default is V4_DEFAULT_20.",
    )
    parser.add_argument(
        "--strict-caption-validation",
        action="store_true",
        help="Fail when an Ideogram 4 JSON caption has schema warnings.",
    )
    parser.add_argument(
        "--cfg-end",
        type=float,
        default=None,
        help="Fraction of steps (0-1) that run CFG; the remaining steps run cond-only "
        "(guidance 1.0, skipping the unconditional forward). Lower = faster. Default: full CFG.",
    )
    return parser


class Ideogram4Command:
    latent_creator = Ideogram4LatentCreator

    @staticmethod
    def validate(args: Namespace) -> ModelConfig:
        # Weight-free: resolves --model against the in-memory registry only. "ideogram-4-fp8"
        # is the registry key behind DEFAULT_MODEL's alias. The old is_builtin_name gate sent
        # every foreign builtin name ("dev", "qwen-image") down the custom-checkpoint branch
        # with model_path=None, which silently ran the default Ideogram checkpoint; now those
        # names error.
        return ConfigResolution.resolve_restricted(args.model, "ideogram-4-fp8", model_path=args.model_path)

    @staticmethod
    def load(args: Namespace) -> Ideogram4:
        model = Ideogram4(
            model_config=Ideogram4Command.validate(args),
            quantize=args.quantize,
            model_path=args.model_path,
            **lora_init_kwargs_from_args(args),
        )
        VAEDecodeOptions.apply(args, model)
        return model

    @staticmethod
    def generate(model: Ideogram4, args: Namespace, seed: int, prompt: str) -> GeneratedImage:
        # No steps and no guidance: the preset owns both.
        width, height = DimensionResolver.resolve(
            width=args.width,
            height=args.height,
            reference_image_path=None,
        )
        return model.generate_image(
            seed=seed,
            prompt=prompt,
            width=width,
            height=height,
            preset=args.preset,
            strict_caption_validation=args.strict_caption_validation,
            cfg_end=args.cfg_end,
            pid_decode=args.pid_decode,
            pid_degrade_sigma=args.pid_degrade_sigma,
        )


@GracefulShutdown.cli_entrypoint
def main():
    parser = build_parser()
    args = parser.parse_args()

    # --model is checked before the ignored-option warnings, so a bad name fails without
    # them. load() checks it again; the check is cheap and pure.
    Ideogram4Command.validate(args)
    CommandLineParser.warn_ignored_options(IGNORED_OPTIONS)

    model = Ideogram4Command.load(args)

    memory_saver = CallbackManager.register_callbacks(
        args=args,
        model=model,
        latent_creator=Ideogram4Command.latent_creator,
    )

    try:
        for seed in args.seed:
            image = Ideogram4Command.generate(model, args, seed, PromptUtil.read_prompt(args))
            image.save(path=args.output.format(seed=seed), export_json_metadata=args.metadata)
    except (StopImageGenerationException, PromptFileReadError) as exc:
        print(exc)
    finally:
        if memory_saver:
            print(memory_saver.memory_stats())


if __name__ == "__main__":
    main()

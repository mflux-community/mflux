import copy
import gc
import warnings
from argparse import BooleanOptionalAction, Namespace

import mlx.core as mx

from mflux.callbacks.callback_manager import CallbackManager
from mflux.callbacks.shutdown_state import ShutdownState
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.cli.parser.parsers import CommandLineParser, lora_init_kwargs_from_args
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
from mflux.models.common.vae.vae_decode_options import VAEDecodeOptions
from mflux.models.fibo2.latent_creator.fibo2_latent_creator import Fibo2LatentCreator
from mflux.models.fibo2.model.fibo2_text_encoder.fibo2_caption_check import Fibo2CaptionCheck
from mflux.models.fibo2.model.fibo2_text_encoder.prompt_encoder import Fibo2PromptEncoder
from mflux.models.fibo2.variants.txt2img.fibo2 import Fibo2
from mflux.models.fibo2.weights.fibo2_weight_definition import Fibo2WeightDefinition
from mflux.models.fibo_vlm.model.fibo_vlm import FiboVLM
from mflux.utils.dimension_resolver import DimensionResolver
from mflux.utils.exceptions import PromptFileReadError, StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.prompt_util import PromptUtil

# The model this CLI runs. The parser needs it to key the --steps default off the right model.
DEFAULT_MODEL = "fibo2"
# Edit Turbo generates from a caption too, in 4 steps without guidance
FAMILY_MODELS = ("fibo2-edit-turbo",)

# Options the shared parser adds that FIBO 2 cannot use: kept accepted so scripts do not break, but reported
IGNORED_OPTIONS = {
    "--scheduler": "FIBO 2 always runs the flow-match Euler schedule it was trained with.",
    "--lora-style": "Named LoRA styles are only supported by the Flux in-context CLI; use --lora.",
    **VAEDecodeOptions.ignored_options(),
}

TURBO_GUIDANCE_WARNING = (
    "Edit Turbo is distilled to run without guidance; a value above 1 still runs the negative pass."
)

# Options that act through guidance's second pass, which does not run at guidance 1.0. Both commands warn about them.
GUIDANCE_OPTIONS = {
    "--negative-prompt": {
        "condition": "guidance above 1.0",
        "reason": "the negative prompt is guidance's second pass, so at guidance 1.0 it is never encoded.",
    },
    "--cfg-end": {
        "condition": "guidance above 1.0",
        "reason": "it ends guidance's second pass early, so at guidance 1.0 it changes nothing.",
    },
}

CONDITIONAL_OPTIONS = {
    **GUIDANCE_OPTIONS,
}


def build_parser() -> CommandLineParser:
    parser = CommandLineParser(description="Generate an image using the FIBO 2 model.")
    parser.add_general_arguments()
    parser.add_model_arguments(require_model_arg=False, default_model=DEFAULT_MODEL)
    # Editing has its own command, mflux-generate-fibo2-edit.
    parser.add_image_generator_arguments(supports_metadata_config=True)
    parser.add_argument("--expand-prompt", action="store_true", help="Write a JSON caption from a plain-text prompt with FIBO-vlm (briaai/FIBO-vlm, about 8 GB on first use) before FIBO 2 loads, and generate from it. A JSON caption is used as it is.")  # fmt: off
    parser.add_argument("--text-images", dest="render_text_images", action=BooleanOptionalAction, default=True, help="Show the text encoder images of the caption's text_render texts (default). FIBO 2 renders text better with them; --no-text-images turns them off.")  # fmt: off
    parser.add_lora_arguments()
    parser.add_step_cache_arguments()
    parser.add_cfg_end_arguments()
    parser.add_output_arguments()
    parser.add_vae_full_precision_arguments()
    return parser


class Fibo2Command:
    latent_creator = Fibo2LatentCreator

    @staticmethod
    def validate(args: Namespace) -> ModelConfig:
        model_config = ConfigResolution.resolve_restricted(
            args.model,
            DEFAULT_MODEL,
            model_path=args.model_path,
            extra_keys=FAMILY_MODELS,
            base_model=args.base_model,
        )
        Fibo2CaptionCheck.check_args(args, edit=False)
        return model_config

    @staticmethod
    def load(args: Namespace) -> Fibo2:
        model = Fibo2(
            model_config=Fibo2Command.validate(args),
            quantize=args.quantize,
            model_path=args.model_path,
            **lora_init_kwargs_from_args(args),
        )
        VAEDecodeOptions.apply(args, model)
        return model

    @staticmethod
    def expand_prompt(prompt: str, quantize: int | None) -> str:
        # FIBO-vlm writes the caption with the seed FIBO's command uses, and is freed before FIBO 2 loads. Its captions
        # keep FIBO 1's scores, which FIBO 2 drops when it reads them. The caption is checked like a given one, so one
        # that is cut short or has a field of the wrong type raises before FIBO 2 loads.
        if Fibo2PromptEncoder.caption(prompt) is not None:
            return prompt
        vlm = FiboVLM(quantize=quantize)
        caption = vlm.generate(prompt=prompt, seed=42)
        del vlm
        gc.collect()
        mx.clear_cache()
        print(f"FIBO-vlm caption: {caption}")
        Fibo2CaptionCheck.check(caption, edit=False)
        return caption

    @staticmethod
    def warn_guidance_on_turbo(args: Namespace, model_config: ModelConfig) -> None:
        if not model_config.supports_guidance and args.guidance is not None and args.guidance > 1.0:
            warnings.warn(f"--guidance {args.guidance}: {TURBO_GUIDANCE_WARNING}", stacklevel=2)

    @staticmethod
    def warn_unused_guidance_options(args: Namespace, model_config: ModelConfig) -> None:
        # Guidance is off when set to 1 or below, or left to Edit Turbo's default of 1
        guidance_off = args.guidance <= 1.0 if args.guidance is not None else not model_config.supports_guidance
        for option, entry in GUIDANCE_OPTIONS.items():
            if guidance_off and CommandLineParser._option_was_provided(option):
                warnings.warn(f"{option} is ignored at guidance 1.0; {entry['reason']}", stacklevel=2)

    @staticmethod
    def generate(model: Fibo2, args: Namespace, seed: int, prompt: str) -> GeneratedImage:
        width, height = DimensionResolver.resolve(width=args.width, height=args.height)
        return model.generate_image(
            seed=seed,
            prompt=prompt,
            negative_prompt=PromptUtil.read_negative_prompt(args),
            width=width,
            height=height,
            guidance=args.guidance,
            num_inference_steps=args.steps,
            render_text_images=args.render_text_images,
            step_cache_ratio=args.step_cache_ratio,
            cfg_end=args.cfg_end,
        )


@GracefulShutdown.cli_entrypoint
def main():
    # 0. Parse command line arguments
    parser = build_parser()
    args = parser.parse_args()

    # 1. Check the flags, then load the model
    try:
        model_config = Fibo2Command.validate(args)
    except ValueError as exc:
        parser.error(str(exc))
    CommandLineParser.warn_ignored_options(IGNORED_OPTIONS)
    Fibo2Command.warn_guidance_on_turbo(args, model_config)
    Fibo2Command.warn_unused_guidance_options(args, model_config)
    # FIBO-vlm turns a plain prompt into a caption before FIBO 2 loads, so the two are not in memory together
    expanded_prompt = None
    if args.expand_prompt:
        try:
            # Without -q the VLM follows the level FIBO 2 will load at, as it does with -q N (#938)
            vlm_quantize = PrequantizedResolution.picked_bits(
                model_config,
                args.model_path,
                args.quantize,
                has_loras=bool(args.lora_paths),
                bake_lora=args.bake_lora,
                **PrequantizedResolution.layout(Fibo2WeightDefinition),
            )
            expanded_prompt = Fibo2Command.expand_prompt(PromptUtil.read_prompt(args), vlm_quantize)
        except PromptFileReadError as exc:
            print(exc)
            return
        except ValueError as exc:
            parser.error(f"FIBO-vlm's caption: {exc}")
    model = Fibo2Command.load(args)

    # 2. Register callbacks
    memory_saver = CallbackManager.register_callbacks(
        args=args,
        model=model,
        latent_creator=Fibo2Command.latent_creator,
    )

    try:
        run_args = copy.copy(args)
        run_args.width, run_args.height = DimensionResolver.resolve(width=args.width, height=args.height)
        for seed in args.seed:
            # An expanded prompt skips read_prompt and its stop check, so check here: a stop during
            # the last seed's save must end before the next seed's encoding.
            ShutdownState.raise_if_requested()
            # 3. Generate an image for each seed value. A prompt from stdin, or a file edited between seeds, is
            # only read here, so check it before the step loop rather than end in a traceback
            prompt = expanded_prompt or PromptUtil.read_prompt(args)
            try:
                Fibo2CaptionCheck.check(prompt, edit=False)
            except ValueError as exc:
                parser.error(str(exc))
            image = Fibo2Command.generate(model, run_args, seed, prompt)
            # 4. Save the image
            image.save(path=args.output.format(seed=seed), export_json_metadata=args.metadata)
    except (StopImageGenerationException, PromptFileReadError) as exc:
        print(exc)
    finally:
        if memory_saver:
            print(memory_saver.memory_stats())


if __name__ == "__main__":
    main()

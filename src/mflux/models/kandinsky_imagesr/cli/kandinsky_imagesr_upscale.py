import copy
import json
from argparse import Namespace
from pathlib import Path

from mflux.callbacks.callback_manager import CallbackManager
from mflux.callbacks.shutdown_state import ShutdownState
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.cli.parser.parsers import CommandLineParser
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.kandinsky_imagesr.latent_creator.kandinsky_imagesr_latent_creator import (
    KandinskyImageSRLatentCreator,
)
from mflux.models.kandinsky_imagesr.model.kandinsky_imagesr_transformer.transformer import BAKED_TIMESTEPS
from mflux.models.kandinsky_imagesr.variants.upscale.kandinsky_imagesr import KandinskyImageSR
from mflux.models.kandinsky_imagesr.variants.upscale.kandinsky_imagesr_util import KandinskyImageSRUtil
from mflux.utils.exceptions import StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage

DEFAULT_MODEL = "kandinsky-imagesr-2.0"
FAMILY_MODELS = ("kandinsky-imagesr-2.0-flash",)

# Accepted so shared scripts keep working, but not honored: the warning and the mflux-capabilities dump both read it.
_OWN_TILING = "Kandinsky ImageSR does its own tiling; --overlap sets the tile overlap."
IGNORED_OPTIONS = {
    "--vae-tiling": _OWN_TILING,
    "--vae-tile-size": _OWN_TILING,
    "--stepwise-image-output-dir": "Kandinsky ImageSR runs one step over tiles, so there are no intermediate images.",
}

SUPPORTED_IMAGE_SUFFIXES = {
    ".bmp",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


def build_parser() -> CommandLineParser:
    parser = CommandLineParser(
        description="Upscale or enhance an image using Kandinsky ImageSR 2.0 (4B) or ImageSR 2.0 Flash (2B)."
    )
    parser.add_general_arguments()
    parser.add_model_arguments(require_model_arg=False, default_model=DEFAULT_MODEL)
    parser.add_kandinsky_imagesr_upscale_arguments()
    parser.add_output_arguments()
    return parser


class KandinskyImageSRCommand:
    latent_creator = KandinskyImageSRLatentCreator

    @staticmethod
    def validate(args: Namespace) -> ModelConfig:
        model_config = ConfigResolution.resolve_restricted(
            args.model,
            DEFAULT_MODEL,
            model_path=args.model_path,
            extra_keys=FAMILY_MODELS,
            base_model=args.base_model,
        )
        if (
            args.model_path is not None
            and args.base_model is None
            and model_config is ModelConfig.kandinsky_imagesr_2_0()
        ):
            detected = KandinskyImageSRCommand._saved_checkpoint_config(Path(args.model_path).expanduser())
            if detected is not None:
                model_config = detected

        KandinskyImageSRUtil.validate_overlap(args.overlap)

        KandinskyImageSRUtil.resolve_timestep(
            upscale_factor=args.upscale_factor,
            one_step_t=args.one_step_t,
            creativity=args.creativity,
            baked_timesteps=BAKED_TIMESTEPS,
        )
        return model_config

    @staticmethod
    def load(args: Namespace) -> KandinskyImageSR:
        return KandinskyImageSR(
            model_config=KandinskyImageSRCommand.validate(args),
            quantize=args.quantize,
            model_path=args.model_path,
        )

    @staticmethod
    def generate(
        model: KandinskyImageSR,
        args: Namespace,
        seed: int = 0,
        prompt: str = "",
        image_path: Path | None = None,
    ) -> GeneratedImage:
        del prompt
        target_path = image_path if image_path is not None else args.image_path[0]
        return model.generate_image(
            image_path=target_path,
            upscale_factor=args.upscale_factor,
            creativity=args.creativity,
            one_step_t=args.one_step_t,
            overlap=args.overlap,
            seed=seed,
        )

    @staticmethod
    def expand_image_paths(image_paths: list[Path]) -> list[Path]:
        expanded: list[Path] = []
        for image_path in image_paths:
            if image_path.is_dir():
                dir_images = sorted(
                    [
                        path
                        for path in image_path.iterdir()
                        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
                    ],
                    key=lambda path: path.name.lower(),
                )
                if not dir_images:
                    print(f"No images found in directory: {image_path}")
                expanded.extend(dir_images)
            elif image_path.exists():
                expanded.append(image_path)
            else:
                raise FileNotFoundError(f"Input image does not exist: {image_path}")
        return expanded

    @staticmethod
    def _saved_checkpoint_config(path: Path) -> ModelConfig | None:
        if not path.is_dir():
            return None
        config_path = path / "transformer" / "config.json"
        if config_path.is_file():
            try:
                config_data = json.loads(config_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                config_data = None
            if isinstance(config_data, dict) and config_data.get("flash_layout") is not None:
                return ModelConfig.kandinsky_imagesr_2_0_flash()

        index_path = path / "transformer" / "model.safetensors.index.json"
        if index_path.is_file():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            weight_map = index.get("weight_map") if isinstance(index, dict) else None
            if isinstance(weight_map, dict) and "bridge.weight" in weight_map:
                return ModelConfig.kandinsky_imagesr_2_0_flash()
        return None


@GracefulShutdown.cli_entrypoint
def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        KandinskyImageSRCommand.validate(args)
        image_paths = KandinskyImageSRCommand.expand_image_paths(args.image_path)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    CommandLineParser.warn_ignored_options(IGNORED_OPTIONS)

    if not image_paths:
        print("No images to upscale.")
        return

    model = KandinskyImageSRCommand.load(args)

    run_args = copy.copy(args)
    run_args.image_path = image_paths
    run_args.stepwise_image_output_dir = None
    if len(image_paths) > 1 and "{image_name}" not in run_args.output:
        output_path = Path(run_args.output)
        run_args.output = str(output_path.with_stem(output_path.stem + "_{image_name}"))

    memory_saver = CallbackManager.register_callbacks(
        args=run_args,
        model=model,
        latent_creator=KandinskyImageSRCommand.latent_creator,
    )

    try:
        for image_path in image_paths:
            ShutdownState.raise_if_requested()  # A stop during the last image's save ends here.
            result = KandinskyImageSRCommand.generate(model, run_args, image_path=image_path)
            result.save(
                run_args.output.format(seed=0, image_name=image_path.stem),
                export_json_metadata=run_args.metadata,
            )
    except StopImageGenerationException as exc:
        print(exc)
    finally:
        if memory_saver:
            print(memory_saver.memory_stats())


if __name__ == "__main__":
    main()

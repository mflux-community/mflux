import gc
from argparse import Namespace
from pathlib import Path

import mlx.core as mx

from mflux.callbacks.callback_manager import CallbackManager
from mflux.cli.parser.parsers import CommandLineParser
from mflux.models.common.resolution.actions import PathAction
from mflux.models.common.resolution.path_resolution import PathResolution
from mflux.models.ideogram4_6.magic_prompt import Ideogram46MagicPrompt, Ideogram46MagicPromptText
from mflux.utils.image_util import ImageUtil


class Ideogram46MagicPromptOption:
    # --magic-prompt for both Ideogram 4.6 commands: one rewrite per run, before the image model loads, so the
    # two models are never in memory together.

    @staticmethod
    def add_argument(parser: CommandLineParser) -> None:
        parser.add_argument(
            "--magic-prompt",
            action="store_true",
            help="Rewrite the prompt into the JSON caption the model was trained on, with Ideogram's magic prompt "
            "LoRA on Qwen3-VL-8B. It runs once, before the image model loads, and every seed uses its caption. "
            "It reads text_encoder/ and magic_prompt_lora/ of the original repository, also when the image "
            "model comes from a saved checkpoint.",
        )

    @staticmethod
    def rewrite(
        args: Namespace,
        prompt: str,
        width: int | None = None,
        height: int | None = None,
        image_paths: list[Path] | None = None,
    ) -> str | None:
        # The caption for this run, or None without --magic-prompt.
        if not getattr(args, "magic_prompt", False):
            return None
        # The rewrite reads the original repository whatever --model names, so a path the image model cannot
        # load would only fail after it. PathResolution's own rule decides, with its own message.
        model_path = args.model_path
        if model_path is not None and not Path(model_path).expanduser().exists():
            if not PathResolution._is_hf_format(model_path):
                PathResolution._execute(PathAction.ERROR, model_path, [], None)
        # --mlx-cache-limit-gb is otherwise applied when the image model's callbacks are registered.
        cache_limit = CallbackManager._resolve_cache_limit_bytes(getattr(args, "mlx_cache_limit_gb", None))
        if cache_limit is not None:
            mx.set_cache_limit(cache_limit)
        references = [ImageUtil.load_image(path).convert("RGB") for path in image_paths or []]
        aspect_ratio = "1:1" if references else Ideogram46MagicPromptText.aspect_ratio(width, height)
        magic_prompt = Ideogram46MagicPrompt(model_path=args.model_path, quantize=args.quantize)
        expansion = magic_prompt.expand(
            prompt, aspect_ratio=aspect_ratio, reference_images=references, seed=args.seed[0]
        )
        del magic_prompt
        gc.collect()
        mx.clear_cache()
        print(f"Magic prompt: {expansion.caption}")
        if expansion.missing:
            print(
                f"⚠️  The magic prompt's caption has no {', '.join(expansion.missing)}. "
                "The image model was trained on captions that have them, so the image may not follow the prompt."
            )
        return expansion.caption

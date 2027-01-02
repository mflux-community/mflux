import logging
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten

from mflux.models.common.ssd_stream.streamer import Streamer

logger = logging.getLogger(__name__)


class SSDStream:
    SAVE_ERROR = "A model loaded with ssd_stream=True cannot be saved. Load it without --ssd-stream."

    @staticmethod
    def validate(
        quantize: int | None,
        lora_paths: list[str] | None,
        bake_lora: bool,
        compute_precision: mx.Dtype | None = None,
        *,
        allow_compute_precision: bool = True,
        allow_upstream: bool = True,
        model_path: str | None = None,
        model_config: Any = None,
    ) -> None:
        # Each would load, and then give a wrong image without a message. Stop before any weight is read.
        if quantize is not None:
            raise ValueError(
                "--ssd-stream cannot be combined with -q/--quantize: the streamer installs the saved weights over the "
                "layers, and layers that -q has quantized need packed weights. Stream a model that is already "
                "quantized (a pre-quantized repo, or a copy saved with `mflux-save -q N`) and do not pass -q."
            )
        if not allow_upstream:
            if model_path is None:
                from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution

                if PrequantizedResolution._cli_request == PrequantizedResolution.UPSTREAM:
                    raise ValueError(
                        "--ssd-stream cannot be combined with -q none: the upstream checkpoint's saved layer names do not "
                        "match this model's streamed layout. Pass an `mflux-save` folder or a `mflux-community` repo "
                        "without -q none."
                    )
                if (
                    model_config is not None
                    and model_config.base_model is not None
                    and model_config.model_name == model_config.base_model
                ):
                    raise ValueError(SSDStream._upstream_error(model_config.base_model))
            elif model_config is not None:
                upstream_repo = model_config.base_model or model_config.model_name
                if model_path == upstream_repo:
                    raise ValueError(SSDStream._upstream_error(upstream_repo))
        if lora_paths and bake_lora:
            raise ValueError(
                "--ssd-stream cannot be combined with --bake-lora: the streamer installs the saved weights over the "
                "layers, which would drop the baked LoRA. Keep the LoRA as runtime layers (--no-bake-lora, or "
                "bake_lora=False): they stay in memory and the base weights are streamed."
            )
        if not allow_compute_precision and compute_precision is not None:
            raise ValueError(
                "--ssd-stream cannot be combined with --compute-precision: the cast is applied to the layers at load, "
                "and the streamer then installs the saved weights uncast."
            )

    @staticmethod
    def weights_root(
        model_config: Any,
        model_path: str | None,
        quantize: int | None,
        *,
        has_loras: bool,
        bake_lora: bool,
        definition: Any,
        ssd_stream: bool,
        download_patterns: list[str] | None = None,
    ) -> str:
        from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution

        layout = (
            PrequantizedResolution.layout(definition, download_patterns)
            if download_patterns is not None
            else PrequantizedResolution.layout(definition)
        )
        if not ssd_stream:
            return PrequantizedResolution.weights_root(
                model_config,
                model_path,
                quantize,
                has_loras=has_loras,
                bake_lora=bake_lora,
                **layout,
            )
        if model_path is None and PrequantizedResolution._cli_request == PrequantizedResolution.UPSTREAM:
            raise ValueError(
                "--ssd-stream cannot be combined with -q none: the upstream checkpoint's saved layer names do not "
                "match this model's streamed layout. Pass an `mflux-save` folder or a `mflux-community` repo "
                "without -q none."
            )
        if (
            model_path is None
            and PrequantizedResolution._cli_request is None
            and PrequantizedResolution._enabled
            and model_config.base_model is None
            and model_config.mflux_repo_stem is not None
            and PrequantizedResolution.level_name(PrequantizedResolution.BF16_LEVEL)
            not in model_config.mflux_repo_missing
        ):
            # Python API with model_path=None: use the published mflux-community bf16 repo whose layer names match.
            path = PrequantizedResolution.repo_id(model_config.mflux_repo_stem, PrequantizedResolution.BF16_LEVEL)
            reason, explains = "ssd-stream bf16", False
        else:
            # Omit upstream_patterns so Rule 6 never redirects a streamed run onto a cached upstream checkpoint.
            path, reason, explains = PrequantizedResolution._resolve(
                model_config,
                model_path,
                quantize,
                has_loras=has_loras,
                bake_lora=bake_lora,
                upstream_patterns=None,
                saved_subdirs=layout["saved_subdirs"],
            )
            upstream_repo = model_config.base_model or model_config.model_name
            if path == upstream_repo:
                raise ValueError(SSDStream._upstream_error(upstream_repo))
        redirected = model_path is None and path != model_config.model_name
        if redirected or explains:
            logger.info(f"Weights: {path} ({reason})")
        else:
            logger.debug(f"Weights: {path} ({reason})")
        from mflux.utils.generated_image import GeneratedImage

        GeneratedImage.weights_repo = path if redirected else None
        return path

    @staticmethod
    def resolve_root(path: str, definition: Any, *, download_patterns: list[str] | None = None) -> Path:
        from mflux.models.common.resolution.path_resolution import PathResolution
        from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution

        layout = (
            PrequantizedResolution.layout(definition, download_patterns)
            if download_patterns is not None
            else PrequantizedResolution.layout(definition)
        )
        root = PathResolution.resolve(
            path=path, patterns=layout["upstream_patterns"], saved_subdirs=layout["saved_subdirs"]
        )
        if root is None:
            raise ValueError(f"--ssd-stream could not resolve a local checkpoint directory for {path!r}.")
        return root

    @staticmethod
    def wrap_component(
        root: Path,
        subdir: str,
        groups: list[tuple[list[nn.Module], str | tuple[str, ...]]],
        *,
        cycle: bool,
        methods: tuple[str, ...] = (),
    ) -> Streamer:
        # Wraps one or more layer lists from the same component directory in execution order under one Streamer.
        component_dir = root / subdir
        weight_map = Streamer.weight_map(component_dir)
        for modules, prefix in groups:
            SSDStream._validate_component_keys(modules, weight_map, prefix, component_dir)
        streamer = Streamer(cycle=cycle)
        for modules, prefix in groups:
            streamer.wrap(modules, component_dir, prefix, methods=methods)
        return streamer

    @staticmethod
    def ensure_savable(model: Any) -> None:
        if getattr(model, "ssd_stream", False):
            # The streamed layers are placeholders between calls, so a save would write a checkpoint without them.
            raise ValueError(SSDStream.SAVE_ERROR)

    @staticmethod
    def conditional_option(extra_excluded: str | None = None) -> dict[str, dict[str, str]]:
        excluded = (
            f"-q 3-8, -q none (on built-in models), {extra_excluded} or --bake-lora with a LoRA"
            if extra_excluded
            else "-q 3-8, -q none (on built-in models) or --bake-lora with a LoRA"
        )
        return {
            "--ssd-stream": {
                "condition": f"a checkpoint whose saved layer names match the model (an mflux-save folder or a mflux-community repo), without {excluded}",
                "reason": "the other combinations exit with an error before a weight is read (-q bf16 / -q 16 selects the mflux-community bf16 repo on built-in models). With --ssd-stream a LoRA stays a runtime layer unless --bake-lora is given.",
            }
        }

    @staticmethod
    def _validate_component_keys(
        modules: list[nn.Module],
        weight_map: dict[str, str],
        prefix: str | tuple[str, ...],
        component_dir: Path,
    ) -> None:
        if not modules:
            return
        chosen = Streamer._prefix_in(weight_map, prefix)
        block_prefix = f"{chosen}0."
        saved_suffixes = [key[len(block_prefix) :] for key in weight_map if key.startswith(block_prefix)]
        if not saved_suffixes:
            raise ValueError(
                f"--ssd-stream found no saved layer starting with {block_prefix!r} in {component_dir}. "
                "Use an `mflux-save` folder or a `mflux-community` repo whose saved layer names match the model."
            )
        module_names = {name for name, _ in tree_flatten(modules[0].parameters())}
        mapped_names: set[str] = set()
        unmatched_saved: list[str] = []
        for suffix in saved_suffixes:
            mapped = SSDStream._resolve_module_key(suffix, module_names)
            if mapped is None:
                unmatched_saved.append(suffix)
            else:
                mapped_names.add(mapped)
        missing_base = sorted(
            name for name in module_names - mapped_names if not SSDStream._is_runtime_only_param(name)
        )
        if unmatched_saved or missing_base:
            detail = []
            if unmatched_saved:
                detail.append(f"unmatched saved keys (e.g. {sorted(unmatched_saved)[:3]})")
            if missing_base:
                detail.append(f"missing model keys (e.g. {missing_base[:3]})")
            raise ValueError(
                f"--ssd-stream requires checkpoints in the mflux layout, but {component_dir} does not match "
                f"this model's layer names ({'; '.join(detail)}). Use an `mflux-save` folder or a "
                "`mflux-community` repo."
            )

    @staticmethod
    def _resolve_module_key(suffix: str, module_names: set[str]) -> str | None:
        if suffix in module_names:
            return suffix
        if "." in suffix:
            parent, leaf = suffix.rsplit(".", 1)
            for child in ("linear", "base_linear"):
                candidate = f"{parent}.{child}.{leaf}"
                if candidate in module_names:
                    return candidate
        return None

    @staticmethod
    def _is_runtime_only_param(name: str) -> bool:
        parts = name.split(".")
        return parts[-1] in ("lora_A", "lora_B", "lokr_w1", "lokr_w2", "dora_scale", "inv_freq") or "loras" in parts

    @staticmethod
    def _upstream_error(upstream_repo: str) -> str:
        return (
            f"--ssd-stream needs weights in the mflux layout (an `mflux-save` folder or a `mflux-community` repo), "
            f"not the upstream checkpoint {upstream_repo!r}. Pass `model_path` (or `--model`) pointing "
            "to an `mflux-save` folder or a `mflux-community` repo."
        )

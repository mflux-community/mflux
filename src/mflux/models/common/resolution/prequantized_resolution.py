import contextlib
import logging
import sys
from collections.abc import Iterator

from mflux.cli.defaults.defaults import QUANTIZE_CHOICES
from mflux.models.common.resolution.path_resolution import PathResolution
from mflux.models.common.weights.loading.weight_definition import ComponentDefinition

logger = logging.getLogger(__name__)


class PrequantizedResolution:
    # A built-in model loads mflux-community/<stem>-mflux-<level> instead of downloading the upstream bf16 weights and
    # quantizing them on every run (#938, d#794). -q N picks the level; on the command line, no -q picks it from the
    # Mac's memory. The Python API without quantize keeps the upstream weights.
    ORG = "mflux-community"
    _enabled = True

    # What the command line asked for when -q is not a bit width. The CLI parser sets it; None is the Python API.
    AUTO = "auto"  # no -q
    UPSTREAM = "upstream"  # -q none / off / 0
    BF16 = "bf16"  # -q 16 / bf16
    _cli_request: str | None = None

    # 16 is the unquantized bf16 repo. Every level the org publishes, smallest first.
    BF16_LEVEL = 16
    LEVELS = (3, 4, 5, 6, 8, 16)
    # Total memory below this many GB -> level (d#794). 64 GB or more -> bf16.
    TIERS = ((16, 3), (24, 4), (36, 6), (64, 8))

    # Why a run on a model with a repo keeps the upstream weights; weights_root logs these at info
    _BAKED = "LoRAs bake into the bf16 weights before quantizing"
    _MISSING = "{stem} has no {level} repo"
    _UPSTREAM_CACHED = "upstream already cached"

    @staticmethod
    def weights_root(
        model_config,
        model_path: str | None,
        quantize: int | None,
        has_loras: bool = False,
        bake_lora: bool = True,
        upstream_patterns: list[str] | None = None,
        saved_subdirs: list[str] | None = None,
    ) -> str:
        # upstream_patterns and saved_subdirs are what the loader reads: the download patterns of the upstream repo
        # and the component subdirs of an mflux-save. Without them the cache is not checked (rule 6 does not fire).
        root, reason, explains = PrequantizedResolution._resolve(
            model_config, model_path, quantize, has_loras, bake_lora, upstream_patterns, saved_subdirs
        )
        redirected = model_path is None and root != model_config.model_name
        if redirected or explains:
            logger.info(f"Weights: {root} ({reason})")
        else:
            logger.debug(f"Weights: {root} ({reason})")
        # The sidecar records the repo the weights came from; model_path stays the command line (#705)
        from mflux.utils.generated_image import GeneratedImage

        GeneratedImage.weights_repo = root if redirected else None
        return root

    @staticmethod
    def layout(definition, upstream_patterns: list[str] | None = None) -> dict[str, list[str]]:
        # The weights_root keyword arguments for a weight definition loaded by WeightLoader.load.
        if upstream_patterns is None:
            upstream_patterns = definition.get_download_patterns()
        saved_subdirs = list(ComponentDefinition.save_subdirs(definition.get_components()).values())
        return {"upstream_patterns": upstream_patterns, "saved_subdirs": saved_subdirs}

    @staticmethod
    def resolve(
        model_config,
        model_path: str | None,
        quantize: int | None,
        has_loras: bool = False,
        bake_lora: bool = True,
        upstream_patterns: list[str] | None = None,
        saved_subdirs: list[str] | None = None,
    ) -> tuple[str, str]:
        root, reason, _ = PrequantizedResolution._resolve(
            model_config, model_path, quantize, has_loras, bake_lora, upstream_patterns, saved_subdirs
        )
        return root, reason

    @staticmethod
    def from_cli(value: int | str | None) -> int | None:
        # The parsed -q value -> the bit width the model gets. Records what a missing or non-numeric -q asked for.
        if value is None:
            PrequantizedResolution._cli_request = PrequantizedResolution.AUTO
            return None
        if isinstance(value, str):
            PrequantizedResolution._cli_request = value
            return None
        PrequantizedResolution._cli_request = None
        return value

    @staticmethod
    def auto_level(model_config, memory_bytes: int) -> tuple[int, str]:
        # The memory tier, capped by the model's max_auto_q ({memory GB: highest level}, the smallest key at or
        # above this Mac's memory applies).
        gb = round(memory_bytes / 2**30)
        level = next((tier for limit, tier in PrequantizedResolution.TIERS if gb < limit), PrequantizedResolution.BF16_LEVEL)  # fmt: off
        reason = f"auto: {gb} GB"
        for limit, cap in sorted((model_config.max_auto_q or {}).items()):
            if gb <= limit:
                if cap < level:
                    level = cap
                    reason += f", {PrequantizedResolution.level_name(cap)} for this model"
                break
        return level, reason

    @staticmethod
    def nearest_level(model_config, level: int) -> int | None:
        # The auto path only: the highest published level at or below the tier, else the lowest one above it
        published = [
            candidate
            for candidate in PrequantizedResolution.LEVELS
            if PrequantizedResolution.level_name(candidate) not in model_config.mflux_repo_missing
        ]
        below = [candidate for candidate in published if candidate <= level]
        if below:
            return max(below)
        return min(published, default=None)

    @staticmethod
    def picked_bits(
        model_config,
        model_path: str | None,
        quantize: int | None,
        has_loras: bool = False,
        bake_lora: bool = True,
        upstream_patterns: list[str] | None = None,
        saved_subdirs: list[str] | None = None,
    ) -> int | None:
        # The bit width the model will load at, for a helper model loaded beside it (FIBO 2's prompt expander):
        # -q N as given, else the level of the pre-quantized repo the resolution picks, None for bf16 or upstream.
        if quantize is not None:
            return quantize
        root, _, _ = PrequantizedResolution._resolve(
            model_config, model_path, None, has_loras, bake_lora, upstream_patterns, saved_subdirs, quiet=True
        )
        stem = model_config.mflux_repo_stem
        prefix = f"{PrequantizedResolution.ORG}/{stem}-mflux-q"
        if stem is None or model_path is not None or not root.startswith(prefix):
            return None
        return int(root[len(prefix) :])

    @staticmethod
    def level_name(level: int) -> str:
        return "bf16" if level == PrequantizedResolution.BF16_LEVEL else f"q{level}"

    @staticmethod
    def repo_id(stem: str, quantize: int) -> str:
        return f"{PrequantizedResolution.ORG}/{stem}-mflux-{PrequantizedResolution.level_name(quantize)}"

    @staticmethod
    @contextlib.contextmanager
    def disabled() -> Iterator[None]:
        # mflux-train and mflux-save keep the upstream weights in this release
        previous = PrequantizedResolution._enabled
        PrequantizedResolution._enabled = False
        try:
            yield
        finally:
            PrequantizedResolution._enabled = previous

    @staticmethod
    def _resolve(
        model_config,
        model_path: str | None,
        quantize: int | None,
        has_loras: bool,
        bake_lora: bool,
        upstream_patterns: list[str] | None,
        saved_subdirs: list[str] | None,
        quiet: bool = False,
    ) -> tuple[str, str, bool]:
        # (root, reason, whether the reason explains an upstream load at info level). First match wins.
        upstream = model_config.model_name
        if model_path:
            return model_path, "path given", False
        if model_config.base_model is not None:
            # A config inferred from a third-party name carries its base's fields, the stem too
            return upstream, "third-party model", False
        request = PrequantizedResolution._cli_request if quantize is None else None
        if request is None and quantize is None:
            return upstream, "no -q", False
        if request == PrequantizedResolution.UPSTREAM:
            return upstream, "-q none", True
        if not PrequantizedResolution._enabled:
            return upstream, "pre-quantized repos off for this command", False
        stem = model_config.mflux_repo_stem
        if stem is None:
            return upstream, "no pre-quantized repo for this model", False

        auto = request == PrequantizedResolution.AUTO
        if auto:
            memory = PrequantizedResolution._memory_bytes()
            if memory is None:
                return upstream, "auto: memory size unknown", True
            level, reason = PrequantizedResolution.auto_level(model_config, memory)
        elif request == PrequantizedResolution.BF16:
            level, reason = PrequantizedResolution.BF16_LEVEL, "-q bf16"
        else:
            assert quantize is not None
            level, reason = quantize, f"-q {quantize}"

        if has_loras and bake_lora and level != PrequantizedResolution.BF16_LEVEL:
            # A baked LoRA is folded into the bf16 weights before quantizing; a stored quantization has none to fold into
            return upstream, PrequantizedResolution._BAKED, True
        name = PrequantizedResolution.level_name(level)
        # The org publishes the CLI levels only; the Python API also takes other bit widths, quantized on the fly
        # (16 from the API too: it would be passed on as a 16-bit quantization)
        published = name not in model_config.mflux_repo_missing and (
            quantize in QUANTIZE_CHOICES if quantize is not None else level in PrequantizedResolution.LEVELS
        )
        if not published and auto:
            # Explicit -q N is honored exactly (PR 1); only the picked level moves to a published one
            nearest = PrequantizedResolution.nearest_level(model_config, level)
            if nearest is not None:
                reason += f", {name} not published, {PrequantizedResolution.level_name(nearest)}"
                level, published = nearest, True
        if not published:
            return upstream, PrequantizedResolution._MISSING.format(stem=stem, level=name), True

        repo = PrequantizedResolution.repo_id(stem, level)
        upstream_cached = PrequantizedResolution._upstream_cached(upstream, upstream_patterns)
        if upstream_cached and not PrequantizedResolution._repo_cached(repo, saved_subdirs):
            # Someone who already has the upstream weights does not download a second copy (anthonywu, d#794)
            if not quiet:
                print(
                    f"ℹ️  {repo} is a smaller download of this model; the cached upstream weights are used.",
                    file=sys.stderr,
                )
            return upstream, PrequantizedResolution._UPSTREAM_CACHED, True
        return repo, reason, False

    @staticmethod
    def _memory_bytes() -> int | None:
        # Total memory of the device, as d#794 proposes; None when MLX cannot tell
        try:
            import mlx.core as mx

            return int(mx.device_info()["memory_size"])
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            return None

    @staticmethod
    def _upstream_cached(repo_id: str, patterns: list[str] | None) -> bool:
        # Cache only, no network, with the patterns the loader downloads: a partial snapshot (only vae/, or another
        # Anima variant's file) is not the model. Without patterns nothing can be said, so it counts as not cached.
        if not patterns:
            return False
        return PathResolution._find_complete_cached_snapshot(repo_id, patterns) is not None

    @staticmethod
    def _repo_cached(repo_id: str, saved_subdirs: list[str] | None) -> bool:
        # The pre-quantized repos are mflux-save uploads: shards and index in every component subdir.
        return PathResolution._find_complete_saved_snapshot(repo_id, saved_subdirs or []) is not None

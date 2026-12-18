import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
from mflux.models.common.lora.layer.linear_lokr_layer import LoKrLinear
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.lora.mapping.lokr_factors import is_lokr_adapter, rebuild_lokr_factors
from mflux.models.common.lora.mapping.lora_mapping import LoRATarget
from mflux.models.common.lora.mapping.lora_saver import LoRASaver
from mflux.models.common.lora.mapping.peft_lora_metadata import PeftLoRAMetadata
from mflux.models.common.resolution.lora_resolution import LoraResolution

logger = logging.getLogger(__name__)


@dataclass
class PatternMatch:
    source_pattern: str
    target_path: str
    matrix_name: str
    transpose: bool
    transform: Callable[[mx.array], mx.array] | None = None


class LoRALoader:
    # Under this share of the update kept (LoRASaver._add_overlap), the bake says how to keep all of it.
    BAKE_WARNING_SHARE = 0.9

    @staticmethod
    def load_and_apply_lora(
        lora_mapping: list[LoRATarget],
        transformer: nn.Module,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
        role: str | None = None,
        bake_lora: bool = True,
        dense_weights: dict | None = None,
    ) -> tuple[list[str], list[float]]:
        resolved_paths = LoraResolution.resolve_paths(lora_paths)
        if not resolved_paths:
            return resolved_paths, []

        resolved_scales = LoraResolution.resolve_scales(lora_scales, len(resolved_paths))
        if len(resolved_scales) != len(resolved_paths):
            raise ValueError(
                f"Number of LoRA scales ({len(resolved_scales)}) must match number of LoRA files ({len(resolved_paths)})"
            )

        print(f"📦 Loading {len(resolved_paths)} LoRA file(s)...")

        # Direct deltas from every file are held back until all files have loaded, so a
        # later file failing cannot leave an earlier file's deltas in the base weights.
        direct_deltas: list[tuple[str, dict, float]] = []
        for lora_file, scale in zip(resolved_paths, resolved_scales):
            LoRALoader._apply_single_lora(
                transformer,
                lora_file,
                scale,
                lora_mapping,
                role=role,
                bake_lora=bake_lora,
                direct_deltas=direct_deltas,
            )
        for target_path, lora_data, scale in direct_deltas:
            LoRALoader._apply_direct_deltas(transformer, target_path, lora_data, scale)

        print("✅ All LoRA weights applied successfully")

        if bake_lora:
            print("Baking LoRA weights into the base model for faster inference...")
            kept: list[float] = []
            LoRASaver.bake_and_strip_lora(transformer, dense_weights=dense_weights, kept=kept)
            mx.eval(transformer.parameters())
            print("✅ LoRA weights baked successfully")
            if kept and kept[0] < LoRALoader.BAKE_WARNING_SHARE:
                print(
                    f"⚠️  The baked weights hold {kept[0]:.0%} of the LoRA update; the rest is smaller than "
                    "their rounding step. Pass --no-bake-lora (bake_lora=False) to apply all of it."
                )

        return resolved_paths, resolved_scales

    @staticmethod
    def reject_dora(weights: dict) -> None:
        for key in weights:
            if key.endswith(".dora_scale"):
                layer = key.removesuffix(".dora_scale")
            elif "lora_magnitude_vector" in key.split("."):
                layer = key.split(".lora_magnitude_vector", 1)[0]
            else:
                continue
            if any(
                name == f"{layer}.{matrix}" or name.startswith(f"{layer}.{matrix}.")
                for name in weights
                for matrix in ("lora_A", "lora_B", "lora_down", "lora_up", "lora.down", "lora.up")
            ):
                raise ValueError(f"DoRA with LoRA matrices is not supported: {key}")

    @staticmethod
    def reject_peft_dora(weights: dict) -> None:
        # DoRA in the LyCORIS/ComfyUI spelling (a .dora_scale next to the LoRA matrices) is
        # applied. PEFT's lora_magnitude_vector is not mapped by any model yet, and dropping it
        # would load the adapter without its magnitudes.
        for key in weights:
            if "lora_magnitude_vector" in key.split("."):
                raise ValueError(f"DoRA in the PEFT layout (lora_magnitude_vector) is not supported: {key}")

    @staticmethod
    def _apply_single_lora(
        transformer: nn.Module,
        lora_file: str,
        scale: float,
        lora_mapping: list[LoRATarget],
        *,
        role: str | None,
        bake_lora: bool = True,
        direct_deltas: list[tuple[str, dict, float]] | None = None,
    ) -> None:
        # An unreadable file is fatal rather than skipped: the run would otherwise report
        # success and generate from the untouched base model.
        if not Path(lora_file).exists():
            raise FileNotFoundError(f"LoRA file not found: {lora_file}")

        print(f"🔧 Applying LoRA: {Path(lora_file).name} (scale={scale})")

        try:
            loaded, metadata = mx.load(lora_file, return_metadata=True)
            weights = dict(loaded.items())
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            raise ValueError(f"Failed to load LoRA file {lora_file}: {e}") from e

        LoRALoader.reject_peft_dora(weights)

        # Build pattern mappings from LoRATargets
        pattern_mappings = LoRALoader._build_pattern_mappings(lora_mapping)

        # Apply LoRA using the mappings (allows multiple targets per source)
        applied_count, matched_keys, failed_targets = LoRALoader._apply_lora_with_mapping(
            transformer,
            weights,
            scale,
            pattern_mappings,
            role=role,
            bake_lora=bake_lora,
            direct_deltas=direct_deltas,
            adapter_configs=PeftLoRAMetadata.configs(metadata),
        )

        if failed_targets:
            # Half applied is neither the base model nor the adapter. Raised before the
            # summary below, which would otherwise print a green check first.
            shown = ", ".join(failed_targets[:5])
            more = f" and {len(failed_targets) - 5} more" if len(failed_targets) > 5 else ""
            raise ValueError(
                f"{len(failed_targets)} of the {len(failed_targets) + applied_count} layers named by "
                f"{Path(lora_file).name} could not be applied ({shown}{more}); each reason is printed "
                f"above. The adapter and this model do not match."
            )

        # Report results
        total_keys = len(weights)
        unmatched_keys = set(weights.keys()) - matched_keys

        # A magnitude left behind while its layer's matrices loaded would apply that layer as a
        # plain LoRA, which is not the adapter. Layers this model lacks altogether stay a warning.
        lost_magnitudes = sorted(
            key
            for key in unmatched_keys
            if key.endswith(".dora_scale")
            and any(matched.startswith(key.removesuffix("dora_scale")) for matched in matched_keys)
        )
        if lost_magnitudes:
            raise ValueError(
                f"{len(lost_magnitudes)} DoRA magnitudes in {Path(lora_file).name} match no layer of this "
                f"model (first: {lost_magnitudes[0]}); loading without them would change the adapter."
            )

        if applied_count:
            print(f"   ✅ Applied to {applied_count} layers ({len(matched_keys)}/{total_keys} keys matched)")

        if unmatched_keys:
            print(f"   ⚠️  {len(unmatched_keys)} unmatched keys in LoRA file:")
            for key in sorted(unmatched_keys)[:5]:
                print(f"      - {key}")
            if len(unmatched_keys) > 5:
                print(f"      ... and {len(unmatched_keys) - 5} more")

        if applied_count == 0:
            # A LoRA that applies to nothing must not silently generate base-model output,
            # and the one case where the user has no idea what went wrong must not be the
            # one case that says nothing: show how the file's keys end against what the
            # mapping understands, so a naming-format mismatch reads as one.
            seen_endings = sorted({".".join(k.split(".")[-2:]) for k in weights})[:8]
            raise ValueError(
                f"No LoRA layers were applied from {Path(lora_file).name}. "
                f"Key endings seen in the file: {seen_endings}. This model's mapping expects "
                f"endings like lora_A/lora_B, lora_up/lora_down or lora.up/lora.down (with or "
                f"without a trailing .weight) under its module paths."
            )

    @staticmethod
    def _build_pattern_mappings(targets: list[LoRATarget]) -> list[PatternMatch]:
        mappings = []

        for target in targets:
            for name, patterns in (
                ("diff", target.possible_diff_patterns),
                ("diff_b", target.possible_diff_b_patterns),
            ):
                mappings.extend(PatternMatch(pattern, target.model_path, name, False) for pattern in patterns)

            # Add up weight patterns (lora_B)
            mappings.extend(
                PatternMatch(
                    source_pattern=pattern,
                    target_path=target.model_path,
                    matrix_name="lora_B",
                    transpose=True,
                    transform=target.up_transform,
                )
                for pattern in target.possible_up_patterns
            )

            # DoRA magnitudes sit next to lora_B and share its output rows, so a fused
            # target splits them with lora_B's transform. The explicit patterns are added
            # with the LoKr ones below and take the same transform.
            explicit = set(target.possible_dora_scale_patterns)
            mappings.extend(
                PatternMatch(
                    source_pattern=dora_pattern,
                    target_path=target.model_path,
                    matrix_name="dora_scale",
                    transpose=False,
                    transform=LoRALoader._magnitude_transform(target.up_transform),
                )
                for dora_pattern in LoRALoader._dora_patterns_beside(target.possible_up_patterns)
                if dora_pattern not in explicit
            )

            # Add down weight patterns (lora_A)
            mappings.extend(
                PatternMatch(
                    source_pattern=pattern,
                    target_path=target.model_path,
                    matrix_name="lora_A",
                    transpose=True,
                    transform=target.down_transform,
                )
                for pattern in target.possible_down_patterns
            )

            # Add alpha patterns (no transpose, no transform)
            mappings.extend(
                PatternMatch(
                    source_pattern=pattern,
                    target_path=target.model_path,
                    matrix_name="alpha",
                    transpose=False,
                    transform=None,
                )
                for pattern in target.possible_alpha_patterns
            )

            mappings.extend(
                LoRALoader._lokr_factor_pattern_matches(
                    target.possible_lokr_w1_patterns,
                    target.model_path,
                    full_name="lokr_w1",
                    factor_names=("lokr_w1_a", "lokr_w1_b"),
                    transform=target.lokr_w1_transform,
                )
            )

            mappings.extend(
                LoRALoader._lokr_factor_pattern_matches(
                    target.possible_lokr_w2_patterns,
                    target.model_path,
                    full_name="lokr_w2",
                    factor_names=("lokr_w2_a", "lokr_w2_b"),
                    transform=target.lokr_w2_transform,
                    extra_factor_suffix="lokr_t2",
                )
            )

            mappings.extend(
                PatternMatch(
                    source_pattern=pattern,
                    target_path=target.model_path,
                    matrix_name="dora_scale",
                    transpose=False,
                    transform=LoRALoader._magnitude_transform(target.up_transform),
                )
                for pattern in target.possible_dora_scale_patterns
            )

        return mappings

    @staticmethod
    def _magnitude_transform(
        up_transform: Callable[[mx.array], mx.array] | None,
    ) -> Callable[[mx.array], mx.array]:
        # A magnitude is stored as (out, 1) or (out,); as a column it splits like lora_B's rows.
        def transform(magnitude: mx.array) -> mx.array:
            column = magnitude.reshape((-1, 1)) if magnitude.ndim == 1 else magnitude
            return column if up_transform is None else up_transform(column)

        return transform

    @staticmethod
    def _dora_patterns_beside(up_patterns: list[str]) -> list[str]:
        patterns: list[str] = []
        for pattern in up_patterns:
            for suffix in (
                ".lora_B.default.weight",
                ".lora_up.default.weight",
                ".lora_B.weight",
                ".lora_up.weight",
                ".lora.up.weight",
                ".lora_B",
                ".lora_up",
            ):
                if pattern.endswith(suffix):
                    dora_pattern = f"{pattern[: -len(suffix)]}.dora_scale"
                    if dora_pattern not in patterns:
                        patterns.append(dora_pattern)
                    break
        return patterns

    @staticmethod
    def _lokr_factor_pattern_matches(
        patterns: list[str],
        target_path: str,
        *,
        full_name: str,
        factor_names: tuple[str, str],
        transform: Callable[[mx.array], mx.array] | None,
        extra_factor_suffix: str | None = None,
    ) -> list[PatternMatch]:
        matches: list[PatternMatch] = []
        full_suffix = f".{full_name}"

        for pattern in patterns:
            matches.append(
                PatternMatch(
                    source_pattern=pattern,
                    target_path=target_path,
                    matrix_name=full_name,
                    transpose=False,
                    transform=transform,
                )
            )

            if not pattern.endswith(full_suffix):
                continue

            base = pattern[: -len(full_suffix)]
            matches.extend(
                PatternMatch(
                    source_pattern=f"{base}.{factor_name}",
                    target_path=target_path,
                    matrix_name=factor_name,
                    transpose=False,
                    transform=transform,
                )
                for factor_name in factor_names
            )

            if extra_factor_suffix is not None:
                matches.append(
                    PatternMatch(
                        source_pattern=f"{base}.{extra_factor_suffix}",
                        target_path=target_path,
                        matrix_name=extra_factor_suffix,
                        transpose=False,
                        transform=transform,
                    )
                )

        return matches

    @staticmethod
    def _apply_lora_with_mapping(
        transformer: nn.Module,
        weights: dict,
        scale: float,
        pattern_mappings: list[PatternMatch],
        *,
        role: str | None,
        bake_lora: bool = True,
        direct_deltas: list[tuple[str, dict, float]] | None = None,
        adapter_configs: dict[str, dict] | None = None,
    ) -> tuple[int, set, list[str]]:
        applied_count = 0
        lora_data_by_target: dict[str, dict] = {}
        source_keys: dict[tuple[str, str], str] = {}
        matched_keys: set[str] = set()
        failed_targets: list[str] = []

        # For each weight key, find ALL matching patterns (not just first)
        # This allows multiple targets to use the same source (e.g., QKV split)
        for weight_key, weight_value in weights.items():
            for mapping in pattern_mappings:
                match_result = LoRALoader._match_pattern(weight_key, mapping.source_pattern)
                if match_result is None:
                    continue

                matched_keys.add(weight_key)
                block_idx = match_result

                # Resolve target path with block index if needed
                target_path = mapping.target_path
                if block_idx is not None and "{block}" in target_path:
                    target_path = target_path.format(block=block_idx)

                # Apply transform if specified
                transformed_value = weight_value
                if mapping.transform is not None:
                    transformed_value = mapping.transform(weight_value)

                # Apply transpose if needed
                if mapping.transpose:
                    transformed_value = transformed_value.T

                # Store for this target
                if target_path not in lora_data_by_target:
                    lora_data_by_target[target_path] = {}

                # Two different keys filling one slot would silently drop one of them
                # (e.g. a fused attention.qkv and a separate to_q in the same file).
                slot = (target_path, mapping.matrix_name)
                if source_keys.setdefault(slot, weight_key) != weight_key:
                    raise ValueError(
                        f"LoRA keys {source_keys[slot]} and {weight_key} both map to "
                        f"{target_path}.{mapping.matrix_name}"
                    )
                lora_data_by_target[target_path][mapping.matrix_name] = transformed_value

        if adapter_configs:
            LoRALoader._fill_alpha_from_metadata(lora_data_by_target, source_keys, adapter_configs)

        # Direct deltas change base weights in place, which neither stripping nor a failed
        # load can undo. Validate them all before touching the model, and write them only
        # once every LoRA target has applied.
        direct_targets = [path for path, data in lora_data_by_target.items() if "diff" in data or "diff_b" in data]
        if direct_targets and (not bake_lora or role is not None):
            raise ValueError("Direct .diff/.diff_b patches require bake_lora=True and no adapter role.")
        for target_path in list(direct_targets):
            if not LoRALoader._validate_direct_deltas(transformer, target_path, lora_data_by_target[target_path]):
                failed_targets.append(target_path)
                direct_targets.remove(target_path)

        # Apply LoRA to each target
        for target_path, lora_data in lora_data_by_target.items():
            if target_path in failed_targets:
                continue
            if lora_data.keys() <= {"diff", "diff_b"}:
                applied_count += 1
            elif LoRALoader._apply_adapter_to_target(transformer, target_path, lora_data, scale, role=role):
                applied_count += 1
            else:
                failed_targets.append(target_path)

        if not failed_targets:
            # A caller passing a list applies the deltas itself, once its whole load succeeds.
            for target_path in direct_targets:
                if direct_deltas is None:
                    LoRALoader._apply_direct_deltas(transformer, target_path, lora_data_by_target[target_path], scale)
                else:
                    direct_deltas.append((target_path, lora_data_by_target[target_path], scale))

        return applied_count, matched_keys, failed_targets

    @staticmethod
    def _fill_alpha_from_metadata(
        lora_data_by_target: dict[str, dict], source_keys: dict[tuple[str, str], str], adapter_configs: dict[str, dict]
    ) -> None:
        # A diffusers or PEFT file keeps lora_alpha in its metadata; a layer with its own .alpha tensor keeps that
        for target_path, lora_data in lora_data_by_target.items():
            if "alpha" in lora_data or "lora_A" not in lora_data or is_lokr_adapter(lora_data):
                continue
            rank = lora_data["lora_A"].shape[1]
            alpha = PeftLoRAMetadata.alpha(source_keys[(target_path, "lora_A")], adapter_configs, rank)
            if alpha is not None:
                lora_data["alpha"] = mx.array(alpha)

    @staticmethod
    def _direct_delta_module(transformer: nn.Module, target_path: str) -> nn.Module:
        module = LoRALoader._get_target_module(transformer, target_path)
        if isinstance(module, FusedLoRALinear):
            return module.base_linear
        if isinstance(module, (LoRALinear, LoKrLinear)):
            return module.linear
        return module

    @staticmethod
    def _validate_direct_deltas(transformer: nn.Module, target_path: str, lora_data: dict) -> bool:
        try:
            module = LoRALoader._direct_delta_module(transformer, target_path)
        except (AttributeError, IndexError, KeyError):
            print(f"❌ Could not find target path: {target_path}")
            return False
        for name, attribute in (("diff", "weight"), ("diff_b", "bias")):
            if name not in lora_data:
                continue
            base = getattr(module, attribute, None)
            if base is None:
                raise ValueError(f"Direct patch {name} at {target_path}: the module has no {attribute} to patch")
            if base.ndim != 1 or base.shape != lora_data[name].shape:
                raise ValueError(
                    f"Direct patch shape mismatch at {target_path}.{attribute}: expected an existing matching vector"
                )
        return True

    @staticmethod
    def _apply_direct_deltas(transformer: nn.Module, target_path: str, lora_data: dict, scale: float) -> None:
        module = LoRALoader._direct_delta_module(transformer, target_path)
        for name, attribute in (("diff", "weight"), ("diff_b", "bias")):
            if name not in lora_data:
                continue
            base = getattr(module, attribute)
            delta = lora_data[name]
            setattr(module, attribute, (base.astype(mx.float32) + scale * delta.astype(mx.float32)).astype(base.dtype))

    @staticmethod
    def _apply_adapter_to_target(
        transformer: nn.Module, target_path: str, lora_data: dict, scale: float, *, role: str | None
    ) -> bool:
        if is_lokr_adapter(lora_data):
            return LoRALoader._apply_lokr_matrices_to_target(transformer, target_path, lora_data, scale, role=role)

        return LoRALoader._apply_lora_matrices_to_target(transformer, target_path, lora_data, scale, role=role)

    @staticmethod
    def _match_pattern(weight_key: str, pattern: str) -> int | None:
        # ComfyUI-format adapters name the tensor itself "lora_B", not "lora_B.weight".
        # Accept the bare spelling for every ".weight" pattern here, centrally, so no
        # family mapping needs to spell both forms (only flux ever did, and only under
        # its transformer. prefix). Exact equality on the derived string cannot
        # over-match: both spellings of a pattern name the same target module.
        result = LoRALoader._match_pattern_exact(weight_key, pattern)
        if result is None and pattern.endswith(".weight"):
            result = LoRALoader._match_pattern_exact(weight_key, pattern[: -len(".weight")])
        return result

    @staticmethod
    def _match_pattern_exact(weight_key: str, pattern: str) -> int | None:
        if "{block}" in pattern:
            # Find all numbers in the weight key
            numbers_in_key = re.findall(r"\d+", weight_key)
            for num_str in numbers_in_key:
                test_block_idx = int(num_str)
                concrete_pattern = pattern.replace("{block}", str(test_block_idx))
                if weight_key == concrete_pattern:
                    return test_block_idx
            return None
        else:
            if weight_key == pattern:
                return 0  # Return 0 to indicate match (no block)
            return None

    @staticmethod
    def _apply_lora_matrices_to_target(
        transformer: nn.Module, target_path: str, lora_data: dict, scale: float, *, role: str | None
    ) -> bool:
        try:
            current_module = LoRALoader._get_target_module(transformer, target_path)
        except (AttributeError, IndexError, KeyError):
            print(f"❌ Could not find target path: {target_path}")
            return False

        # Check if we have the required matrices
        if "lora_A" not in lora_data or "lora_B" not in lora_data:
            print(f"❌ Missing required LoRA matrices for {target_path}")
            return False

        # Values are already transformed and transposed
        lora_A = lora_data["lora_A"]
        lora_B = lora_data["lora_B"]
        dora_scale = lora_data.get("dora_scale")
        if dora_scale is not None:
            if role == "train":
                raise ValueError(f"Resuming training from a DoRA adapter is not supported ({target_path})")
            # One magnitude per output row, stored as (out, 1) or (out,). A (1, in) magnitude is
            # per input column, which this layer does not apply; on a square layer its size alone
            # would pass for the per-row one.
            rows = dora_scale.shape[0] if dora_scale.ndim in (1, 2) else -1
            if rows != lora_B.shape[1] or dora_scale.size != rows:
                print(
                    f"❌ DoRA magnitude at {target_path} has shape {tuple(dora_scale.shape)}; "
                    f"expected one value per output row ({lora_B.shape[1]}, 1)"
                )
                return False

        # Handle alpha scaling
        alpha_scale = 1.0
        if "alpha" in lora_data:
            alpha_value = lora_data["alpha"]
            rank = lora_A.shape[1]
            alpha_scale = float(alpha_value) / rank

        # Calculate final scale - only use user scale, matching Diffusers approach
        effective_scale = scale
        # A LoRA loaded back to resume training keeps alpha / rank as the layer's scale, as it trained: folded into B,
        # it would change B and leave the restored optimizer state matching the old one
        fold_alpha = "alpha" in lora_data and role != "train"
        if role == "train":
            effective_scale = scale * alpha_scale

        # Create new LoRA layer
        # Check if it's a linear layer (either nn.Linear, LoRALinear, or FusedLoRALinear)
        is_linear = hasattr(current_module, "weight")
        is_lora_linear = isinstance(current_module, LoRALinear)
        is_lokr_linear = isinstance(current_module, LoKrLinear)
        is_fused_linear = isinstance(current_module, FusedLoRALinear)

        if is_linear or is_lora_linear or is_lokr_linear or is_fused_linear:
            # Handle fusion: if the current module is already a LoRA layer, fuse them
            if is_lora_linear or is_lokr_linear:
                logger.debug(f"Fusing with existing LoRA at {target_path}")
                lora_layer = LoRALinear.from_linear(current_module.linear, r=lora_A.shape[1], scale=effective_scale)
                lora_layer._mflux_lora_role = role
                lora_layer.lora_A = lora_A
                lora_layer.lora_B = lora_B
                lora_layer.dora_scale = dora_scale
                if fold_alpha:
                    lora_layer.lora_B = lora_layer.lora_B * alpha_scale
                fused_layer = FusedLoRALinear(base_linear=current_module.linear, loras=[current_module, lora_layer])
                replacement_layer = fused_layer
            elif is_fused_linear:
                logger.debug(f"Adding to existing fusion at {target_path}")
                lora_layer = LoRALinear.from_linear(
                    current_module.base_linear, r=lora_A.shape[1], scale=effective_scale
                )
                lora_layer._mflux_lora_role = role
                lora_layer.lora_A = lora_A
                lora_layer.lora_B = lora_B
                lora_layer.dora_scale = dora_scale
                if fold_alpha:
                    lora_layer.lora_B = lora_layer.lora_B * alpha_scale
                fused_layer = FusedLoRALinear(
                    base_linear=current_module.base_linear, loras=current_module.loras + [lora_layer]
                )
                replacement_layer = fused_layer
            else:
                # First LoRA on this layer
                lora_layer = LoRALinear.from_linear(current_module, r=lora_A.shape[1], scale=effective_scale)
                lora_layer._mflux_lora_role = role
                lora_layer.lora_A = lora_A
                lora_layer.lora_B = lora_B
                lora_layer.dora_scale = dora_scale
                if fold_alpha:
                    lora_layer.lora_B = lora_layer.lora_B * alpha_scale
                replacement_layer = lora_layer

            LoRALoader._replace_target_module(transformer, target_path, replacement_layer)

            return True
        else:
            print(f"❌ Target layer {target_path} is not a linear layer")
            return False

    @staticmethod
    def _apply_lokr_matrices_to_target(
        transformer: nn.Module, target_path: str, lora_data: dict, scale: float, *, role: str | None
    ) -> bool:
        try:
            current_module = LoRALoader._get_target_module(transformer, target_path)
        except (AttributeError, IndexError, KeyError):
            print(f"❌ Could not find target path: {target_path}")
            return False

        try:
            lokr_w1, lokr_w2, alpha_scale = rebuild_lokr_factors(lora_data)
        except ValueError as error:
            raise ValueError(f"Invalid LoKr matrices for {target_path}: {error}") from error

        effective_scale = scale * alpha_scale

        if not hasattr(current_module, "weight") and not isinstance(
            current_module, (LoRALinear, FusedLoRALinear, LoKrLinear)
        ):
            print(f"❌ Target layer {target_path} is not a linear layer")
            return False

        if isinstance(current_module, FusedLoRALinear):
            base_linear = current_module.base_linear
            existing_loras = current_module.loras
        elif isinstance(current_module, (LoRALinear, LoKrLinear)):
            base_linear = current_module.linear
            existing_loras = [current_module]
        else:
            base_linear = current_module
            existing_loras = []

        try:
            replacement_layer = LoKrLinear.from_linear(
                base_linear,
                lokr_w1=lokr_w1,
                lokr_w2=lokr_w2,
                dora_scale=lora_data.get("dora_scale"),
                scale=effective_scale,
            )
        except ValueError as error:
            raise ValueError(f"Invalid LoKr matrices for {target_path}: {error}") from error

        replacement_layer._mflux_lora_role = role
        if existing_loras:
            logger.debug(f"Adding LoKr to existing fusion at {target_path}")
            replacement_layer = FusedLoRALinear(base_linear=base_linear, loras=existing_loras + [replacement_layer])

        LoRALoader._replace_target_module(transformer, target_path, replacement_layer)
        return True

    @staticmethod
    def _get_target_module(transformer: nn.Module, target_path: str):
        current_module = transformer
        for part in target_path.split("."):
            if part.isdigit():
                current_module = current_module[int(part)]
            elif isinstance(current_module, dict) and part in current_module:
                current_module = current_module[part]
            else:
                current_module = getattr(current_module, part)

        return current_module

    @staticmethod
    def _replace_target_module(transformer: nn.Module, target_path: str, replacement_layer: nn.Module) -> None:
        path_parts = target_path.split(".")
        parent_module = transformer
        for part in path_parts[:-1]:
            if part.isdigit():
                parent_module = parent_module[int(part)]
            elif isinstance(parent_module, dict) and part in parent_module:
                parent_module = parent_module[part]
            else:
                parent_module = getattr(parent_module, part)

        final_attr = path_parts[-1]
        if final_attr.isdigit():
            parent_module[int(final_attr)] = replacement_layer
        elif isinstance(parent_module, dict) and final_attr in parent_module:
            parent_module[final_attr] = replacement_layer
        else:
            setattr(parent_module, final_attr, replacement_layer)

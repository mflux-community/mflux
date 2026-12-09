import inspect
from collections import Counter
from typing import TYPE_CHECKING

import mlx.nn as nn
from mlx.utils import tree_flatten

from mflux.models.common.resolution.quantization_resolution import QuantizationResolution
from mflux.models.common.weights.loading.loaded_weights import LoadedWeights
from mflux.models.common.weights.loading.weight_definition import ComponentDefinition

if TYPE_CHECKING:
    from mflux.models.common.weights.loading.weight_definition import WeightDefinitionType

_INFERABLE_BITS = {2, 3, 4, 5, 6, 8}
_INFERABLE_GROUP_SIZES = {32, 64, 128}


class WeightApplier:
    @staticmethod
    def _predicate_with_bits(predicate, bits: int | None):
        # Definition predicates may take (path, module) or (path, module, bits).
        # The three-argument form lets a family vary per-layer precision with the
        # requested level (e.g. Qwen protects img_mod_linear only at 4-bit).
        if predicate is None:
            return None
        try:
            parameters = inspect.signature(predicate).parameters
        except (TypeError, ValueError):
            return predicate
        # Count only what can receive `bits` positionally: a keyword-only third parameter
        # would raise TypeError on the call below, and *args reports one parameter while
        # accepting three.
        positional = [
            p
            for p in parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(positional) < 3:
            return predicate
        return lambda path, module: predicate(path, module, bits)

    @staticmethod
    def _nested_get(weights, path: str):
        current = weights
        for part in path.split("."):
            if isinstance(current, list):
                if not part.isdigit() or int(part) >= len(current):
                    return None
                current = current[int(part)]
            elif isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return None
        return current

    @staticmethod
    def _stored_layer_predicate(component_weights, base_predicate):
        # Pre-structure each layer at the precision it was actually saved with.
        # The unquantized module still carries the true input dimension, so both
        # bits and group size are recovered exactly from the stored shapes
        # (packed weight is input_dims * bits / 32 wide, scales is
        # input_dims / group_size wide) with no assumption about either.
        # Uniform saves resolve to the global level as before; mixed saves
        # reconstruct correctly instead of failing shape validation on update.
        # A saved `.scales` tensor is authoritative: bits-aware exclusions in
        # the base predicate apply to dense weights, not to stored layers.
        def predicate(path: str, module):
            scales = WeightApplier._nested_get(component_weights, f"{path}.scales")
            if scales is None:
                return False  # layer was saved unquantized

            def base():
                return base_predicate(path, module) if base_predicate else hasattr(module, "to_quantized")

            stored_weight = WeightApplier._nested_get(component_weights, f"{path}.weight")
            stored_shape = getattr(stored_weight, "shape", None)
            scales_shape = getattr(scales, "shape", None)
            module_shape = getattr(getattr(module, "weight", None), "shape", None)
            if not stored_shape or not scales_shape or not module_shape:
                return base()
            input_dims = module_shape[-1]
            if input_dims == 0 or scales_shape[-1] == 0:
                return base()
            bits = stored_shape[-1] * 32 / input_dims
            group_size = input_dims / scales_shape[-1]
            if bits in _INFERABLE_BITS and group_size in _INFERABLE_GROUP_SIZES:
                return {"bits": int(bits), "group_size": int(group_size)}
            # Falling back structures the layer at the REQUESTED precision while the file
            # holds another, so update() may reject it later. Say so here, where the shapes
            # that did not add up are still in hand.
            print(f"⚠️  Could not read the stored quantization of {path} (bits={bits}, group_size={group_size})")
            return base()

        return predicate

    @staticmethod
    def _component_store_weights(weights, name, components=None):
        component_weights = weights.components.get(name) if weights is not None else None
        if component_weights is not None and components is not None:
            component = components.get(name)
            if component is not None and component.weight_subkey is not None:
                component_weights = component_weights.get(component.weight_subkey, component_weights)
        return component_weights

    @staticmethod
    def _has_stored_quantization(component_weights) -> bool:
        if component_weights is None:
            return False
        return any(path.endswith(".scales") for path, _ in tree_flatten(component_weights))

    @staticmethod
    def _nominal_stored_bits(weights, models, components=None) -> int:
        # Nominal fallback for nn.quantize: most common stored bits.
        votes: Counter[int] = Counter()
        for name, model in models.items():
            component_weights = WeightApplier._component_store_weights(weights, name, components)
            if component_weights is None:
                continue
            flat_weights = dict(tree_flatten(component_weights))
            flat_params = dict(tree_flatten(model.parameters()))
            for path in flat_weights:
                if not path.endswith(".scales"):
                    continue
                base = path[: -len(".scales")]
                packed = flat_weights.get(f"{base}.weight")
                module_weight = flat_params.get(f"{base}.weight")
                if packed is None or module_weight is None or module_weight.shape[-1] == 0:
                    continue
                bits = packed.shape[-1] * 32 / module_weight.shape[-1]
                if bits in _INFERABLE_BITS:
                    votes[int(bits)] += 1
        if not votes:
            return 4
        return sorted(votes.items(), key=lambda item: (-item[1], item[0]))[0][0]

    @staticmethod
    def apply_and_quantize_single(
        weights: LoadedWeights,
        model: nn.Module,
        component: ComponentDefinition,
        quantize_arg: int | None,
        quantization_predicate=None,
    ) -> int | None:
        stored_q = weights.meta_data.quantization_level
        component_weights = weights.components.get(component.name)

        if component_weights is None:
            raise ValueError(f"No weights found for component: {component.name}")

        if quantization_predicate is None:

            def quantization_predicate(path, module):
                return hasattr(module, "to_quantized")

        bits, warning = QuantizationResolution.resolve(stored=stored_q, requested=quantize_arg)

        if warning:
            print(f"⚠️  {warning}")

        # No global level, but .scales present: a mixed-precision save.
        # Stored precision is authoritative: structure at it even when -q was
        # supplied, otherwise packed tensors would be treated as dense.
        stored = stored_q is not None
        if not stored and WeightApplier._has_stored_quantization(
            WeightApplier._component_store_weights(weights, component.name, {component.name: component})
        ):
            bits = WeightApplier._nominal_stored_bits(weights, {component.name: model}, {component.name: component})
            stored = True
            note = f" Ignoring -q {quantize_arg}." if quantize_arg is not None and quantize_arg != bits else ""
            print(
                f"⚠️  Checkpoint stores per-layer quantization without a global level; "
                f"structuring layers at stored precision (nominal {bits}-bit).{note}"
            )

        quantization_predicate = WeightApplier._predicate_with_bits(quantization_predicate, bits)

        if bits is None:
            model.update(component_weights, strict=False)
        elif not stored:
            model.update(component_weights, strict=False)
            if not component.skip_quantization:
                nn.quantize(model, class_predicate=quantization_predicate, bits=bits)
        else:
            if not component.skip_quantization:
                stored_predicate = WeightApplier._stored_layer_predicate(component_weights, quantization_predicate)
                nn.quantize(model, class_predicate=stored_predicate, bits=bits)
            model.update(component_weights, strict=False)

        return bits

    @staticmethod
    def apply_and_quantize(
        weights: LoadedWeights,
        models: dict[str, nn.Module],
        quantize_arg: int | None,
        weight_definition: "WeightDefinitionType",
    ) -> int | None:
        stored_q = weights.meta_data.quantization_level
        components = {c.name: c for c in weight_definition.get_components()}

        bits, warning = QuantizationResolution.resolve(stored=stored_q, requested=quantize_arg)

        if warning:
            print(f"⚠️  {warning}")

        # No global level, but .scales present: a mixed-precision save.
        # Stored precision is authoritative: structure at it even when -q was
        # supplied, otherwise packed tensors would be treated as dense.
        stored = stored_q is not None
        if not stored and any(
            WeightApplier._has_stored_quantization(WeightApplier._component_store_weights(weights, name, components))
            for name in models
        ):
            bits = WeightApplier._nominal_stored_bits(weights, models, components)
            stored = True
            note = f" Ignoring -q {quantize_arg}." if quantize_arg is not None and quantize_arg != bits else ""
            print(
                f"⚠️  Checkpoint stores per-layer quantization without a global level; "
                f"structuring layers at stored precision (nominal {bits}-bit).{note}"
            )

        if bits is None:
            WeightApplier._set_weights(weights, models, components)
        elif not stored:
            WeightApplier._set_weights(weights, models, components)
            WeightApplier._quantize(models, bits, components, weight_definition)
        else:
            WeightApplier._quantize(models, bits, components, weight_definition, weights=weights)
            WeightApplier._set_weights(weights, models, components)

        return bits

    @staticmethod
    def _set_weights(
        weights: LoadedWeights,
        models: dict[str, nn.Module],
        components: dict | None = None,
    ) -> None:
        for name, model in models.items():
            component_weights = weights.components.get(name)
            if component_weights is not None:
                if components is not None:
                    component = components.get(name)
                    if component is not None and component.weight_subkey is not None:
                        component_weights = component_weights.get(component.weight_subkey, component_weights)
                model.update(component_weights, strict=False)

    @staticmethod
    def _quantize(
        models: dict[str, nn.Module],
        bits: int,
        components: dict,
        weight_definition: "WeightDefinitionType",
        weights: LoadedWeights | None = None,
    ) -> None:
        # Models whose dims are not divisible by 64 (e.g. Boogu's 3360 hidden size)
        # can opt into a smaller group size; defaults to MLX's 64 for every other model.
        group_size = getattr(weight_definition, "quantization_group_size", 64)
        predicate = WeightApplier._predicate_with_bits(weight_definition.quantization_predicate, bits)
        for name, model in models.items():
            component = components.get(name)
            component_weights = weights.components.get(name) if weights is not None else None
            if component is not None and component.weight_subkey is not None and component_weights is not None:
                component_weights = component_weights.get(component.weight_subkey, component_weights)
            # skip_quantization applies to on-load quantization of bf16 weights.
            # A pre-quantized checkpoint can ship this component already quantized
            # (for example, a community pack with a quantized text encoder). Then the
            # stored per-layer shapes select the QuantizedLinear/QuantizedEmbedding
            # modules. When the checkpoint has no weights for this component, keep the skip.
            if component and component.skip_quantization and component_weights is None:
                continue
            model_predicate = predicate
            if component_weights is not None:
                model_predicate = WeightApplier._stored_layer_predicate(component_weights, predicate)
            nn.quantize(
                model,
                group_size=group_size,
                class_predicate=model_predicate,
                bits=bits,
            )

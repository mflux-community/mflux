from mflux.models.common.weights.mapping.weight_mapping import WeightMapping, WeightTarget
from mflux.models.flux.weights.flux_weight_mapping import FluxWeightMapping


class KandinskyImageSRWeightMapping(WeightMapping):
    # Module names follow the upstream checkpoint, so every target is an identity.
    _SHARED = [
        "time_embed_table",
        "visual_embeddings.in_layer.weight", "visual_embeddings.in_layer.bias",
        "out_layer.modulation.out_layer.weight", "out_layer.modulation.out_layer.bias",
        "out_layer.out_layer.weight", "out_layer.out_layer.bias",
    ]  # fmt: skip
    _SHARED_BLOCK = [
        "visual_modulation_table", "xattn_bias_table",
        "self_attention.query_norm.weight", "self_attention.key_norm.weight",
        "self_attention.out_layer.weight", "self_attention.out_layer.bias",
        "feed_forward.in_layer.weight", "feed_forward.out_layer.weight",
    ]  # fmt: skip

    @staticmethod
    def get_vae_mapping() -> list[WeightTarget]:
        return FluxWeightMapping.get_vae_mapping()

    @staticmethod
    def get_transformer_mapping() -> list[WeightTarget]:
        qkv = [f"self_attention.{name}.{part}" for name in ("to_query", "to_key", "to_value") for part in ("weight", "bias")]  # fmt: skip
        return KandinskyImageSRWeightMapping._targets([], qkv)

    @staticmethod
    def get_flash_transformer_mapping() -> list[WeightTarget]:
        return KandinskyImageSRWeightMapping._targets(
            ["bridge.weight", "bridge_bias"], ["self_attention.qkv.weight", "self_attention.qkv.bias"]
        )

    @staticmethod
    def _targets(names: list[str], block_names: list[str]) -> list[WeightTarget]:
        names = KandinskyImageSRWeightMapping._SHARED + names
        names += [f"visual_transformer_blocks.{{block}}.{name}" for name in KandinskyImageSRWeightMapping._SHARED_BLOCK + block_names]  # fmt: skip
        return [WeightTarget(to_pattern=name, from_pattern=[name]) for name in names]

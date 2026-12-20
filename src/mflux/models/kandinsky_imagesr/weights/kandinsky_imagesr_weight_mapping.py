from mflux.models.common.weights.mapping.weight_mapping import WeightMapping, WeightTarget
from mflux.models.flux.weights.flux_weight_mapping import FluxWeightMapping


class KandinskyImageSRWeightMapping(WeightMapping):
    @staticmethod
    def get_vae_mapping() -> list[WeightTarget]:
        return FluxWeightMapping.get_vae_mapping()

    @staticmethod
    def get_transformer_mapping() -> list[WeightTarget]:
        return [
            *KandinskyImageSRWeightMapping._get_shared_transformer_mapping(),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.self_attention.to_query.weight",
                from_pattern=["visual_transformer_blocks.{block}.self_attention.to_query.weight"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.self_attention.to_query.bias",
                from_pattern=["visual_transformer_blocks.{block}.self_attention.to_query.bias"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.self_attention.to_key.weight",
                from_pattern=["visual_transformer_blocks.{block}.self_attention.to_key.weight"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.self_attention.to_key.bias",
                from_pattern=["visual_transformer_blocks.{block}.self_attention.to_key.bias"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.self_attention.to_value.weight",
                from_pattern=["visual_transformer_blocks.{block}.self_attention.to_value.weight"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.self_attention.to_value.bias",
                from_pattern=["visual_transformer_blocks.{block}.self_attention.to_value.bias"],
            ),
        ]

    @staticmethod
    def get_flash_transformer_mapping() -> list[WeightTarget]:
        return [
            *KandinskyImageSRWeightMapping._get_shared_transformer_mapping(),
            WeightTarget(
                to_pattern="bridge.weight",
                from_pattern=["bridge.weight"],
            ),
            WeightTarget(
                to_pattern="bridge_bias",
                from_pattern=["bridge_bias"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.self_attention.qkv.weight",
                from_pattern=["visual_transformer_blocks.{block}.self_attention.qkv.weight"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.self_attention.qkv.bias",
                from_pattern=["visual_transformer_blocks.{block}.self_attention.qkv.bias"],
            ),
        ]

    @staticmethod
    def _get_shared_transformer_mapping() -> list[WeightTarget]:
        return [
            WeightTarget(
                to_pattern="time_embed_table",
                from_pattern=["time_embed_table"],
            ),
            WeightTarget(
                to_pattern="visual_embeddings.in_layer.weight",
                from_pattern=["visual_embeddings.in_layer.weight"],
            ),
            WeightTarget(
                to_pattern="visual_embeddings.in_layer.bias",
                from_pattern=["visual_embeddings.in_layer.bias"],
            ),
            WeightTarget(
                to_pattern="out_layer.modulation.out_layer.weight",
                from_pattern=["out_layer.modulation.out_layer.weight"],
            ),
            WeightTarget(
                to_pattern="out_layer.modulation.out_layer.bias",
                from_pattern=["out_layer.modulation.out_layer.bias"],
            ),
            WeightTarget(
                to_pattern="out_layer.out_layer.weight",
                from_pattern=["out_layer.out_layer.weight"],
            ),
            WeightTarget(
                to_pattern="out_layer.out_layer.bias",
                from_pattern=["out_layer.out_layer.bias"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.visual_modulation_table",
                from_pattern=["visual_transformer_blocks.{block}.visual_modulation_table"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.xattn_bias_table",
                from_pattern=["visual_transformer_blocks.{block}.xattn_bias_table"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.self_attention.query_norm.weight",
                from_pattern=["visual_transformer_blocks.{block}.self_attention.query_norm.weight"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.self_attention.key_norm.weight",
                from_pattern=["visual_transformer_blocks.{block}.self_attention.key_norm.weight"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.self_attention.out_layer.weight",
                from_pattern=["visual_transformer_blocks.{block}.self_attention.out_layer.weight"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.self_attention.out_layer.bias",
                from_pattern=["visual_transformer_blocks.{block}.self_attention.out_layer.bias"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.feed_forward.in_layer.weight",
                from_pattern=["visual_transformer_blocks.{block}.feed_forward.in_layer.weight"],
            ),
            WeightTarget(
                to_pattern="visual_transformer_blocks.{block}.feed_forward.out_layer.weight",
                from_pattern=["visual_transformer_blocks.{block}.feed_forward.out_layer.weight"],
            ),
        ]

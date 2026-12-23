import pytest

from mflux.models.kandinsky_imagesr.model.kandinsky_imagesr_transformer.transformer import KandinskyImageSRTransformer
from mflux.models.kandinsky_imagesr.weights.kandinsky_imagesr_weight_definition import (
    KandinskyImageSRFlashWeightDefinition,
    KandinskyImageSRWeightDefinition,
)
from tests.model_saving.tiny_checkpoint_helper import TinyCheckpointRoundtrip, TinyVAEStandIn


class TestTinyKandinskyImageSRModelSaving:
    # Fast hermetic checkpoint coverage for Kandinsky ImageSR 2.0 (4B) and Flash (2B).
    @pytest.mark.fast
    @pytest.mark.parametrize("bits", [4, 8])
    def test_tiny_quantized_checkpoint_roundtrips_exactly(self, tmp_path, bits):
        TinyCheckpointRoundtrip.save_and_reload_expecting_identical_weights(
            weight_definition=KandinskyImageSRWeightDefinition,
            make_components=TestTinyKandinskyImageSRModelSaving._tiny_components,
            base_path=tmp_path / f"kandinsky_imagesr_tiny_q{bits}",
            bits=bits,
            tensors_per_shard=8,
        )

    @pytest.mark.fast
    @pytest.mark.parametrize("bits", [4, 8])
    def test_tiny_flash_quantized_checkpoint_roundtrips_exactly(self, tmp_path, bits):
        TinyCheckpointRoundtrip.save_and_reload_expecting_identical_weights(
            weight_definition=KandinskyImageSRFlashWeightDefinition,
            make_components=TestTinyKandinskyImageSRModelSaving._tiny_flash_components,
            base_path=tmp_path / f"kandinsky_imagesr_flash_tiny_q{bits}",
            bits=bits,
            tensors_per_shard=8,
        )

    @pytest.mark.fast
    def test_input_output_and_modulation_heads_stay_dense_in_quantized_save(self):
        components = TestTinyKandinskyImageSRModelSaving._tiny_components()
        TinyCheckpointRoundtrip._quantize(components, KandinskyImageSRWeightDefinition, 8)

        transformer = components["transformer"]
        assert not hasattr(transformer.visual_embeddings.in_layer, "scales")
        assert not hasattr(transformer.out_layer.modulation.out_layer, "scales")
        assert not hasattr(transformer.out_layer.out_layer, "scales")
        assert hasattr(transformer.visual_transformer_blocks[0].self_attention.to_query, "scales")
        assert hasattr(transformer.visual_transformer_blocks[0].feed_forward.in_layer, "scales")

    @pytest.mark.fast
    def test_flash_bridge_and_qkv_quantize_while_heads_stay_dense(self):
        components = TestTinyKandinskyImageSRModelSaving._tiny_flash_components()
        TinyCheckpointRoundtrip._quantize(components, KandinskyImageSRFlashWeightDefinition, 8)

        transformer = components["transformer"]
        assert not hasattr(transformer.visual_embeddings.in_layer, "scales")
        assert not hasattr(transformer.out_layer.modulation.out_layer, "scales")
        assert not hasattr(transformer.out_layer.out_layer, "scales")
        assert hasattr(transformer.bridge, "scales")
        assert hasattr(transformer.visual_transformer_blocks[0].self_attention.qkv, "scales")

    @staticmethod
    def _tiny_components():
        return {
            "vae": TinyVAEStandIn(),
            "transformer": KandinskyImageSRTransformer(
                in_visual_dim=16,
                out_visual_dim=16,
                time_dim=64,
                model_dim=128,
                ff_dim=128,
                num_visual_blocks=2,
                axes_dims=(16, 24, 24),
                baked_timesteps=(0.15, 0.244),
                baked_latent_size=4,
            ),
        }

    @staticmethod
    def _tiny_flash_components():
        return {
            "vae": TinyVAEStandIn(),
            "transformer": KandinskyImageSRTransformer(
                in_visual_dim=16,
                out_visual_dim=16,
                time_dim=64,
                model_dim=128,
                ff_dim=128,
                num_visual_blocks=2,
                axes_dims=(16, 24, 24),
                baked_timesteps=(0.15, 0.244),
                baked_latent_size=4,
                flash_layout=((2, 128), (1, 128)),
                bridge_block_index=1,
            ),
        }

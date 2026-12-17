import pytest

from mflux.models.ideogram4_6.model.ideogram4_6_text_encoder import Ideogram46TextEncoder
from mflux.models.ideogram4_6.model.ideogram4_6_transformer import Ideogram46Config, Ideogram46Transformer
from mflux.models.ideogram4_6.weights import Ideogram46WeightDefinition
from tests.model_saving.tiny_checkpoint_helper import TinyCheckpointRoundtrip, TinyVAEStandIn

# Every dimension is a multiple of 64 (MLX's quantization group size) so the
# tiny components quantize exactly like the full-size checkpoint does.
TINY_TRANSFORMER_CONFIG = Ideogram46Config(
    emb_dim=128,
    num_layers=2,
    num_heads=2,
    intermediate_size=128,
    adanln_dim=64,
    in_channels=64,
    ref_in_channels=64,
    llm_features_dim=128,
    mrope_section=(4, 8, 8),
)


class TestTinyIdeogram46ModelSaving:
    @pytest.mark.fast
    @pytest.mark.parametrize("bits", [4, 6, 8])
    def test_tiny_quantized_checkpoint_roundtrips_exactly(self, tmp_path, bits):
        # There is no slow save/load twin for Ideogram 4.6; this is its checkpoint coverage. The same
        # ModelSaver -> WeightLoader -> WeightApplier seam as the other tiny tests, on the real Ideogram 4.6
        # transformer and text encoder classes at tiny dimensions. The VAE is skip_quantization, as in the port.
        TinyCheckpointRoundtrip.save_and_reload_expecting_identical_weights(
            weight_definition=Ideogram46WeightDefinition,
            make_components=TestTinyIdeogram46ModelSaving._tiny_components,
            base_path=tmp_path / f"ideogram4_6_tiny_q{bits}",
            bits=bits,
            # Force shard boundaries so the index.json / weight_map multi-shard paths are exercised.
            tensors_per_shard=8,
        )

    @staticmethod
    def _tiny_components():
        return {
            "vae": TinyVAEStandIn(),
            "transformer": Ideogram46Transformer(TINY_TRANSFORMER_CONFIG),
            "text_encoder": Ideogram46TextEncoder(
                vocab_size=128,
                hidden_size=128,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                intermediate_size=128,
                head_dim=64,
            ),
        }

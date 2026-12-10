from mlx import nn

from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
from mflux.models.ideogram4.model.ideogram4_text_encoder.text_encoder import Ideogram4TextEncoder


class Ideogram46TextEncoder(Ideogram4TextEncoder):
    # The Ideogram 4 text tower (Qwen3-VL-8B, the same 13 hidden-state taps) with plain linear layers:
    # the 4.6 checkpoint is bf16, not fp8.
    def __init__(self) -> None:
        Qwen3TextEncoder.__init__(
            self,
            vocab_size=151936,
            hidden_size=4096,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            intermediate_size=12288,
            max_position_embeddings=262144,
            rope_theta=5_000_000.0,
            rms_norm_eps=1e-6,
            head_dim=128,
            linear_class=nn.Linear,
        )

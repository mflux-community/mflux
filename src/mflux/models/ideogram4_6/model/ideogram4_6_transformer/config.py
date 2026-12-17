from dataclasses import dataclass


@dataclass(slots=True)
class Ideogram46Config:
    emb_dim: int = 4608
    num_layers: int = 34
    num_heads: int = 18
    intermediate_size: int = 12288
    adanln_dim: int = 512
    in_channels: int = 128
    ref_in_channels: int = 512
    llm_features_dim: int = 4096 * 13
    rope_theta: int = 5_000_000
    mrope_section: tuple[int, ...] = (24, 20, 20)
    norm_eps: float = 1e-5


class Ideogram46TokenType:
    # The value of `indicator` for each kind of row in the joint sequence.
    OUTPUT_IMAGE = 2
    LLM_TOKEN = 3
    REFERENCE_LATENT = 5

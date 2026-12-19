from collections.abc import Callable

import mlx.core as mx

from mflux.models.common.lora.mapping.lora_mapping import LoRAMapping, LoRATarget
from mflux.models.common.lora.mapping.lora_transforms import LoraTransforms

# Adapter files name the transformer either with Ideogram's own fused attention (attention.qkv,
# rows [q; k; v], and attention.o, as ComfyUI and ai-toolkit save it) or with the diffusers split
# (to_q/to_k/to_v, to_out.0) that mflux loads. Both prefixes are seen in the wild.
_PREFIXES = ("diffusion_model.", "transformer.", "")

_GLOBAL_LAYERS = (
    "input_proj",
    "ref_latent_proj",
    "llm_cond_proj",
    "adaln_proj",
    "t_embedding.mlp_in",
    "t_embedding.mlp_out",
    "final_layer.linear",
    "final_layer.adaln_modulation",
)

_BLOCK_LAYERS = (
    "adaln_modulation",
    "feed_forward.w1",
    "feed_forward.w2",
    "feed_forward.w3",
)


class Ideogram46LoRAMapping(LoRAMapping):
    @staticmethod
    def get_mapping() -> list[LoRATarget]:
        targets = [Ideogram46LoRAMapping._target(name, [name]) for name in _GLOBAL_LAYERS]
        targets += [
            Ideogram46LoRAMapping._target(f"layers.{{block}}.{name}", [f"layers.{{block}}.{name}"])
            for name in _BLOCK_LAYERS
        ]
        for part, split in (
            ("to_q", LoraTransforms.split_q_up),
            ("to_k", LoraTransforms.split_k_up),
            ("to_v", LoraTransforms.split_v_up),
        ):
            targets.append(
                Ideogram46LoRAMapping._target(
                    f"layers.{{block}}.attention.{part}", [f"layers.{{block}}.attention.{part}"]
                )
            )
            targets.append(
                Ideogram46LoRAMapping._target(
                    f"layers.{{block}}.attention.{part}", ["layers.{block}.attention.qkv"], up_transform=split
                )
            )
        targets.append(
            Ideogram46LoRAMapping._target(
                "layers.{block}.attention.to_out.0",
                ["layers.{block}.attention.to_out.0", "layers.{block}.attention.o"],
            )
        )
        return targets

    @staticmethod
    def _target(
        model_path: str,
        names: list[str],
        up_transform: Callable[[mx.array], mx.array] | None = None,
    ) -> LoRATarget:
        bases = [f"{prefix}{name}" for name in names for prefix in _PREFIXES]
        # PEFT adds the adapter name, "default", to the keys it saves.
        suffixes = ("weight", "default.weight")
        return LoRATarget(
            model_path=model_path,
            possible_up_patterns=[
                f"{base}.{up}.{suffix}" for base in bases for up in ("lora_B", "lora_up") for suffix in suffixes
            ],
            possible_down_patterns=[
                f"{base}.{down}.{suffix}" for base in bases for down in ("lora_A", "lora_down") for suffix in suffixes
            ],
            possible_alpha_patterns=[f"{base}.alpha" for base in bases],
            up_transform=up_transform,
        )

"""Zero-reload hot-swapping LoRA manager for Comfy-Tatami PBR adapters."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
from mlx import nn

from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.lora.mapping.lora_loader import LoRALoader
from mflux.models.common.lora.mapping.lora_mapping import LoRATarget
from mflux.models.qwen.weights.qwen_lora_mapping import QwenLoRAMapping


class HotSwapLoRAManager:
    """Wrap target linear layers once and swap rank-128 LoRA factors in place."""

    def __init__(self, transformer: nn.Module, lora_mapping: list[LoRATarget] | None = None) -> None:
        self.transformer = transformer
        self.lora_mapping = lora_mapping or QwenLoRAMapping.get_mapping()
        self.pattern_mappings = LoRALoader._build_pattern_mappings(self.lora_mapping)
        self._wrapped: dict[str, LoRALinear] = {}
        self._active_name: str | None = None

    def _parse_lora_file(self, lora_path: str | Path) -> tuple[dict[str, dict[str, mx.array]], int, int]:
        loaded, _meta = mx.load(str(lora_path), return_metadata=True)
        weights = dict(loaded.items())
        lora_data_by_target: dict[str, dict[str, mx.array]] = {}
        matched_keys: set[str] = set()

        for weight_key, weight_value in weights.items():
            for mapping in self.pattern_mappings:
                block_idx = LoRALoader._match_pattern(weight_key, mapping.source_pattern)
                if block_idx is None:
                    continue
                matched_keys.add(weight_key)
                target_path = mapping.target_path
                if "{block}" in target_path:
                    target_path = target_path.format(block=block_idx)
                val = weight_value
                if mapping.transform is not None:
                    val = mapping.transform(val)
                if mapping.transpose:
                    val = val.T
                lora_data_by_target.setdefault(target_path, {})[mapping.matrix_name] = val

        unmatched = set(weights.keys()) - matched_keys
        if unmatched:
            sample = ", ".join(sorted(unmatched)[:5])
            raise ValueError(f"{len(unmatched)} unmatched keys in {Path(lora_path).name}: {sample}")
        return lora_data_by_target, len(matched_keys), len(weights)

    def apply(self, lora_path: str | Path, scale: float = 1.0, dtype: mx.Dtype = mx.bfloat16) -> tuple[int, int, int]:
        """Swap active LoRA factors onto the resident transformer.

        Returns ``(layers_applied, matched_keys, total_keys)``.
        """
        lora_data_by_target, matched, total = self._parse_lora_file(lora_path)
        for target_path, data in lora_data_by_target.items():
            lora_a = data["lora_A"].astype(dtype)
            lora_b = data["lora_B"].astype(dtype)
            if "alpha" in data:
                rank = lora_a.shape[1]
                lora_b = lora_b * (float(data["alpha"]) / rank)

            if target_path in self._wrapped:
                layer = self._wrapped[target_path]
                layer.lora_A = lora_a
                layer.lora_B = lora_b
                layer.scale = scale
            else:
                base = LoRALoader._get_target_module(self.transformer, target_path)
                if isinstance(base, LoRALinear):
                    layer = base
                    layer.lora_A = lora_a
                    layer.lora_B = lora_b
                    layer.scale = scale
                else:
                    layer = LoRALinear.from_linear(base, r=lora_a.shape[1], scale=scale)
                    layer.lora_A = lora_a
                    layer.lora_B = lora_b
                    LoRALoader._replace_target_module(self.transformer, target_path, layer)
                self._wrapped[target_path] = layer

        mx.eval([layer.lora_A for layer in self._wrapped.values()] + [layer.lora_B for layer in self._wrapped.values()])
        self._active_name = Path(lora_path).name
        return len(lora_data_by_target), matched, total

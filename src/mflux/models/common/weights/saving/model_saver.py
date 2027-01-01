import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_flatten
from tqdm import tqdm
from transformers import PreTrainedTokenizer

from mflux.models.common.compute_precision import ComputePrecision
from mflux.models.common.lora.mapping.lora_saver import LoRASaver
from mflux.models.common.ssd_stream.ssd_stream import SSDStream
from mflux.models.common.weights.loading.weight_definition import ComponentDefinition
from mflux.utils.version_util import VersionUtil

if TYPE_CHECKING:
    from mflux.models.common.weights.loading.weight_definition import WeightDefinitionType


class ModelSaver:
    @staticmethod
    def save_model(
        model: Any,
        bits: int,
        base_path: str,
        weight_definition: "WeightDefinitionType",
        dtypes: dict[str, mx.Dtype] | None = None,
    ) -> None:
        # dtypes names a float dtype to write a component in, when it runs wider than its
        # source stores it (the Qwen-Image-2.1-Turbo VAE runs in float32 from bfloat16 weights).
        # Refused before anything is baked or written: a model built with compute_precision holds float16
        # casts of its attention and feed-forward parameters, not the weights it loaded.
        SSDStream.ensure_savable(model)
        for component_def in weight_definition.get_components():
            component = getattr(model, component_def.model_attr or component_def.name, None)
            if component is not None:
                ComputePrecision.ensure_savable(component)

        # Bake and strip any LoRA wrappers (to avoid duplicating shared weights) across
        # every component before writing a single file: baking raises when an adapter does
        # not fit, and that must abort before part of a checkpoint is on disk.
        # Write each component to its save subdir, not its hf_subdir: the two differ only
        # when components share an hf_subdir (SeedVR2), where saving to the shared directory
        # would overwrite one component's shards and index with the other's (#621).
        save_subdirs = ComponentDefinition.save_subdirs(weight_definition.get_components())

        # No two written components may resolve to the same directory, or the second's shards
        # and index overwrite the first's (#621). save_subdirs separates independent
        # components; this catches a shared-source pair mis-declared so both are written.
        # Keyed on the resolved path, so "" and "." are one directory; by attribute presence,
        # so a nested component that is not written is not counted; before any write.
        written_dirs: dict[str, str] = {}
        for component_def in weight_definition.get_components():
            attr_name = component_def.model_attr or component_def.name
            if getattr(model, attr_name, None) is None:
                continue
            resolved = str(Path(save_subdirs[component_def.name]))
            if resolved in written_dirs:
                raise ValueError(
                    f"Components '{written_dirs[resolved]}' and '{component_def.name}' both save to "
                    f"'{resolved}'; give them distinct hf_subdirs so their checkpoints do not collide."
                )
            written_dirs[resolved] = component_def.name

        components = []
        for component_def in weight_definition.get_components():
            attr_name = component_def.model_attr or component_def.name
            component = getattr(model, attr_name, None)
            if component is not None:
                LoRASaver.bake_and_strip_lora(component)
                dtype = (dtypes or {}).get(component_def.name)
                components.append((component, save_subdirs[component_def.name], dtype))

        # Save tokenizers from model.tokenizers dict
        tokenizer_defs = weight_definition.get_tokenizers()
        for t in tokenizer_defs:
            if hasattr(model, "tokenizers") and t.name in model.tokenizers:
                tokenizer_wrapper = model.tokenizers[t.name]
                if hasattr(tokenizer_wrapper, "tokenizer"):
                    ModelSaver._save_tokenizer(base_path, tokenizer_wrapper.tokenizer, t.hf_subdir)

        # Save model components with progress bar
        for component, subdir, dtype in tqdm(components, desc="Saving components", unit="component"):
            ModelSaver._save_weights(base_path, bits, component, subdir, dtype)

    @staticmethod
    def _save_tokenizer(base_path: str, tokenizer: PreTrainedTokenizer, subdir: str) -> None:
        path = Path(base_path) / subdir
        path.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(path)

    @staticmethod
    def _save_weights(base_path: str, bits: int, model: nn.Module, subdir: str, dtype: mx.Dtype | None = None) -> None:
        path = Path(base_path) / subdir
        path.mkdir(parents=True, exist_ok=True)
        weights = dict(tree_flatten(model.parameters()))
        if dtype is not None:
            # Only float tensors: packed quantized weights are integers.
            weights = {k: v.astype(dtype) if mx.issubdtype(v.dtype, mx.floating) else v for k, v in weights.items()}
        shards = ModelSaver._split_weights(weights)

        # Build weight_map for index.json (maps each weight key to its shard file)
        weight_map = {}
        shard_iter = tqdm(enumerate(shards), total=len(shards), desc=f"  {subdir}", unit="shard", leave=False)
        for i, shard in shard_iter:
            shard_filename = f"{i}.safetensors"
            mx.save_safetensors(
                str(path / shard_filename),
                shard,
                {
                    "quantization_level": str(bits),
                    "mflux_version": VersionUtil.get_mflux_version(),
                },
            )
            # Record which file each weight belongs to
            for key in shard.keys():
                weight_map[key] = shard_filename

        # Write model.safetensors.index.json for HuggingFace compatibility
        # This ensures the saved model works even if custom metadata is stripped
        index_data = {
            "metadata": {
                "quantization_level": str(bits),
                "mflux_version": VersionUtil.get_mflux_version(),
            },
            "weight_map": weight_map,
        }
        with open(path / "model.safetensors.index.json", "w") as f:
            json.dump(index_data, f, indent=2)

    @staticmethod
    def _split_weights(weights: dict, max_file_size_gb: int = 2) -> list[dict]:
        max_file_size_bytes = max_file_size_gb << 30
        shards: list[dict] = []
        shard: dict = {}
        shard_size = 0
        for k, v in weights.items():
            if shard_size + v.nbytes > max_file_size_bytes:
                shards.append(shard)
                shard, shard_size = {}, 0
            shard[k] = v
            shard_size += v.nbytes
        if shard:  # Don't append empty shard
            shards.append(shard)
        return shards

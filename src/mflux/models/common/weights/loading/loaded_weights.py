from dataclasses import dataclass

from mlx.utils import tree_flatten


@dataclass
class MetaData:
    quantization_level: int | None = None
    mflux_version: str | None = None


@dataclass
class LoadedWeights:
    components: dict[str, dict]
    meta_data: MetaData

    def __getattr__(self, name: str) -> dict | None:
        if name in ("components", "meta_data"):
            return object.__getattribute__(self, name)
        return self.components.get(name)

    def dense_component(self, name: str) -> dict | None:
        # Dense weights only. With -q the model quantizes from these at load and
        # a baked LoRA folds in here; stored quantization (`.scales` present) is not dense.
        if self.meta_data is not None and self.meta_data.quantization_level is not None:
            return None
        component = self.components.get(name)
        if component is None:
            return None
        if any(path.endswith(".scales") for path, _ in tree_flatten(component)):
            return None
        return component

    def num_transformer_blocks(self, component_name: str = "transformer") -> int:
        transformer = self.components.get(component_name)
        if transformer is None:
            for comp in self.components.values():
                if isinstance(comp, dict) and "transformer_blocks" in comp:
                    transformer = comp
                    break
        if transformer and "transformer_blocks" in transformer:
            return len(transformer["transformer_blocks"])
        return 0

    def num_single_transformer_blocks(self, component_name: str = "transformer") -> int:
        transformer = self.components.get(component_name)
        if transformer is None:
            for comp in self.components.values():
                if isinstance(comp, dict) and "single_transformer_blocks" in comp:
                    transformer = comp
                    break
        if transformer and "single_transformer_blocks" in transformer:
            return len(transformer["single_transformer_blocks"])
        return 0

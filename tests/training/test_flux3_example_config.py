from pathlib import Path

import pytest

import mflux
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.training.lora.path_util import expand_module_paths_from_targets
from mflux.models.common.training.lora.target_injector import inject_lora_targets
from mflux.models.common.training.state.training_spec import TrainingSpec
from mflux.models.flux3.model.flux3_transformer.flux3_transformer import Flux3Transformer
from mflux.models.flux3.training_adapter.flux3_training_adapter import Flux3TrainingAdapter

EXAMPLE = Path(mflux.__file__).parent / "models" / "common" / "training" / "_example" / "train_flux3_klein_base.json"


@pytest.mark.fast
def test_flux3_example_config_parses_and_targets_every_block():
    spec = TrainingSpec.resolve(config_path=str(EXAMPLE), resume_path=None, create_output_dir=False)

    Flux3TrainingAdapter.validate_spec(spec, ModelConfig.from_name(spec.model))
    assert spec.gradient_checkpointing
    assert spec.low_ram
    assert spec.quantize == 8
    assert spec.max_resolution == 512
    assert spec.model_path == "mflux-community/flux-3-image-klein-base-mflux-q8"
    assert spec.training_loop.timestep_type == "sigmoid"
    assert {(target.rank, target.alpha) for target in spec.lora_layers.targets} == {(32, 32)}
    paths = [path for path, _, _ in expand_module_paths_from_targets(spec.lora_layers.targets)]
    assert len(paths) == len(set(paths)) == (5 + 5 + 28) * 6

    # Every path resolves on FLUX 3's real block layout (at toy widths) and has a BFL/ComfyUI name.
    transformer = Flux3Transformer(
        in_channels=8,
        cond_in_channels=8,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        axes_dims_rope=(2, 2, 2, 2),
        flow_map=False,
    )
    inject_lora_targets(transformer, spec.lora_layers.targets)
    assert all(Flux3TrainingAdapter._bfl_path(path) for path in paths)

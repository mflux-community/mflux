import json
import sys
from unittest.mock import Mock

import pytest

from mflux.cli.capabilities import describe_command
from mflux.cli.completions.generator import CompletionGenerator
from mflux.models.common.checking.model_checker import ModelChecker
from mflux.models.common.cli.save import MODEL_CLASSES
from mflux.models.common.config.model_config import AVAILABLE_MODELS, ModelConfig
from mflux.models.common.resolution import path_resolution
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.ming_image import MingImage
from mflux.models.ming_image.cli import ming_image_generate as cli
from mflux.models.ming_image.weights.ming_image_weight_definition import MingImageWeightDefinition
from mflux.utils.exceptions import ModelConfigError
from scripts.ci_extract_models import build_registry
from tests.cli.helpers.command_fakes import FakeModel, reset_cli_globals

pytestmark = pytest.mark.fast

ORIGINAL = "ming-image-design"
DESIGN_02 = "ming-image-0.2-design"
REPO_02 = "inclusionAI/Ming-Image-0.2-Design"


class FakeMing(FakeModel):
    real = MingImage

    def encode_prompt(self, prompt: str) -> None:
        pass

    def release_text_encoder(self) -> None:
        pass


@pytest.fixture
def run_ming(monkeypatch):
    reset_cli_globals(monkeypatch)
    monkeypatch.setattr(cli, "MingImage", FakeMing)
    monkeypatch.setattr(FakeMing, "instances", [])

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["mflux-generate-ming", "--prompt", "HELLO MAC", "--seed", "42", *args])
        cli.main()
        (model,) = FakeMing.instances
        return model

    return run


@pytest.mark.parametrize(
    "name", [None, ORIGINAL, "ming-image", "ming-design", "ming", "inclusionAI/Ming-Image-0.1-Design"]
)
def test_original_names_and_default_keep_01(run_ming, name):
    model = run_ming("--model", name) if name else run_ming()
    assert model.model_config is ModelConfig.ming_image_design()
    assert model.model_config.model_name == "inclusionAI/Ming-Image-0.1-Design"
    assert model.generate_calls[0]["num_inference_steps"] == 12


@pytest.mark.parametrize("name", [DESIGN_02, "ming-image-0.2", "ming-image-0-2", "ming-0.2", REPO_02])
def test_select_02_with_independent_text_encoder_precision(run_ming, name):
    model = run_ming("--model", name, "-q", "8", "--text-encoder-quantize", "4")
    assert ConfigResolution.resolve_key(name) == DESIGN_02
    assert model.model_config is ModelConfig.ming_image_0_2_design()
    assert model.model_config.model_name == REPO_02
    assert model.init_kwargs["model_path"] == (REPO_02 if name == REPO_02 else None)
    assert model.init_kwargs["quantize"] == 8
    assert model.init_kwargs["text_encoder_quantize"] == 4
    assert model.generate_calls[0]["num_inference_steps"] == 12


@pytest.mark.parametrize(
    ("path", "args", "key"),
    [
        ("/models/Ming-Image-0.2-Design-mflux-q8", [], DESIGN_02),
        ("/models/ming-image-0-2-design-q8", [], DESIGN_02),
        ("mflux-community/ming-image-0-2-mflux-q8", [], DESIGN_02),
        ("mflux-community/ming-image-0-1-mflux-q8", [], ORIGINAL),
        ("/models/custom", ["--base-model", "ming-0.2"], DESIGN_02),
        ("/models/custom", [], ORIGINAL),
    ],
)
def test_local_checkpoint_keeps_its_path(run_ming, path, args, key):
    model = run_ming("--model", path, *args)
    assert model.init_kwargs["model_path"] == path
    assert model.model_config is AVAILABLE_MODELS[key]


def test_metadata_restores_02_for_a_neutral_path(run_ming, tmp_path):
    metadata = tmp_path / "image.json"
    metadata.write_text(json.dumps({"model": REPO_02, "model_path": "/models/custom"}))
    model = run_ming("--config-from-conf", str(metadata))
    assert model.init_kwargs["model_path"] == "/models/custom"
    assert model.model_config is AVAILABLE_MODELS[DESIGN_02]


@pytest.mark.parametrize("args", [["--model", "dev"], ["--model", "/models/custom", "--base-model", "dev"]])
def test_reject_foreign_models_before_loading(run_ming, args):
    with pytest.raises(ModelConfigError, match="only accepts the aliases"):
        run_ming(*args)
    assert not FakeMing.instances


@pytest.mark.parametrize("level", [None, "none", "bf16", "3", "4", "5", "6", "8"])
def test_02_download_uses_the_pinned_upstream_weights(monkeypatch, tmp_path, level):
    reset_cli_globals(monkeypatch)
    args = ["mflux-generate-ming", "--model", DESIGN_02, "--prompt", "HELLO MAC"]
    if level is not None:
        args.extend(["-q", level])
    monkeypatch.setattr(sys, "argv", args)
    download = Mock(side_effect=RuntimeError("stop before download"))
    monkeypatch.setattr(path_resolution, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(path_resolution, "snapshot_download", download)
    with pytest.raises(RuntimeError, match="stop before download"):
        cli.main()
    download.assert_called_once()
    assert download.call_args.kwargs["repo_id"] == REPO_02
    assert download.call_args.kwargs["revision"] == "0d203f806e99f4979d26ea3d19f60a7bd4f2292b"


@pytest.mark.parametrize("key", [ORIGINAL, DESIGN_02])
def test_ming_tools_share_the_pipeline(key):
    assert MODEL_CLASSES[key] is MingImage
    assert ModelChecker._definition_for(key) is MingImageWeightDefinition
    entry = build_registry()[key]
    assert entry["upstream"]["repo"] == AVAILABLE_MODELS[key].model_name
    assert entry["model_family"] == "ming-image"
    assert entry["mflux_cli"] == ["mflux-generate-ming"]


def test_ming_discovery_includes_02():
    command = describe_command("mflux-generate-ming", cli.__name__)
    model = next(option for option in command["options"] if option["flag"] == "--model")
    assert DESIGN_02 in model["help"]
    completions = CompletionGenerator().generate_helper_functions()
    for alias in AVAILABLE_MODELS[DESIGN_02].aliases:
        assert f"'{alias}[" in completions

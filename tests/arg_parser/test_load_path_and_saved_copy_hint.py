import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from mflux.cli.parser.parsers import CommandLineParser
from mflux.models.common.weights.saving.saved_model_info import SavedModelInfo, SaveTarget
from mflux.models.flux.cli import (
    flux_generate,
    flux_generate_controlnet,
    flux_generate_depth,
    flux_generate_fill,
    flux_generate_in_context_catvton,
    flux_generate_in_context_dev,
    flux_generate_in_context_edit,
    flux_generate_kontext,
    flux_generate_redux,
    flux_upscale,
)
from mflux.models.flux2.cli import flux2_generate
from mflux.models.seedvr2.cli import seedvr2_upscale
from mflux.models.z_image.cli import z_image_turbo_generate

PARSER_LOGGER = "mflux.cli.parser.parsers"


def _generate_parser() -> CommandLineParser:
    parser = CommandLineParser(description="Generate an image based on a prompt.")
    parser.add_general_arguments()
    parser.add_model_arguments(require_model_arg=False)
    parser.add_image_generator_arguments(supports_metadata_config=True)
    parser.add_output_arguments()
    return parser


def _save_parser(require_model_arg: bool = True) -> CommandLineParser:
    parser = CommandLineParser(description="Save a quantized version of a model to disk.")
    parser.add_model_arguments(path_type="save", require_model_arg=require_model_arg)
    parser.add_lora_arguments()
    return parser


def _train_parser() -> CommandLineParser:
    parser = CommandLineParser(description="Finetune a LoRA adapter")
    parser.add_general_arguments()
    parser.add_model_arguments(require_model_arg=False)
    parser.add_training_arguments()
    return parser


def _finished_save(folder: Path) -> Path:
    # A finished mflux-save: the save writes mflux_model.json last.
    folder.mkdir(parents=True)
    (folder / SavedModelInfo.FILE_NAME).write_text("{}\n")
    return folder


def _hinted(caplog) -> bool:
    return any("Found a saved copy" in message for message in caplog.messages)


def _parse(parser: CommandLineParser, argv: list[str]):
    with patch("sys.argv", argv):
        return parser.parse_args()


@pytest.fixture
def models_dir(tmp_path, monkeypatch) -> Path:
    folder = tmp_path / "models"
    folder.mkdir()
    monkeypatch.setenv(SaveTarget.MODELS_DIR_ENV_VAR, str(folder))
    return folder


@pytest.mark.fast
@pytest.mark.parametrize("path_args", [["--path", "/some/saved/model"], ["--path=/some/saved/model"]])
def test_path_on_a_load_command_says_to_use_model(capsys, path_args):
    with pytest.raises(SystemExit) as exit_info:
        _parse(_generate_parser(), ["mflux-generate", "--model", "dev", "--prompt", "p", *path_args])
    assert exit_info.value.code == 2
    assert CommandLineParser.LOAD_PATH_ERROR in capsys.readouterr().err


@pytest.mark.fast
def test_path_on_a_model_cli_says_to_use_model(capsys):
    with pytest.raises(SystemExit) as exit_info:
        _parse(
            z_image_turbo_generate.build_parser(),
            ["mflux-generate-z-image-turbo", "--prompt", "p", "--path", "/some/saved/model"],
        )
    assert exit_info.value.code == 2
    assert "pass it as --model <folder>" in capsys.readouterr().err


@pytest.mark.fast
def test_path_is_not_listed_on_load_commands():
    parser = z_image_turbo_generate.build_parser()
    assert "--path" not in parser._option_string_actions
    assert "--path" not in parser.format_help()


@pytest.mark.fast
def test_save_still_takes_path():
    args = _parse(_save_parser(), ["mflux-save", "--model", "dev", "--path", "/some/model/folder"])
    assert args.path == "/some/model/folder"
    assert _parse(_save_parser(), ["mflux-save", "--model", "dev"]).path is None


@pytest.mark.fast
def test_save_path_without_model_still_asks_for_model(capsys):
    with pytest.raises(SystemExit):
        _parse(_save_parser(require_model_arg=False), ["mflux-save", "--path", "/some/model/folder"])
    assert "--model must be specified when using --path" in capsys.readouterr().err


@pytest.mark.fast
def test_training_parses_as_before(tmp_path, capsys):
    config = tmp_path / "train.json"
    args = _parse(_train_parser(), ["mflux-train", "--config", str(config)])
    assert args.config == config
    # --path was never a training option: it still exits 2, now with the message for it.
    with pytest.raises(SystemExit) as exit_info:
        _parse(_train_parser(), ["mflux-train", "--config", str(config), "--path", "/x"])
    assert exit_info.value.code == 2


@pytest.mark.fast
@pytest.mark.parametrize("model_args", [["--model", "z-image-turbo"], ["--model", "zimage-turbo"], []])
def test_hint_when_the_default_save_folder_exists(models_dir, caplog, model_args):
    saved = _finished_save(models_dir / "Z-Image-Turbo-mflux-q8")
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    args = _parse(
        z_image_turbo_generate.build_parser(),
        ["mflux-generate-z-image-turbo", *model_args, "-q", "8", "--prompt", "p"],
    )
    assert args.quantize == 8
    assert args.model_path is None
    assert f"Found a saved copy at {saved.resolve()}. Pass --model {saved.resolve()} to load it." in caplog.messages


@pytest.mark.fast
@pytest.mark.parametrize(
    ("folder", "argv_extra"),
    [
        (None, ["-q", "8"]),  # nothing saved
        ("Z-Image-Turbo-mflux-q4", ["-q", "8"]),  # a save at another level
        ("Z-Image-Turbo-mflux-q8", []),  # no -q
        ("Z-Image-Turbo-mflux-q8", ["-q", "bf16"]),  # not a bit width
        ("Z-Image-Turbo-mflux-q8-lora01", ["-q", "8"]),  # LoRA saves are not the plain model
    ],
)
def test_no_hint_without_a_matching_save(models_dir, caplog, folder, argv_extra):
    if folder is not None:
        _finished_save(models_dir / folder)
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    _parse(z_image_turbo_generate.build_parser(), ["mflux-generate-z-image-turbo", *argv_extra, "--prompt", "p"])
    assert not _hinted(caplog)


@pytest.mark.fast
def test_no_hint_when_model_is_already_a_folder(models_dir, caplog):
    saved = _finished_save(models_dir / "Z-Image-Turbo-mflux-q8")
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    args = _parse(
        z_image_turbo_generate.build_parser(),
        ["mflux-generate-z-image-turbo", "--model", str(saved), "-q", "8", "--prompt", "p"],
    )
    assert args.model_path == str(saved)
    assert not _hinted(caplog)


@pytest.mark.fast
def test_no_hint_without_models_dir(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv(SaveTarget.MODELS_DIR_ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    _finished_save(tmp_path / "Z-Image-Turbo-mflux-q8")
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    _parse(z_image_turbo_generate.build_parser(), ["mflux-generate-z-image-turbo", "-q", "8", "--prompt", "p"])
    assert not _hinted(caplog)


@pytest.mark.fast
def test_no_hint_from_save(models_dir, caplog):
    _finished_save(models_dir / "FLUX.1-dev-mflux-q8")
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    _parse(_save_parser(), ["mflux-save", "--model", "dev", "-q", "8"])
    assert not _hinted(caplog)


@pytest.mark.fast
def test_hint_folder_is_the_one_save_writes(models_dir):
    # The hint and mflux-save share one naming rule, so they cannot point at different folders.
    target = _finished_save(SaveTarget.resolve(None, "dev", None, 4, False))
    assert SaveTarget.existing_default("dev", 4) == target


@pytest.mark.fast
def test_no_hint_for_an_interrupted_save(models_dir, caplog):
    # A save that stopped early has folders but no mflux_model.json.
    (models_dir / "Z-Image-Turbo-mflux-q8" / "transformer").mkdir(parents=True)
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    _parse(z_image_turbo_generate.build_parser(), ["mflux-generate-z-image-turbo", "-q", "8", "--prompt", "p"])
    assert not _hinted(caplog)


@pytest.mark.fast
def test_no_hint_with_base_model_and_no_model(models_dir, caplog):
    # --base-model flux2-klein-base-9b runs the 9B base, not the CLI's default 4B, so a 4B save is not the model.
    _finished_save(models_dir / f"{SaveTarget.base_name('flux2-klein-4b', None)}-mflux-q8")
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    _parse(flux2_generate.build_parser(), ["mflux-generate-flux2", "--base-model", "flux2-klein-base-9b", "-q", "8", "--prompt", "p"])  # fmt: off
    assert not _hinted(caplog)


@pytest.mark.fast
def test_no_hint_when_base_model_names_another_model(models_dir, caplog):
    # The built-in --model wins, so this runs the 4B. With the 4B folder as --model, --base-model would pick the 9B config.
    _finished_save(models_dir / f"{SaveTarget.base_name('flux2-klein-4b', None)}-mflux-q8")
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    _parse(flux2_generate.build_parser(), ["mflux-generate-flux2", "--model", "flux2-klein-4b", "--base-model", "flux2-klein-base-9b", "-q", "8", "--prompt", "p"])  # fmt: off
    assert not _hinted(caplog)


@pytest.mark.fast
def test_hint_when_base_model_names_the_same_model(models_dir, caplog):
    saved = _finished_save(models_dir / f"{SaveTarget.base_name('flux2-klein-4b', None)}-mflux-q8")
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    _parse(flux2_generate.build_parser(), ["mflux-generate-flux2", "--model", "flux2-klein-4b", "--base-model", "flux2-klein-4b", "-q", "8", "--prompt", "p"])  # fmt: off
    assert f"Found a saved copy at {saved.resolve()}. Pass --model {saved.resolve()} to load it." in caplog.messages


@pytest.mark.fast
def test_hint_on_plain_flux1_generate(models_dir, caplog):
    saved = _finished_save(models_dir / "FLUX.1-dev-mflux-q8")
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    _parse(flux_generate.build_parser(), ["mflux-generate", "--model", "dev", "-q", "8", "--prompt", "p"])
    assert f"Found a saved copy at {saved.resolve()}. Pass --model {saved.resolve()} to load it." in caplog.messages


@pytest.mark.fast
@pytest.mark.parametrize(
    ("module", "argv"),
    [
        (flux_generate_kontext, ["mflux-generate-kontext", "--prompt", "p", "--image-path", "in.png"]),
        (flux_generate_depth, ["mflux-generate-depth", "--prompt", "p", "--image-path", "in.png"]),
        (
            flux_generate_fill,
            ["mflux-generate-fill", "--prompt", "p", "--image-path", "in.png", "--masked-image-path", "mask.png"],
        ),
        (flux_generate_redux, ["mflux-generate-redux", "--prompt", "p", "--redux-image-paths", "in.png"]),
        (flux_generate_in_context_dev, ["mflux-generate-in-context", "--prompt", "p", "--reference-image", "in.png"]),
        (
            flux_generate_in_context_edit,
            ["mflux-generate-in-context-edit", "--prompt", "p", "--reference-image", "in.png"],
        ),
        (
            flux_generate_in_context_catvton,
            [
                "mflux-generate-in-context-catvton",
                "--person-image",
                "a.png",
                "--person-mask",
                "m.png",
                "--garment-image",
                "g.png",
            ],
        ),
        (flux_generate_controlnet, ["mflux-generate-controlnet", "--prompt", "p", "--controlnet-image-path", "in.png"]),
        (flux_upscale, ["mflux-upscale-controlnet", "--prompt", "p", "--controlnet-image-path", "in.png"]),
    ],
)
def test_no_hint_on_commands_that_load_their_own_model(models_dir, caplog, module, argv):
    # These commands load Kontext, Fill, Depth and so on whatever built-in --model names,
    # so the plain dev save is not their model.
    _finished_save(models_dir / "FLUX.1-dev-mflux-q8")
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    args = _parse(module.build_parser(), [*argv, "--model", "dev", "-q", "8"])
    assert args.quantize == 8
    assert args.model_path is None
    assert not _hinted(caplog)


@pytest.mark.fast
def test_hint_quotes_a_folder_with_spaces(tmp_path, monkeypatch, caplog):
    models = tmp_path / "My SSD" / "models"
    models.mkdir(parents=True)
    monkeypatch.setenv(SaveTarget.MODELS_DIR_ENV_VAR, str(models))
    saved = _finished_save(models / "Z-Image-Turbo-mflux-q8").resolve()
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    _parse(z_image_turbo_generate.build_parser(), ["mflux-generate-z-image-turbo", "-q", "8", "--prompt", "p"])
    assert f"Found a saved copy at {saved}. Pass --model '{saved}' to load it." in caplog.messages


@pytest.mark.fast
def test_an_unreadable_models_dir_does_not_stop_the_run(tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setenv(SaveTarget.MODELS_DIR_ENV_VAR, str(models))
    models.chmod(0)
    try:
        assert SaveTarget.existing_default("z-image-turbo", 8) is None
    finally:
        models.chmod(0o755)


@pytest.mark.fast
@pytest.mark.parametrize(
    "model, folder, hinted",
    [("dev", "FLUX.1-dev-mflux-q8", False), ("seedvr2-7b", "SeedVR2_comfyUI-7b-mflux-q8", True)],
)
def test_seedvr2_hints_only_for_a_seedvr2_checkpoint(models_dir, caplog, model, folder, hinted):
    _finished_save(models_dir / folder)
    with caplog.at_level(logging.INFO, logger=PARSER_LOGGER):
        _parse(
            seedvr2_upscale.build_parser(),
            ["mflux-upscale-seedvr2", "--model", model, "-q", "8", "--image-path", "in.png"],
        )
    assert _hinted(caplog) is hinted

import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from mflux.cli.parser.parsers import CommandLineParser
from mflux.models.common.weights.saving.saved_model_info import SaveTarget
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
    saved = models_dir / "Z-Image-Turbo-mflux-q8"
    saved.mkdir()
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
        (models_dir / folder).mkdir()
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    _parse(z_image_turbo_generate.build_parser(), ["mflux-generate-z-image-turbo", *argv_extra, "--prompt", "p"])
    assert not any("Found a saved copy" in message for message in caplog.messages)


@pytest.mark.fast
def test_no_hint_when_model_is_already_a_folder(models_dir, caplog):
    saved = models_dir / "Z-Image-Turbo-mflux-q8"
    saved.mkdir()
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    args = _parse(
        z_image_turbo_generate.build_parser(),
        ["mflux-generate-z-image-turbo", "--model", str(saved), "-q", "8", "--prompt", "p"],
    )
    assert args.model_path == str(saved)
    assert not any("Found a saved copy" in message for message in caplog.messages)


@pytest.mark.fast
def test_no_hint_without_models_dir(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv(SaveTarget.MODELS_DIR_ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Z-Image-Turbo-mflux-q8").mkdir()
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    _parse(z_image_turbo_generate.build_parser(), ["mflux-generate-z-image-turbo", "-q", "8", "--prompt", "p"])
    assert not any("Found a saved copy" in message for message in caplog.messages)


@pytest.mark.fast
def test_no_hint_from_save(models_dir, caplog):
    (models_dir / "FLUX.1-dev-mflux-q8").mkdir()
    caplog.set_level(logging.INFO, logger=PARSER_LOGGER)
    _parse(_save_parser(), ["mflux-save", "--model", "dev", "-q", "8"])
    assert not any("Found a saved copy" in message for message in caplog.messages)


@pytest.mark.fast
def test_hint_folder_is_the_one_save_writes(models_dir):
    # The hint and mflux-save share one naming rule, so they cannot point at different folders.
    target = SaveTarget.resolve(None, "dev", None, 4, False)
    target.mkdir()
    assert SaveTarget.existing_default("dev", 4) == target

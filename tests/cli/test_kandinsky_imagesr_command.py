import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from mflux.models.common.config.model_config import AVAILABLE_MODELS
from mflux.models.kandinsky_imagesr.cli import kandinsky_imagesr_upscale
from mflux.models.kandinsky_imagesr.cli.kandinsky_imagesr_upscale import KandinskyImageSRCommand
from mflux.utils.exceptions import ModelConfigError


def _parse(monkeypatch, *argv: str):
    monkeypatch.setattr(sys, "argv", ["mflux-upscale-kandinsky-imagesr", "--image-path", "input.png", *argv])
    return kandinsky_imagesr_upscale.build_parser().parse_args()


@pytest.mark.fast
class TestKandinskyImageSRCommand:
    def test_default_model_resolves_to_4b(self, monkeypatch):
        args = _parse(monkeypatch)
        assert KandinskyImageSRCommand.validate(args) is AVAILABLE_MODELS["kandinsky-imagesr-2.0"]

    @pytest.mark.parametrize(
        ("alias", "expected_key"),
        [
            ("kandinsky-imagesr-2.0", "kandinsky-imagesr-2.0"),
            ("kandinsky-imagesr", "kandinsky-imagesr-2.0"),
            ("imagesr-2.0", "kandinsky-imagesr-2.0"),
            ("imagesr", "kandinsky-imagesr-2.0"),
            ("kandinsky-imagesr-2.0-flash", "kandinsky-imagesr-2.0-flash"),
            ("kandinsky-imagesr-flash", "kandinsky-imagesr-2.0-flash"),
            ("imagesr-2.0-flash", "kandinsky-imagesr-2.0-flash"),
            ("imagesr-flash", "kandinsky-imagesr-2.0-flash"),
            ("kandinskylab/Kandinsky-ImageSR-2.0", "kandinsky-imagesr-2.0"),
            ("kandinskylab/Kandinsky-ImageSR-2.0-Flash", "kandinsky-imagesr-2.0-flash"),
            ("/models/kandinsky-imagesr-2.0-flash-q8", "kandinsky-imagesr-2.0-flash"),
            ("mflux-community/kandinsky-imagesr-2.0-mflux-q8", "kandinsky-imagesr-2.0"),
            ("mflux-community/kandinsky-imagesr-2.0-flash-mflux-q8", "kandinsky-imagesr-2.0-flash"),
        ],
    )
    def test_aliases_and_repo_ids_resolve(self, monkeypatch, alias, expected_key):
        args = _parse(monkeypatch, "--model", alias)
        assert KandinskyImageSRCommand.validate(args) is AVAILABLE_MODELS[expected_key]

    def test_foreign_model_rejected(self, monkeypatch):
        args = _parse(monkeypatch, "--model", "dev")
        with pytest.raises(ModelConfigError, match="only accepts the aliases"):
            KandinskyImageSRCommand.validate(args)

    def test_saved_flash_checkpoint_detected_from_index(self, monkeypatch, tmp_path):
        saved = tmp_path / "neutral-save-dir"
        (saved / "transformer").mkdir(parents=True)
        (saved / "transformer" / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"bridge.weight": "0.safetensors"}}),
            encoding="utf-8",
        )
        args = _parse(monkeypatch, "--model", str(saved))
        assert KandinskyImageSRCommand.validate(args) is AVAILABLE_MODELS["kandinsky-imagesr-2.0-flash"]

    def test_saved_flash_checkpoint_detected_from_config(self, monkeypatch, tmp_path):
        saved = tmp_path / "neutral-hf-dir"
        (saved / "transformer").mkdir(parents=True)
        (saved / "transformer" / "config.json").write_text(
            json.dumps({"flash_layout": [[12, 1280]]}),
            encoding="utf-8",
        )
        args = _parse(monkeypatch, "--model", str(saved))
        assert KandinskyImageSRCommand.validate(args) is AVAILABLE_MODELS["kandinsky-imagesr-2.0-flash"]

    def test_creativity_and_one_step_t_mutually_exclusive(self, monkeypatch):
        with pytest.raises(SystemExit) as exc_info:
            _parse(monkeypatch, "--creativity", "4", "--one-step-t", "0.244")
        assert exc_info.value.code == 2

    def test_unbaked_one_step_t_rejected_in_validate(self, monkeypatch):
        args = _parse(monkeypatch, "--one-step-t", "0.1234")
        with pytest.raises(ValueError, match="not present in this baked model"):
            KandinskyImageSRCommand.validate(args)

    @pytest.mark.parametrize("bad_overlap", ["-0.1", "0", "0.0", "1.0", "1.5"])
    def test_invalid_overlap_rejected_by_parser(self, monkeypatch, bad_overlap):
        with pytest.raises(SystemExit) as exc_info:
            _parse(monkeypatch, "--overlap", bad_overlap)
        assert exc_info.value.code == 2

    @pytest.mark.parametrize("bad_overlap", [-0.1, 0.0, 0.01, 0.9, 1.0, 1.5])
    def test_invalid_overlap_rejected_in_validate(self, monkeypatch, bad_overlap):
        args = _parse(monkeypatch)
        args.overlap = bad_overlap
        with pytest.raises(ValueError, match="overlap must lie in"):
            KandinskyImageSRCommand.validate(args)

    @pytest.mark.parametrize(
        ("argv", "message"),
        [
            (["--overlap", "0.9"], "overlap must lie in [0.05, 0.75], got 0.9"),
            (["--one-step-t", "0.123"], "one_step_t=0.123 is not present in this baked model"),
            (["--image-path", "nope.png"], "Input image does not exist: nope.png"),
        ],
    )
    def test_main_reports_bad_input_in_one_line_before_loading(self, monkeypatch, tmp_path, capsys, argv, message):
        src = tmp_path / "photo.png"
        src.write_bytes(b"")
        load = MagicMock()
        monkeypatch.setattr(KandinskyImageSRCommand, "load", staticmethod(load))
        monkeypatch.setattr(sys, "argv", ["mflux-upscale-kandinsky-imagesr", "--image-path", str(src), *argv])

        with pytest.raises(SystemExit) as exc_info:
            kandinsky_imagesr_upscale.main()

        assert exc_info.value.code == 2
        assert f"error: {message}" in capsys.readouterr().err
        load.assert_not_called()

    def test_main_formats_output_with_seed_and_image_name(self, monkeypatch, tmp_path):
        src = tmp_path / "photo.png"
        src.write_bytes(b"")
        out_template = str(tmp_path / "out_{seed}_{image_name}.png")

        saved_paths: list[str] = []
        fake_result = MagicMock()
        fake_result.save.side_effect = lambda path, export_json_metadata=False: saved_paths.append(path)
        fake_model = MagicMock()
        fake_model.generate_image.return_value = fake_result

        monkeypatch.setattr(KandinskyImageSRCommand, "load", staticmethod(lambda args: fake_model))
        monkeypatch.setattr(
            kandinsky_imagesr_upscale.CallbackManager, "register_callbacks", staticmethod(lambda **_: None)
        )
        monkeypatch.setattr(
            sys,
            "argv",
            ["mflux-upscale-kandinsky-imagesr", "--image-path", str(src), "--output", out_template],
        )

        kandinsky_imagesr_upscale.main()

        assert saved_paths == [str(tmp_path / "out_0_photo.png")]

    def test_generate_forwards_arguments(self, monkeypatch):
        args = _parse(monkeypatch, "--upscale-factor", "2", "--creativity", "6", "--overlap", "0.2")
        mock_model = MagicMock()
        sentinel = object()
        mock_model.generate_image.return_value = sentinel

        result = KandinskyImageSRCommand.generate(mock_model, args)

        assert result is sentinel
        mock_model.generate_image.assert_called_once_with(
            image_path=Path("input.png"),
            upscale_factor=2,
            creativity=6,
            one_step_t=None,
            overlap=0.2,
            seed=0,
        )

    def test_expand_image_paths_sorts_and_filters_directory(self, tmp_path):
        (tmp_path / "b.png").write_bytes(b"")
        (tmp_path / "a.jpg").write_bytes(b"")
        (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

        expanded = KandinskyImageSRCommand.expand_image_paths([tmp_path])

        assert expanded == [tmp_path / "a.jpg", tmp_path / "b.png"]

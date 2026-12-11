import sys
import warnings

import PIL.Image
import pytest

from mflux.cli.parser.parsers import CommandLineParser
from mflux.models.flux.cli import flux_generate
from mflux.models.flux3.cli import flux3_edit_generate, flux3_generate
from mflux.models.ideogram4.cli import ideogram4_generate
from mflux.models.ideogram4_6.cli import ideogram4_6_edit_generate, ideogram4_6_generate
from mflux.models.z_image.cli import z_image_generate, z_image_turbo_generate


class _ModelStubbed(Exception):
    """Raised by the stubbed model constructor: everything before it (parsing and the
    ignored-option warnings) ran through the CLI's real main()."""


def _run_main(monkeypatch, module, model_symbol, argv):
    def boom(*args, **kwargs):
        raise _ModelStubbed

    monkeypatch.setattr(module, model_symbol, boom)
    monkeypatch.setattr(sys, "argv", ["prog", *argv])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(_ModelStubbed):
            module.main()
    return [str(w.message) for w in caught]


# --- the shared helper ---------------------------------------------------------------


@pytest.mark.fast
def test_provided_option_warns(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--prompt", "x", "--negative-prompt", "blurry"])
    with pytest.warns(UserWarning, match=r"--negative-prompt is ignored; because reasons\."):
        CommandLineParser.warn_ignored_options({"--negative-prompt": "because reasons."})


@pytest.mark.fast
def test_equals_form_warns(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--negative-prompt=blurry"])
    with pytest.warns(UserWarning, match="--negative-prompt is ignored"):
        CommandLineParser.warn_ignored_options({"--negative-prompt": "because reasons."})


@pytest.mark.fast
def test_absent_option_is_silent(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--prompt", "x"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CommandLineParser.warn_ignored_options({"--negative-prompt": "because reasons."})


@pytest.mark.fast
def test_each_provided_option_warns_once(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--guidance", "3.5", "--negative-prompt", "blurry"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CommandLineParser.warn_ignored_options(
            {
                "--guidance": "reason a.",
                "--negative-prompt": "reason b.",
                "--steps": "reason c.",
            }
        )
    messages = [str(w.message) for w in caught]
    assert messages == [
        "--guidance is ignored; reason a.",
        "--negative-prompt is ignored; reason b.",
    ]


@pytest.mark.fast
def test_abbreviated_long_options_are_rejected(monkeypatch, capsys):
    # argv-scan detection cannot see argparse prefix matching, so abbreviation is
    # disabled parser-wide: an abbreviated flag must be a hard error, not a silently
    # accepted spelling the warning layer misses.
    parser = CommandLineParser(description="t")
    parser.add_image_generator_arguments()
    monkeypatch.setattr(sys, "argv", ["prog", "--prompt", "x", "--negative", "blurry"])
    with pytest.raises(SystemExit):
        parser.parse_args()
    assert "--negative" in capsys.readouterr().err


# --- the real CLI wirings ------------------------------------------------------------


@pytest.mark.fast
def test_flux_cli_warns_on_negative_prompt(monkeypatch):
    messages = _run_main(
        monkeypatch, flux_generate, "Flux1", ["--model", "schnell", "--prompt", "x", "--negative-prompt", "blurry"]
    )
    assert any("--negative-prompt is ignored" in m for m in messages)


@pytest.mark.fast
def test_ideogram_cli_warns_on_negative_prompt(monkeypatch):
    messages = _run_main(monkeypatch, ideogram4_generate, "Ideogram4", ["--prompt", "x", "--negative-prompt", "y"])
    assert any("--negative-prompt is ignored" in m for m in messages)


@pytest.mark.fast
def test_z_image_turbo_cli_warns_on_both(monkeypatch):
    messages = _run_main(
        monkeypatch,
        z_image_turbo_generate,
        "ZImage",
        ["--prompt", "x", "--guidance", "3.0", "--negative-prompt", "y"],
    )
    assert any("--guidance is ignored" in m for m in messages)
    assert any("--negative-prompt is ignored" in m for m in messages)


# --- the conditional z-image branch ---------------------------------------------------


@pytest.mark.fast
def test_z_image_default_guidance_drops_negative_and_warns(monkeypatch):
    # Omitting --guidance is the common invocation and ALSO disables CFG (the effective
    # default guidance is 0.0), so the negative prompt is dropped and must be warned.
    messages = _run_main(monkeypatch, z_image_generate, "ZImage", ["--prompt", "x", "--negative-prompt", "y"])
    assert any("--negative-prompt has no effect" in m for m in messages)


@pytest.mark.fast
def test_z_image_low_guidance_warns(monkeypatch):
    messages = _run_main(
        monkeypatch, z_image_generate, "ZImage", ["--prompt", "x", "--guidance", "1.0", "--negative-prompt", "y"]
    )
    assert any("--negative-prompt has no effect" in m for m in messages)


@pytest.mark.fast
def test_z_image_high_guidance_is_silent(monkeypatch):
    messages = _run_main(
        monkeypatch, z_image_generate, "ZImage", ["--prompt", "x", "--guidance", "4.0", "--negative-prompt", "y"]
    )
    assert messages == []


@pytest.mark.fast
def test_z_image_cli_resolving_turbo_warns_regardless_of_guidance_value(monkeypatch):
    # --model z-image-turbo through the generic CLI resolves a guidance-distilled
    # config: guidance is forced to 0.0 no matter the flag, so both options must warn
    # even at --guidance 3.0.
    messages = _run_main(
        monkeypatch,
        z_image_generate,
        "ZImage",
        ["--model", "z-image-turbo", "--prompt", "x", "--guidance", "3.0", "--negative-prompt", "y"],
    )
    assert any("--guidance is ignored" in m for m in messages)
    assert any("--negative-prompt is ignored" in m for m in messages)


# --- FLUX 3 Image Klein: --guidance is honoured by the Base checkpoint only -----------


@pytest.mark.fast
@pytest.mark.parametrize(
    ("module", "symbol", "extra"),
    [
        (flux3_generate, "Flux3Klein", []),
        (flux3_edit_generate, "Flux3KleinEdit", ["--image-paths", "a.png"]),
    ],
    ids=["flux3", "flux3-edit"],
)
def test_flux3_warns_about_guidance_only_for_the_distilled_checkpoint(monkeypatch, module, symbol, extra):
    argv = ["--prompt", "x", "--guidance", "3.0", *extra]
    distilled = _run_main(monkeypatch, module, symbol, argv)
    base = _run_main(monkeypatch, module, symbol, [*argv, "--model", "flux3-image-klein-base"])
    assert any("--guidance is ignored" in m for m in distilled)
    assert base == []


@pytest.mark.fast
@pytest.mark.parametrize(
    ("module", "symbol", "extra"),
    [
        (ideogram4_6_generate, "Ideogram46", []),
        (ideogram4_6_edit_generate, "Ideogram46Edit", ["--image-paths", "a.png"]),
    ],
    ids=["ideogram4.6", "ideogram4.6-edit"],
)
def test_ideogram_4_6_warns_about_guidance_and_scheduler_and_not_about_steps(
    monkeypatch, tmp_path, module, symbol, extra
):
    # The edit command checks its reference image before it loads the model.
    PIL.Image.new("RGB", (512, 512)).save(tmp_path / "a.png")
    monkeypatch.chdir(tmp_path)
    argv = ["--prompt", "x", *extra, "--guidance", "3.5", "--scheduler", "linear", "--steps", "8"]
    messages = _run_main(monkeypatch, module, symbol, argv)
    assert any("--guidance is ignored" in m for m in messages)
    assert any("--scheduler is ignored" in m for m in messages)
    assert not any("--steps" in m for m in messages)


@pytest.mark.fast
@pytest.mark.parametrize(
    ("module", "extra"),
    [(ideogram4_6_generate, []), (ideogram4_6_edit_generate, ["--image-paths", "a.png"])],
    ids=["ideogram4.6", "ideogram4.6-edit"],
)
def test_ideogram_4_6_exits_on_a_negative_prompt(monkeypatch, capsys, module, extra):
    monkeypatch.setattr(sys, "argv", ["prog", "--prompt", "x", *extra, "--negative-prompt", "blurry"])
    with pytest.raises(SystemExit) as exit_info:
        module.main()
    assert exit_info.value.code == 2
    assert "--negative-prompt is not supported for Ideogram 4.6" in capsys.readouterr().err


@pytest.mark.fast
def test_ideogram_4_6_says_that_vae_tiling_changes_nothing_or_only_the_encode(monkeypatch, tmp_path):
    PIL.Image.new("RGB", (512, 512)).save(tmp_path / "a.png")
    monkeypatch.chdir(tmp_path)
    generate = _run_main(monkeypatch, ideogram4_6_generate, "Ideogram46", ["--prompt", "x", "--vae-tiling"])
    edit = _run_main(
        monkeypatch,
        ideogram4_6_edit_generate,
        "Ideogram46Edit",
        ["--prompt", "x", "--image-paths", "a.png", "--vae-tiling"],
    )
    assert any("--vae-tiling is ignored" in m for m in generate)
    assert any("change only the encode of an input image" in m for m in edit)

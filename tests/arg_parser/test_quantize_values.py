# -q takes a bit width, 16/bf16 for the unquantized weights, or none/off/0 for the upstream weights (#938, d#794).
# parse_args hands the model a bit width or None, and records the words for PrequantizedResolution.

import argparse
import json
from unittest.mock import patch

import pytest

from mflux.cli.parser.parsers import CommandLineParser, quantize_value
from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution

ARGV = ["mflux-generate", "--prompt", "an owl"]


def _parser() -> CommandLineParser:
    parser = CommandLineParser(description="test")
    parser.add_general_arguments()
    parser.add_model_arguments(require_model_arg=False)
    parser.add_image_generator_arguments(supports_metadata_config=True)
    parser.add_lora_arguments()
    parser.add_image_to_image_arguments(required=False)
    parser.add_image_outpaint_arguments()
    parser.add_output_arguments()
    return parser


@pytest.mark.fast
@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("3", 3), ("4", 4), ("5", 5), ("6", 6), ("8", 8),
        ("16", PrequantizedResolution.BF16), ("bf16", PrequantizedResolution.BF16), ("BF16", PrequantizedResolution.BF16),
        ("none", PrequantizedResolution.UPSTREAM), ("off", PrequantizedResolution.UPSTREAM), ("0", PrequantizedResolution.UPSTREAM),
    ],
)  # fmt: off
def test_quantize_value_accepts(text, value):
    assert quantize_value(text) == value


@pytest.mark.fast
@pytest.mark.parametrize("text", ["2", "7", "32", "q4", "fp8", ""])
def test_quantize_value_rejects(text):
    with pytest.raises(argparse.ArgumentTypeError):
        quantize_value(text)


@pytest.mark.fast
@pytest.mark.parametrize(
    ("extra", "quantize", "cli_request"),
    [
        ([], None, PrequantizedResolution.AUTO),
        (["-q", "4"], 4, None),
        (["--quantize", "8"], 8, None),
        (["-q", "none"], None, PrequantizedResolution.UPSTREAM),
        (["-q", "0"], None, PrequantizedResolution.UPSTREAM),
        (["-q", "bf16"], None, PrequantizedResolution.BF16),
        (["-q", "16"], None, PrequantizedResolution.BF16),
    ],
)
def test_parse_args_hands_the_model_a_bit_width_or_none(extra, quantize, cli_request):
    with patch("sys.argv", ARGV + extra):
        args = _parser().parse_args()
    assert args.quantize == quantize
    assert PrequantizedResolution._cli_request == cli_request


@pytest.mark.fast
def test_parse_args_rejects_an_unknown_level():
    with patch("sys.argv", ARGV + ["-q", "7"]), pytest.raises(SystemExit):
        _parser().parse_args()


@pytest.mark.fast
def test_a_sidecar_quantize_fills_a_missing_q_but_not_q_none(tmp_path):
    sidecar = tmp_path / "meta.json"
    # The keys test_cli_argparser's base sidecar carries
    metadata = {"mflux_version": "0.4.0", "model": "dev", "seed": 1, "steps": 4, "guidance": None, "quantize": 6}
    metadata |= {"lora_paths": None, "lora_scales": None, "image": None, "image_strength": None}
    sidecar.write_text(json.dumps(metadata))
    with patch("sys.argv", ARGV + ["--config-from-metadata", str(sidecar)]):
        args = _parser().parse_args()
    assert args.quantize == 6
    assert PrequantizedResolution._cli_request is None
    with patch("sys.argv", ARGV + ["-q", "none", "--config-from-metadata", str(sidecar)]):
        args = _parser().parse_args()
    assert args.quantize is None
    assert PrequantizedResolution._cli_request == PrequantizedResolution.UPSTREAM


@pytest.mark.fast
def test_a_sidecar_of_an_unquantized_run_replays_on_the_upstream_weights(tmp_path):
    # quantize: null is a bf16 run (before #938, or -q none): replaying it must not pick a memory tier
    sidecar = tmp_path / "meta.json"
    metadata = {"mflux_version": "0.4.0", "model": "dev", "seed": 1, "steps": 4, "guidance": None, "quantize": None}
    metadata |= {"lora_paths": None, "lora_scales": None, "image": None, "image_strength": None}
    sidecar.write_text(json.dumps(metadata))
    with patch("sys.argv", ARGV + ["--config-from-metadata", str(sidecar)]):
        args = _parser().parse_args()
    assert args.quantize is None
    assert PrequantizedResolution._cli_request == PrequantizedResolution.UPSTREAM
    with patch("sys.argv", ARGV + ["-q", "4", "--config-from-metadata", str(sidecar)]):
        assert _parser().parse_args().quantize == 4


@pytest.mark.fast
def test_mflux_save_parses_the_new_spellings_without_a_pre_quantized_lookup():
    # mflux-save runs with the repos off; -q bf16 / none both save the unquantized weights
    parser = CommandLineParser(description="save")
    parser.add_general_arguments()
    parser.add_model_arguments(path_type="save", require_model_arg=True)
    with patch("sys.argv", ["mflux-save", "--model", "dev", "--path", "/x", "-q", "bf16"]):
        assert parser.parse_args().quantize is None

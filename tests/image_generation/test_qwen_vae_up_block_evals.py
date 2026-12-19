from unittest.mock import patch

import mlx.core as mx
import pytest

from mflux.models.qwen.model.qwen_vae.qwen_image_up_block_3d import QwenImageUpBlock3D


def _block(upsample_mode: str | None) -> QwenImageUpBlock3D:
    mx.random.seed(0)
    return QwenImageUpBlock3D(8, 8, num_res_blocks=2, upsample_mode=upsample_mode)


def _without_evals(block: QwenImageUpBlock3D, x: mx.array) -> mx.array:
    for resnet in block.resnets:
        x = resnet(x)
    if block.upsamplers is not None:
        x = block.upsamplers[0](x)
    return x


@pytest.mark.fast
@pytest.mark.parametrize(("upsample_mode", "layers"), [(None, 3), ("upsample2d", 4), ("upsample3d", 4)])
def test_the_up_block_evaluates_after_each_layer(upsample_mode, layers):
    # One graph for the full block keeps the output of each layer in memory until the end of the decode.
    block = _block(upsample_mode)
    x = mx.random.normal((1, 8, 1, 4, 4))
    evaluated = []

    with patch(
        "mflux.models.qwen.model.qwen_vae.qwen_image_up_block_3d.mx.eval",
        side_effect=lambda value: evaluated.append(value.shape),
    ):
        out = block(x)

    assert len(evaluated) == layers
    assert evaluated[-1] == out.shape


@pytest.mark.fast
@pytest.mark.parametrize("upsample_mode", [None, "upsample2d", "upsample3d"])
def test_the_evaluations_do_not_change_the_values(upsample_mode):
    block = _block(upsample_mode)
    x = mx.random.normal((1, 8, 1, 4, 4))

    assert mx.array_equal(block(x), _without_evals(block, x)).item()

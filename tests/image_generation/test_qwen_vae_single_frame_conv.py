import mlx.core as mx
import pytest

from mflux.models.qwen.model.qwen_vae.qwen_image_causal_conv_3d import QwenImageCausalConv3D


def _padded_reference(conv: QwenImageCausalConv3D, x: mx.array) -> mx.array:
    # The path before the single-frame shortcut: two zero frames in front, then the full 3D kernel.
    pad = conv.padding
    x = mx.pad(x, [(0, 0), (0, 0), (2 * pad, 0), (pad, pad), (pad, pad)])
    x = mx.transpose(x, (0, 2, 3, 4, 1))
    x = conv.conv3d(x)
    return mx.transpose(x, (0, 4, 1, 2, 3))


def _conv(
    in_channels: int, out_channels: int, kernel_size: int, padding: int, dtype: mx.Dtype
) -> QwenImageCausalConv3D:
    mx.random.seed(0)
    conv = QwenImageCausalConv3D(in_channels, out_channels, kernel_size, 1, padding)
    conv.conv3d.weight = mx.random.normal(conv.conv3d.weight.shape).astype(dtype)
    conv.conv3d.bias = mx.random.normal(conv.conv3d.bias.shape).astype(dtype)
    return conv


@pytest.mark.fast
@pytest.mark.parametrize(("in_channels", "out_channels"), [(16, 384), (96, 3), (192, 96), (384, 384)])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_a_single_frame_gives_the_same_values_as_the_padded_3d_kernel(in_channels, out_channels, dtype):
    conv = _conv(in_channels, out_channels, kernel_size=3, padding=1, dtype=dtype)
    x = mx.random.normal((1, in_channels, 1, 24, 20)).astype(dtype)

    actual = conv(x)

    assert actual.shape == (1, out_channels, 1, 24, 20)
    assert mx.array_equal(actual, _padded_reference(conv, x))


@pytest.mark.fast
def test_a_single_frame_does_not_pad_the_time_axis():
    conv = _conv(8, 8, kernel_size=3, padding=1, dtype=mx.float32)
    seen = []
    original = mx.pad

    def record(array, pad_width, *args, **kwargs):
        seen.append(pad_width)
        return original(array, pad_width, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mx, "pad", record)
        conv(mx.random.normal((1, 8, 1, 8, 8)))

    assert seen == []


@pytest.mark.fast
def test_more_than_one_frame_keeps_the_causal_padding():
    conv = _conv(8, 12, kernel_size=3, padding=1, dtype=mx.float32)
    x = mx.random.normal((1, 8, 3, 8, 8))

    assert mx.array_equal(conv(x), _padded_reference(conv, x))


@pytest.mark.fast
def test_a_1x1x1_kernel_is_unchanged():
    conv = _conv(16, 16, kernel_size=1, padding=0, dtype=mx.float32)
    x = mx.random.normal((1, 16, 1, 8, 8))
    expected = mx.transpose(conv.conv3d(mx.transpose(x, (0, 2, 3, 4, 1))), (0, 4, 1, 2, 3))

    assert mx.array_equal(conv(x), expected)

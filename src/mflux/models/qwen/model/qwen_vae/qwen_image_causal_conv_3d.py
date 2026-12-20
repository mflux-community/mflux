import mlx.core as mx
from mlx import nn


class QwenImageCausalConv3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()
        self.conv3d = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
        )
        self.padding = padding
        self.stride = stride
        self.kernel_size = kernel_size

    def __call__(self, x: mx.array) -> mx.array:
        if x.shape[2] == 1 and self._single_frame_uses_last_tap_only():
            return self._single_frame(x)

        pad_t = pad_h = pad_w = self.padding
        if pad_t > 0 or pad_h > 0 or pad_w > 0:
            pad_spec = [
                (0, 0),
                (0, 0),
                (2 * pad_t, 0),
                (pad_h, pad_h),
                (pad_w, pad_w),
            ]
            x = mx.pad(x, pad_spec)

        x = mx.transpose(x, (0, 2, 3, 4, 1))
        x = self.conv3d(x)
        x = mx.transpose(x, (0, 4, 1, 2, 3))
        return x

    def _single_frame_uses_last_tap_only(self) -> bool:
        # The causal padding puts kernel_size - 1 zero frames in front of the one image frame
        return (
            isinstance(self.kernel_size, int)
            and isinstance(self.padding, int)
            and self.stride == 1
            and self.padding > 0
            and 2 * self.padding == self.kernel_size - 1
        )

    def _single_frame(self, x: mx.array) -> mx.array:
        # The other temporal taps only multiply the zero frames, so the last tap gives the same values
        pad = self.padding
        x = mx.transpose(x, (0, 2, 3, 4, 1))
        x = mx.conv3d(x, self.conv3d.weight[:, self.kernel_size - 1 :], padding=(0, pad, pad)) + self.conv3d.bias
        return mx.transpose(x, (0, 4, 1, 2, 3))

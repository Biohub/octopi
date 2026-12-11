"""PyTorch residual U-Net that can load the pretrained easymode 3D segmentation networks.

easymode (https://github.com/mgflast/easymode, Mart G. F. Last) publishes its 3D networks as
Keras weight files. This module rebuilds the same layer layout in PyTorch so that those weights
can be converted (see ``octopi.models.easymode_convert``) and run inside octopi's own inference
pipeline, with no TensorFlow dependency.

Only this architecture code ships with octopi. The weights themselves are GPL-3.0 licensed by
their author. octopi never bundles or re-hosts them: they are downloaded from the author's Hugging
Face repo and converted on the user's machine (see ``octopi.utils.hub``).

Layout (per resolution level): an optional stride-2 3x3x3 downsampling conv, then a residual
block of two 3x3x3 convs. All convs have no bias and are followed by GroupNorm. The decoder
upsamples with a stride-2 2x2x2 transposed conv, concatenates the skip connection, and applies a
residual block. A 1x1x1 conv produces a single foreground logit.

Two details matter for numerical parity with the Keras original:
  * Keras GroupNormalization uses epsilon=1e-3 (PyTorch defaults to 1e-5).
  * Keras 'same' padding for a strided conv pads asymmetrically (extra voxel on the far side),
    which PyTorch's symmetric ``padding=`` cannot express, so it is applied explicitly.
"""
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

KERAS_GN_EPS = 1e-3


class _GroupNorm(nn.GroupNorm):
    """GroupNorm that stays in float16 under autocast.

    Autocast runs group_norm in float32, which doubles the memory of every normalized activation
    of this (memory-bound) network. PyTorch's half-precision group_norm kernel accumulates its
    statistics in float32, so running it in float16 is numerically safe and halves that memory.
    """

    def forward(self, x):
        if x.dtype == torch.float16:
            with torch.autocast(device_type=x.device.type, enabled=False):
                return F.group_norm(x, self.num_groups, self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)
        return super().forward(x)


def _group_norm(channels: int, groups: int) -> nn.GroupNorm:
    return _GroupNorm(min(groups, channels), channels, eps=KERAS_GN_EPS)


class _SamePadConv3d(nn.Conv3d):
    """Conv3d reproducing TensorFlow's 'same' padding, including for stride > 1."""

    def forward(self, x):
        pads = []
        # F.pad takes pads for the last dim first: (x_lo, x_hi, y_lo, y_hi, z_lo, z_hi)
        for dim in (4, 3, 2):
            n = x.shape[dim]
            k = self.kernel_size[dim - 2]
            s = self.stride[dim - 2]
            total = max((math.ceil(n / s) - 1) * s + k - n, 0)
            pads += [total // 2, total - total // 2]
        if pads[0::2] == pads[1::2]:  # symmetric: let the convolution pad (no copy of x)
            return F.conv3d(x, self.weight, self.bias, self.stride, tuple(pads[4::-2]), self.dilation, self.groups)
        return F.conv3d(F.pad(x, pads), self.weight, self.bias, self.stride, 0, self.dilation, self.groups)


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int):
        super().__init__()
        self.conv1 = _SamePadConv3d(in_ch, out_ch, 3, bias=False)
        self.norm1 = _group_norm(out_ch, groups)
        self.conv2 = _SamePadConv3d(out_ch, out_ch, 3, bias=False)
        self.norm2 = _group_norm(out_ch, groups)
        if in_ch != out_ch:
            self.skip_conv = nn.Conv3d(in_ch, out_ch, 1, bias=False)
            self.skip_norm = _group_norm(out_ch, groups)
        else:
            self.skip_conv = None
            self.skip_norm = None

    def forward(self, x):
        y = F.relu(self.norm1(self.conv1(x)), inplace=True)
        y = self.norm2(self.conv2(y))
        skip = x if self.skip_conv is None else self.skip_norm(self.skip_conv(x))
        return F.relu(y.add_(skip), inplace=True)


class EncoderLevel(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, downsample: bool, groups: int):
        super().__init__()
        if downsample:
            self.down = _SamePadConv3d(in_ch, out_ch, 3, stride=2, bias=False)
            self.down_norm = _group_norm(out_ch, groups)
            res_in = out_ch
        else:
            self.down = None
            self.down_norm = None
            res_in = in_ch
        self.res = ResBlock(res_in, out_ch, groups)

    def forward(self, x):
        if self.down is not None:
            x = F.relu(self.down_norm(self.down(x)), inplace=True)
        return self.res(x)


class DecoderLevel(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, groups: int):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, 2, stride=2, bias=False)
        self.up_norm = _group_norm(out_ch, groups)
        self.res = ResBlock(out_ch + skip_ch, out_ch, groups)

    def forward(self, x, skip):
        x = F.relu(self.up_norm(self.up(x)), inplace=True)
        return self.res(torch.cat([x, skip], dim=1))


class EasymodeUNet(nn.Module):
    """Residual U-Net matching easymode's 3D segmentation layout.

    ``forward`` returns two-channel logits ``[0, z]`` where ``z`` is the foreground logit, so that
    octopi's softmax + argmax over classes is exactly equivalent to ``sigmoid(z) > 0.5``.
    ``foreground_probability`` returns ``sigmoid(z)`` for callers that want the raw map.
    """

    def __init__(self, filters: Sequence[int] = (32, 64, 128, 256, 512, 1024), groups: int = 8):
        super().__init__()
        filters = list(filters)
        self.encoders = nn.ModuleList()
        in_ch = 1
        for i, f in enumerate(filters):
            self.encoders.append(EncoderLevel(in_ch, f, downsample=i > 0, groups=groups))
            in_ch = f
        self.decoders = nn.ModuleList()
        for f in reversed(filters[:-1]):
            self.decoders.append(DecoderLevel(in_ch, f, f, groups))
            in_ch = f
        self.head = nn.Conv3d(in_ch, 1, 1, bias=True)

    def foreground_logit(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
        x = skips.pop()
        for dec in self.decoders:
            x = dec(x, skips.pop())
        return self.head(x)

    def foreground_probability(self, x):
        return torch.sigmoid(self.foreground_logit(x))

    def forward(self, x):
        z = self.foreground_logit(x)
        return torch.cat([torch.zeros_like(z), z], dim=1)


# easymode arch name -> constructor kwargs. Only GroupNorm variants are supported; the legacy
# BatchNorm 'unet-membrain' arch is not published as a native 3D .h5 model.
EASYMODE_ARCHS = {
    "unet-membrain-groupnorm": dict(filters=(32, 64, 128, 256, 512, 1024), groups=8),
    "unet-membrain-groupnorm-lite": dict(filters=(32, 64, 128, 256, 512), groups=8),
    "unet-easymode": dict(filters=(32, 64, 128, 256), groups=8),
}


class myEasymodeUNet:
    """octopi model builder for EasymodeUNet. Inference only: it is not offered for training."""

    def __init__(self):
        self.model = None
        self.config = None

    def build_model(self, config: dict):
        """
        Args:
            config (dict): Must contain ``easymode_arch`` (a key of ``EASYMODE_ARCHS``).
                ``num_classes`` must be 2 (background + one foreground feature).
        """
        arch = config.get("easymode_arch", "unet-membrain-groupnorm")
        if arch not in EASYMODE_ARCHS:
            raise ValueError(f"Unsupported easymode arch {arch!r}. Supported: {sorted(EASYMODE_ARCHS)}")
        if config.get("num_classes", 2) != 2:
            raise ValueError("EasymodeUNet predicts a single foreground class (num_classes must be 2).")
        self.config = config
        self.model = EasymodeUNet(**EASYMODE_ARCHS[arch])
        return self.model

    def bayesian_search(self, trial, num_classes: int):
        raise NotImplementedError(
            "EasymodeUNet is only used to run pretrained easymode networks; it is not part of "
            "model-explore."
        )

    def get_model_parameters(self):
        if self.model is None:
            raise ValueError("Model has not been initialized. Call build_model() first.")
        return self.config

"""MOSR RRDBNet backbone, wrapped for the single-channel MSI pipeline.

This lets MOSR be fine-tuned on the same MSI training data, with the same
Charbonnier loss and channel-wise normalization, as SwinMSI and the U-Net, so
that the only difference from those baselines is the backbone itself. This
directly answers the fairness concern that the released MOSR model was applied
without any training on the target MSI distribution.

MOSR is an ESRGAN/RRDBNet with 3-channel (RGB) input/output; single-channel ion
images are replicated to three channels on input and the three output channels
are averaged back to one, exactly as in the released-model inference path
(run_mosr_on_msi.py). MOSR has no pixel-space residual, so set
USE_PIXEL_RESIDUAL = False when training this backbone.
"""
import torch
from torch import nn
from torch.nn import functional as F


def make_layer(block, n, **kw):
    return nn.Sequential(*[block(**kw) for _ in range(n)])


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """scale-4 RRDBNet, matching the released MOSR checkpoint."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = make_layer(RRDB, num_block, num_feat=num_feat, num_grow_ch=num_grow_ch)
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


class MOSRSingleChannel(nn.Module):
    """1-channel wrapper: replicate to 3 channels, run RRDBNet, average back to 1."""

    def __init__(self, num_feat=64, num_block=23):
        super().__init__()
        self.rrdb = RRDBNet(3, 3, num_feat=num_feat, num_block=num_block)

    def forward(self, x):                       # x: (B, 1, H, W)
        out = self.rrdb(x.repeat(1, 3, 1, 1))   # (B, 3, 4H, 4W)
        return out.mean(dim=1, keepdim=True)    # (B, 1, 4H, 4W)


def build_mosr(pretrained_path=None, num_block=23, num_feat=64):
    """Build the single-channel MOSR backbone, optionally warm-started from the
    released MOSR checkpoint (its biomolecule-classifier head is dropped)."""
    model = MOSRSingleChannel(num_feat=num_feat, num_block=num_block)
    if pretrained_path:
        ckpt = torch.load(pretrained_path, map_location="cpu", weights_only=False)
        sd = ckpt.get("params_ema", ckpt.get("params", ckpt)) if isinstance(ckpt, dict) else ckpt
        sd = {"rrdb." + k: v for k, v in sd.items()
              if not (k.startswith("classifier.") or k.startswith("features."))}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[MOSR] warm-start from {pretrained_path}: "
              f"loaded {len(sd) - len(unexpected)} tensors, missing={len(missing)}, unexpected={len(unexpected)}")
    n = sum(p.numel() for p in model.parameters())
    print(f"[MOSR] RRDBNet backbone: {n / 1e6:.2f} M parameters (no pixel residual)")
    return model

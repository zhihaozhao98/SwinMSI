"""U-Net PatchGAN discriminator for MSI super-resolution (Real-ESRGAN style).

A spectrally-normalized U-Net that outputs a per-pixel real/fake logit map, giving
the generator denser gradients than a single-scalar PatchGAN. Inputs are log1p-
normalized to compress the large MSI intensity dynamic range, consistent with the
VGG perceptual loss. Used only for the optional --gan training mode.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


def _sn_conv(in_c, out_c, k=3, s=1, p=1, bias=False):
    """Spectral-norm wrapped Conv2d."""
    return spectral_norm(nn.Conv2d(in_c, out_c, k, s, p, bias=bias))


class UNetDiscriminatorSN(nn.Module):
    """Spectrally-normalized U-Net PatchGAN discriminator.

    Input and output share the same spatial size; one real/fake logit per pixel.
    Args: in_channels (1 for MSI), base_channels (first-layer width),
    use_log1p_norm (log1p-compress the input intensity, recommended).
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 64,
                 use_log1p_norm: bool = True):
        super().__init__()
        self.use_log1p_norm = bool(use_log1p_norm)
        c = base_channels

        self.conv0 = _sn_conv(in_channels, c, k=3, s=1, p=1)

        # encoder: 3 strided-conv downsamples
        self.conv1 = _sn_conv(c,     c * 2, k=4, s=2, p=1)   # H/2
        self.conv2 = _sn_conv(c * 2, c * 4, k=4, s=2, p=1)   # H/4
        self.conv3 = _sn_conv(c * 4, c * 8, k=4, s=2, p=1)   # H/8

        self.conv4 = _sn_conv(c * 8, c * 8, k=3, s=1, p=1)   # bottleneck

        # decoder: bilinear up + skip concat + conv
        self.conv5 = _sn_conv(c * 8 + c * 4, c * 4, k=3, s=1, p=1)
        self.conv6 = _sn_conv(c * 4 + c * 2, c * 2, k=3, s=1, p=1)
        self.conv7 = _sn_conv(c * 2 + c,     c,     k=3, s=1, p=1)

        # per-pixel logit head
        self.conv8 = _sn_conv(c, c, k=3, s=1, p=1)
        self.conv9 = spectral_norm(nn.Conv2d(c, 1, kernel_size=3, stride=1, padding=1))

        self.act = nn.LeakyReLU(0.2, inplace=True)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, a=0.2, mode='fan_out', nonlinearity='leaky_relu'
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        """log1p input normalization: clamp(>=0) -> log1p -> /15 (aligned with the VGG loss)."""
        if not self.use_log1p_norm:
            return x
        x = x.clamp(min=0.0)
        x = torch.log1p(x) / 15.0
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._normalize_input(x)

        x0 = self.act(self.conv0(x))   # [B, c,   H,   W]
        x1 = self.act(self.conv1(x0))  # [B, 2c,  H/2, W/2]
        x2 = self.act(self.conv2(x1))  # [B, 4c,  H/4, W/4]
        x3 = self.act(self.conv3(x2))  # [B, 8c,  H/8, W/8]

        x4 = self.act(self.conv4(x3))  # bottleneck

        u5 = F.interpolate(x4, scale_factor=2, mode='bilinear', align_corners=False)
        u5 = torch.cat([u5, x2], dim=1)
        u5 = self.act(self.conv5(u5))

        u6 = F.interpolate(u5, scale_factor=2, mode='bilinear', align_corners=False)
        u6 = torch.cat([u6, x1], dim=1)
        u6 = self.act(self.conv6(u6))

        u7 = F.interpolate(u6, scale_factor=2, mode='bilinear', align_corners=False)
        u7 = torch.cat([u7, x0], dim=1)
        u7 = self.act(self.conv7(u7))

        h = self.act(self.conv8(u7))
        logits = self.conv9(h)         # [B, 1, H, W]
        return logits


def build_discriminator(in_channels: int = 1,
                        base_channels: int = 64,
                        use_log1p_norm: bool = True) -> UNetDiscriminatorSN:
    """Factory returning a UNetDiscriminatorSN instance."""
    return UNetDiscriminatorSN(
        in_channels=in_channels,
        base_channels=base_channels,
        use_log1p_norm=use_log1p_norm,
    )


if __name__ == "__main__":
    D = build_discriminator(in_channels=1, base_channels=64)
    n_params = sum(p.numel() for p in D.parameters())
    print(f"Discriminator params: {n_params:,}")

    x = torch.randn(2, 1, 256, 256) * 100.0
    y = D(x)
    print(f"Input: {x.shape}, Output: {y.shape}")
    assert y.shape == (2, 1, 256, 256), f"unexpected output shape: {y.shape}"
    print("Forward OK")

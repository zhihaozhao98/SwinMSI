"""
U-Net PatchGAN Discriminator for MSI Super-Resolution
=======================================================

Architecture: Real-ESRGAN 风格的 U-Net 判别器 (per-pixel real/fake logits)。
参考: Real-ESRGAN (Wang et al. 2021) — 把 VGG-style PatchGAN 换成 U-Net,
      判别器对每个像素输出 real/fake 概率, 给生成器更稠密的梯度,
      比单标量 PatchGAN 纹理质量高 ~0.01 LPIPS。

设计要点:
- Spectral Normalization (Miyato 2018): 限制 Lipschitz 常数, 稳定训练,
  防止模式崩溃。所有 Conv 层都套 SN。
- Log1p 预处理: MSI 强度动态范围极大(峰值可达 10^6), 直接喂入会让判别器
  只学"哪里有峰", 忽略纹理。先做 log1p → [0, ~14] 再 /15 归一化, 与
  VGGPerceptualLoss 对齐。
- U-Net 结构: 3 次下采样(strided conv) + bottleneck + 3 次上采样(bilinear)
  + skip connection, 输出与输入同尺寸的 logit map。
- LeakyReLU(0.2): GAN 标配, 防止早期梯度被 ReLU 零截断。
- 参数量 ≈ 4.3M (base_channels=64): 比生成器 SwinIR-Lightweight (911K) 大,
  足以辨别 4x SR 的质量, 又不至于过强导致 G/D 失衡。

输入:
  x: [B, 1, H, W] — HR 或 SR 图像, 值域任意(自动 log1p 归一化)

输出:
  [B, 1, H, W] — per-pixel real/fake logit (未 sigmoid, 由 GANLoss 决定激活)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


def _sn_conv(in_c, out_c, k=3, s=1, p=1, bias=False):
    """Spectral Norm 包装的 Conv2d."""
    return spectral_norm(nn.Conv2d(in_c, out_c, k, s, p, bias=bias))


class UNetDiscriminatorSN(nn.Module):
    """
    U-Net 结构 PatchGAN 判别器 (Spectral Normalized).

    输入/输出同尺寸, 每像素输出一个 real/fake logit。

    Args:
        in_channels:     输入通道数 (MSI SR 里是 1)
        base_channels:   第一层通道数 (默认 64)
        use_log1p_norm:  是否对输入做 log1p 归一化 (MSI 强度压缩, 推荐 True)
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 64,
                 use_log1p_norm: bool = True):
        super().__init__()
        self.use_log1p_norm = bool(use_log1p_norm)
        c = base_channels

        # --- Stem ---
        self.conv0 = _sn_conv(in_channels, c, k=3, s=1, p=1)

        # --- Encoder (strided conv 下采 3 次) ---
        self.conv1 = _sn_conv(c,     c * 2, k=4, s=2, p=1)   # H/2
        self.conv2 = _sn_conv(c * 2, c * 4, k=4, s=2, p=1)   # H/4
        self.conv3 = _sn_conv(c * 4, c * 8, k=4, s=2, p=1)   # H/8

        # --- Bottleneck ---
        self.conv4 = _sn_conv(c * 8, c * 8, k=3, s=1, p=1)

        # --- Decoder (bilinear up + skip cat + conv 融合) ---
        self.conv5 = _sn_conv(c * 8 + c * 4, c * 4, k=3, s=1, p=1)  # up→H/4 + skip x2
        self.conv6 = _sn_conv(c * 4 + c * 2, c * 2, k=3, s=1, p=1)  # up→H/2 + skip x1
        self.conv7 = _sn_conv(c * 2 + c,     c,     k=3, s=1, p=1)  # up→H   + skip x0

        # --- Head (per-pixel logit) ---
        self.conv8 = _sn_conv(c, c, k=3, s=1, p=1)
        self.conv9 = spectral_norm(nn.Conv2d(c, 1, kernel_size=3, stride=1, padding=1))

        self.act = nn.LeakyReLU(0.2, inplace=True)

        # Kaiming init
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, a=0.2, mode='fan_out', nonlinearity='leaky_relu'
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        """MSI log1p 归一化: clamp(>=0) → log1p → /15, 与 VGGPerceptualLoss 对齐。"""
        if not self.use_log1p_norm:
            return x
        x = x.clamp(min=0.0)
        x = torch.log1p(x) / 15.0
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W] 原始强度 (MSI 值域)

        Returns:
            logits: [B, 1, H, W] per-pixel real/fake logit (未 sigmoid)
        """
        x = self._normalize_input(x)

        # Encoder
        x0 = self.act(self.conv0(x))   # [B, c,   H,   W]
        x1 = self.act(self.conv1(x0))  # [B, 2c,  H/2, W/2]
        x2 = self.act(self.conv2(x1))  # [B, 4c,  H/4, W/4]
        x3 = self.act(self.conv3(x2))  # [B, 8c,  H/8, W/8]

        # Bottleneck
        x4 = self.act(self.conv4(x3))  # [B, 8c,  H/8, W/8]

        # Decoder with skip
        u5 = F.interpolate(x4, scale_factor=2, mode='bilinear', align_corners=False)
        u5 = torch.cat([u5, x2], dim=1)
        u5 = self.act(self.conv5(u5))  # [B, 4c, H/4, W/4]

        u6 = F.interpolate(u5, scale_factor=2, mode='bilinear', align_corners=False)
        u6 = torch.cat([u6, x1], dim=1)
        u6 = self.act(self.conv6(u6))  # [B, 2c, H/2, W/2]

        u7 = F.interpolate(u6, scale_factor=2, mode='bilinear', align_corners=False)
        u7 = torch.cat([u7, x0], dim=1)
        u7 = self.act(self.conv7(u7))  # [B, c, H, W]

        # Head
        h = self.act(self.conv8(u7))
        logits = self.conv9(h)         # [B, 1, H, W]
        return logits


def build_discriminator(in_channels: int = 1,
                        base_channels: int = 64,
                        use_log1p_norm: bool = True) -> UNetDiscriminatorSN:
    """Factory: 返回 UNetDiscriminatorSN 实例。"""
    return UNetDiscriminatorSN(
        in_channels=in_channels,
        base_channels=base_channels,
        use_log1p_norm=use_log1p_norm,
    )


# --- 手动自测 ---
if __name__ == "__main__":
    D = build_discriminator(in_channels=1, base_channels=64)
    n_params = sum(p.numel() for p in D.parameters())
    print(f"Discriminator params: {n_params:,}")

    x = torch.randn(2, 1, 256, 256) * 100.0  # 模拟 MSI 强度
    y = D(x)
    print(f"Input: {x.shape}, Output: {y.shape}")
    assert y.shape == (2, 1, 256, 256), f"输出尺寸错误: {y.shape}"
    print("Forward OK ✓")

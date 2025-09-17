import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from .attention import NonLocalBlock, GlobalContextModule

# ---------- 基础模块 (最终修正版) ----------

def get_group_num(channels):
    if channels >= 32: return 32
    elif channels >= 16: return 16
    else: return 8 if channels > 4 else 1

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels: mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(get_group_num(mid_channels), mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(get_group_num(out_channels), out_channels),
            nn.GELU()
        )
        self.shortcut = nn.Conv2d(in_channels, out_channels, 1, bias=False) if in_channels != out_channels else nn.Identity()
    def forward(self, x):
        return self.double_conv(x) + self.shortcut(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))
    def forward(self, x): return self.maxpool_conv(x)

class Up(nn.Module):
    """上采样模块：dec_ch -> 上采样到 skip_ch，再与 skip 拼接，最后输出 out_ch"""
    def __init__(self, dec_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(dec_ch, skip_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(skip_ch + skip_ch, out_ch)
    def forward(self, x1, x2):
        try:
            x1 = self.up(x1)
            h = min(x1.size(2), x2.size(2)); w = min(x1.size(3), x2.size(3))
            if x1.size(2) != h or x1.size(3) != w: x1 = x1[:, :, :h, :w]
            if x2.size(2) != h or x2.size(3) != w: x2 = x2[:, :, :h, :w]
            x = torch.cat([x2, x1], dim=1)
            return self.conv(x)
        except RuntimeError as e:
            print(f"[Up] 发生尺寸错误: {e}")
            print(f"  x1(up后): {x1.shape if isinstance(x1, torch.Tensor) else 'N/A'}")
            print(f"  x2(skip): {x2.shape if isinstance(x2, torch.Tensor) else 'N/A'}")
            try:
                x = torch.cat([x2, x1], dim=1)
                print(f"  cat形状: {x.shape}")
            except Exception as ce:
                print(f"  cat失败: {ce}")
            raise

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__(); self.conv = nn.Conv2d(in_channels, out_channels, 1)
    def forward(self, x): return self.conv(x)

# ---------- 标准UNet (对齐新Up签名) ----------
class UNet(nn.Module):
    def __init__(self, n_channels_in=1, n_channels_out=1, bilinear=True, upscale_factor=2, **kwargs):
        super(UNet, self).__init__()
        self.n_channels_in = n_channels_in
        self.n_channels_out = n_channels_out
        self.upscale_factor = upscale_factor
        self.sr_factor = upscale_factor
        print(f"初始化标准UNet模型，超分辨率因子: x{self.upscale_factor}")
        self.inc = DoubleConv(n_channels_in, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024)
        # 注意力可选
        try:
            self.non_local = NonLocalBlock(1024)
            self.global_context = GlobalContextModule(1024)
        except Exception:
            self.non_local = nn.Identity(); self.global_context = nn.Identity()
        # 新Up签名(dec_ch, skip_ch, out_ch)
        self.up1 = Up(1024, 512, 512)
        self.up2 = Up(512, 256, 256)
        self.up3 = Up(256, 128, 128)
        self.up4 = Up(128, 64, 64)
        self.final_head = OutConv(64, n_channels_out)
        if upscale_factor > 1:
            self.final_upconv = nn.Sequential(
                nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GELU(),
                nn.Upsample(scale_factor=upscale_factor, mode='bilinear', align_corners=False),
                nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GELU()
            )
        else:
            self.final_upconv = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GELU())
        if upscale_factor > 1:
            self.residual_upsample = nn.Sequential(
                nn.Upsample(scale_factor=upscale_factor, mode='bilinear', align_corners=False),
                nn.Conv2d(n_channels_in, n_channels_out, kernel_size=1), nn.LeakyReLU(0.01, inplace=True)
            )
        else:
            self.residual_upsample = nn.Sequential(nn.Conv2d(n_channels_in, n_channels_out, kernel_size=1), nn.LeakyReLU(0.01, inplace=True))
        self.res_gamma = nn.Parameter(torch.tensor(0.1))
        self._initialize_weights()
        
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if hasattr(m, 'bias') and m.bias is not None: init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.GroupNorm, nn.InstanceNorm2d)):
                if hasattr(m, 'weight') and m.weight is not None: init.constant_(m.weight, 1.0)
                if hasattr(m, 'bias') and m.bias is not None: init.constant_(m.bias, 0.0)

    def forward(self, x):
        input_x = x
        # 输入按16倍数右下pad（4次下采样）
        x, (pad_h, pad_w) = _pad_to_multiple(x, 16)
        x1 = self.inc(x); x2 = self.down1(x1); x3 = self.down2(x2); x4 = self.down3(x3); x5 = self.down4(x4)
        x5 = self.non_local(x5); x5 = self.global_context(x5)
        x = self.up1(x5, x4); x = self.up2(x, x3); x = self.up3(x, x2); x = self.up4(x, x1)
        features = self.final_upconv(x)
        output = self.final_head(features)
        # 将输出裁剪回与未pad输入一致的放大尺寸
        if pad_h or pad_w:
            out_h = input_x.size(2) * self.upscale_factor
            out_w = input_x.size(3) * self.upscale_factor
            output = output[..., :out_h, :out_w]
        residual = self.residual_upsample(input_x)
        if residual.size()[-2:] != output.size()[-2:]:
            residual = F.interpolate(residual, size=output.shape[2:], mode='bilinear', align_corners=False)
        res_gamma_clamped = torch.clamp(self.res_gamma, 0.0, 0.2)
        return output + res_gamma_clamped * residual
    
    def update_sr_factor(self, new_factor):
        if new_factor != self.upscale_factor:
            print(f"更新UNet超分辨率因子: {self.upscale_factor} -> {new_factor}")
            self.upscale_factor = new_factor; self.sr_factor = new_factor; return True
        return False

# ---------- 专为4x超分设计的渐进式UNet架构 (最终版) ----------
class UNet_4x_Progressive(nn.Module):
    def __init__(self, n_channels_in=1, n_channels_out=1, **kwargs):
        super(UNet_4x_Progressive, self).__init__()
        self.n_channels_in = n_channels_in; self.n_channels_out = n_channels_out
        self.upscale_factor = 4; self.sr_factor = 4
        print(f"初始化UNet_4x_Progressive模型，超分辨率因子: x{self.upscale_factor}")
        # 编码器
        self.inc = DoubleConv(n_channels_in, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024)
        # 解码器（第一次 1x -> 2x 上采样）
        self.up1 = Up(1024, 512, 512)
        self.up2 = Up(512, 256, 256)
        self.up3 = Up(256, 128, 128)
        self.up4 = Up(128, 64, 64)
        # 渐进式 2x -> 4x 上采样（两级2x，总计4x）
        self.upsample_block_2x_final = nn.Sequential(
            nn.Conv2d(64, 256, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),  # 2x，通道回到64
            nn.GELU(),
            nn.Conv2d(64, 256, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),  # 再次2x，总计4x
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.GELU()
        )
        self.final_head = OutConv(64, n_channels_out)
        self.residual_upsample = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bicubic', align_corners=False),
            nn.Conv2d(n_channels_in, n_channels_out, kernel_size=1)
        )
        # 残差权重：初始化为0，并用sigmoid进行融合
        self.res_gamma = nn.Parameter(torch.tensor(0.0))
        self._initialize_weights()
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d): init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.GroupNorm): init.constant_(m.weight, 1.0)
    def forward(self, x):
        input_x_orig = x
        # 输入按16倍数右下pad
        x, (pad_h, pad_w) = _pad_to_multiple(x, 16)
        x1 = self.inc(x); x2 = self.down1(x1); x3 = self.down2(x2); x4 = self.down3(x3); x5 = self.down4(x4)
        x = self.up1(x5, x4); x = self.up2(x, x3); x = self.up3(x, x2); x = self.up4(x, x1)
        x = self.upsample_block_2x_final(x)  # 现为总计4x
        output = self.final_head(x)
        # 裁剪回未pad输入对应的4x尺寸
        if pad_h or pad_w:
            out_h = input_x_orig.size(2) * 4
            out_w = input_x_orig.size(3) * 4
            output = output[..., :out_h, :out_w]
        residual = self.residual_upsample(input_x_orig)
        if output.shape[2:] != residual.shape[2:]:
            residual = F.interpolate(residual, size=output.shape[2:], mode='bicubic', align_corners=False)
        learned_gamma = torch.sigmoid(self.res_gamma)
        output = output * (1 - learned_gamma) + residual * learned_gamma
        return output
    def update_sr_factor(self, new_factor):
        if new_factor != 4:
            print(f"警告: UNet_4x_Progressive专为4x设计，不支持调整为{new_factor}x"); return False
        return True

# ---------- DLADS-style Instance Norm ----------
class CustomInstanceNorm(nn.Module):
    def __init__(self): super().__init__()
    def forward(self, x):
        mean = x.mean(dim=(-1, -2), keepdim=True)
        std = x.std(dim=(-1, -2), keepdim=True, unbiased=False)
        std = torch.where(std > 0, std, torch.ones_like(std))
        return (x - mean) / (std + 1e-8)

def _pad_to_multiple(x, multiple: int):
    h, w = x.size(2), x.size(3)
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0)
    x_padded = F.pad(x, (0, pad_w, 0, pad_h), mode='constant', value=0.0)
    return x_padded, (pad_h, pad_w)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from .attention import NonLocalBlock, GlobalContextModule
from config import DOWNSAMPLE_FACTOR

# --- U-Net模型组件 (保持不变，只显示必要代码) ---
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None, dropout_p=0.3):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        
        # 动态调整GroupNorm的组数，确保在小通道数时也能正常工作
        def get_group_num(channels):
            # 确保组数不超过通道数，且通道数能被组数整除
            if channels >= 32:
                return min(32, channels // 4)  # 使用32组或通道数的1/4
            elif channels >= 16:
                return min(16, channels // 2)  # 使用16组或通道数的1/2
            elif channels >= 8:
                return min(8, channels)        # 使用8组或所有通道
            else:
                return channels                # 每个通道一组
        
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=get_group_num(mid_channels), num_channels=mid_channels),
            # 使用更稳定的LeakyReLU，避免死神经元
            nn.LeakyReLU(negative_slope=0.01, inplace=True),  # 更小的负斜率，更稳定
            nn.Dropout2d(p=dropout_p),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=get_group_num(out_channels), num_channels=out_channels),
            nn.LeakyReLU(negative_slope=0.01, inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_p=0.3):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Dropout2d(p=dropout_p),  # 添加Dropout
            DoubleConv(in_channels, out_channels, dropout_p=dropout_p)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True, dropout_p=0.3):
        super().__init__()
        self.dropout = nn.Dropout2d(p=dropout_p)
        self.conv = DoubleConv(in_channels, out_channels, in_channels // 2 if bilinear else None, dropout_p=dropout_p)
        self.bilinear = bilinear

    def forward(self, x1, x2):
        if self.bilinear:
            x1 = F.interpolate(x1, size=x2.shape[-2:], mode='bilinear', align_corners=False)
        else:
            # 若用反卷积，上采样后也再对齐一次，确保尺寸完全一致
            x1 = F.interpolate(x1, size=x2.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x2, x1], dim=1)
        x = self.dropout(x)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

# --- 修改U-Net模型以支持可变倍率 ---
class UNet(nn.Module):
    def __init__(self, n_channels_in=1, n_channels_out=1, bilinear=True, dropout_p=0.3, norm_strategy='batch', upscale_factor=2):
        """
        初始化U-Net模型
        
        参数:
            n_channels_in: 输入通道数
            n_channels_out: 输出通道数
            bilinear: 是否使用双线性插值进行上采样
            dropout_p: dropout比例
            norm_strategy: 归一化策略
            upscale_factor: 超分辨率因子
        """
        super(UNet, self).__init__()
        self.n_channels_in = n_channels_in
        self.n_channels_out = n_channels_out
        self.bilinear = bilinear
        self.dropout_p = dropout_p
        self.norm_strategy = norm_strategy
        self.upscale_factor = upscale_factor  # 存储超分辨率因子
        self.sr_factor = upscale_factor       # 新增，兼容update_sr_factor
        print(f"初始化UNet模型，超分辨率因子: x{self.upscale_factor}")
        
        # 添加主干Dropout
        self.dropout = nn.Dropout2d(p=dropout_p)

        self.inc = DoubleConv(n_channels_in, 64, dropout_p=dropout_p)
        self.down1 = Down(64, 128, dropout_p=dropout_p)
        self.down2 = Down(128, 256, dropout_p=dropout_p)
        self.down3 = Down(256, 512, dropout_p=dropout_p)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor, dropout_p=dropout_p)
        
        # 添加非局部注意力模块和全局上下文模块
        self.non_local = NonLocalBlock(1024 // factor)
        self.global_context = GlobalContextModule(1024 // factor)
        
        # 解码器
        self.up1 = Up(1024, 512 // factor, bilinear, dropout_p=dropout_p)
        self.up2 = Up(512, 256 // factor, bilinear, dropout_p=dropout_p)
        self.up3 = Up(256, 128 // factor, bilinear, dropout_p=dropout_p)
        self.up4 = Up(128, 64, bilinear, dropout_p=dropout_p)
        self.outc = OutConv(64, n_channels_out)

        # 多尺度特征融合
        self.msf_conv1 = nn.Conv2d(64, 64, kernel_size=1)
        self.msf_conv2 = nn.Conv2d(128, 64, kernel_size=1)
        self.msf_conv3 = nn.Conv2d(256, 64, kernel_size=1)
        self.msf_conv4 = nn.Conv2d(512, 64, kernel_size=1)
        
        # 边界增强模块
        self.edge_conv = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        
        # 修改最后上采样层，使用更稳定的激活函数
        def get_group_num(channels):
            if channels >= 32:
                return min(32, channels // 4)
            elif channels >= 16:
                return min(16, channels // 2)
            elif channels >= 8:
                return min(8, channels)
            else:
                return channels

        self.final_upconv = nn.Sequential(
            nn.Conv2d(n_channels_out, 64, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=get_group_num(64), num_channels=64),
            # 使用稳定的LeakyReLU
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=get_group_num(64), num_channels=64),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
            nn.GroupNorm(num_groups=get_group_num(64), num_channels=64),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            # 修复：输出通道数应该是 n_channels_out，而不是 n_channels_out
            nn.Conv2d(64, n_channels_out, kernel_size=5, padding=2)
        )

        self.final_upsample = nn.Upsample(
            scale_factor=upscale_factor, 
            mode='bilinear', 
            align_corners=False
        ) if upscale_factor > 1 else nn.Identity()        

        # 权重初始化
        self._initialize_weights()

        # === 新增：DLADS风格归一化选择 ===
        if self.norm_strategy == 'standardize':
            self.input_norm = CustomInstanceNorm()
        else:
            self.input_norm = nn.Identity()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, (nn.GroupNorm, nn.InstanceNorm2d)):  # 更新初始化逻辑
                if hasattr(m, 'weight') and m.weight is not None:
                    init.constant_(m.weight, 1)
                if hasattr(m, 'bias') and m.bias is not None:
                    init.constant_(m.bias, 0)
            # 移除BatchNorm相关的初始化

    def forward(self, x):
        # === 新增：归一化入口 ===
        x = self.input_norm(x)
        
        # 编码器部分
        x1 = self.inc(x)
        x1 = self.dropout(x1)
        
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # 应用非局部注意力和全局上下文
        x5 = self.non_local(x5)
        x5 = self.global_context(x5)
        
        # 解码器部分
        x = self.up1(x5, x4)
        x = self.dropout(x)
        
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        
        # 多尺度特征融合
        # 调整所有特征到相同尺寸
        size = x1.size()[2:]
        f1 = self.msf_conv1(x1)
        # 修改：统一使用 align_corners=False
        f2 = F.interpolate(self.msf_conv2(x2), size=size, mode='bilinear', align_corners=False)
        f3 = F.interpolate(self.msf_conv3(x3), size=size, mode='bilinear', align_corners=False)
        f4 = F.interpolate(self.msf_conv4(x4), size=size, mode='bilinear', align_corners=False)
        
        # 融合多尺度特征
        multi_scale_features = f1 + f2 + f3 + f4
        
        # 边界增强
        edge_features = self.edge_conv(multi_scale_features)
        x = x + edge_features  # 融合边界信息
        
        x = self.dropout(x)
        logits = self.outc(x)

        # 使用新的上采样层
        output = self.final_upconv(logits)
        output = self.final_upsample(output)

        return output

    def update_sr_factor(self, new_factor):
        try:
            if new_factor != self.upscale_factor:
                print(f"更新模型超分辨率因子: {self.upscale_factor} -> {new_factor}")
                self.upscale_factor = new_factor
                
                # 更新最终上采样层
                self.final_upsample = nn.Upsample(
                    scale_factor=new_factor, 
                    mode='bilinear', 
                    align_corners=False
                ) if new_factor > 1 else nn.Identity()
                
                # 将新模块移到正确设备
                device = next(self.parameters()).device
                self.final_upsample.to(device)
                
                return True
            return False
        except Exception as e:
            print(f"更新超分辨率因子时出错: {e}")
            return False

# === 新增：DLADS风格的patch归一化 ===
class CustomInstanceNorm(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        # x: (B, C, H, W)
        mean = x.mean(dim=(-1, -2), keepdim=True)
        # 兼容旧版本 torch：使用 unbiased=False
        std = x.std(dim=(-1, -2), keepdim=True, unbiased=False)
        std = torch.where(std > 0, std, torch.ones_like(std))  # 避免除零/NaN
        return (x - mean) / (std + 1e-8)
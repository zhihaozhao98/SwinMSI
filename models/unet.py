import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from .attention import NonLocalBlock, GlobalContextModule
from config import DOWNSAMPLE_FACTOR

# --- U-Net模型组件 (DoubleConv, Down, Up, OutConv) ---
# (These classes remain unchanged)
# 替换UNet中的BatchNorm2d为GroupNorm或者实例归一化 (Instance Normalization)或者 MSIN (Multi-Scale Instance Normalization)
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None, dropout_p=0.3):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=mid_channels),  # 替换BatchNorm
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_p),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),  # 替换BatchNorm
            nn.ReLU(inplace=True)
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
        self.dropout = nn.Dropout2d(p=dropout_p)  # 添加Dropout
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            # Adjust mid_channels calculation in DoubleConv call for bilinear
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2 if in_channels // 2 > 0 else out_channels, dropout_p=dropout_p) # 传递dropout参数
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels, dropout_p=dropout_p) # 传递dropout参数

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        # Pad x1 to match x2 size
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1) # Concatenate along the channel dimension
        x = self.dropout(x)  # 在特征连接后应用dropout
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

# --- U-Net 模型 (UNet) ---
# (Model definition remains unchanged, but ensure final_upsample uses DOWNSAMPLE_FACTOR)
class UNet(nn.Module):
    def __init__(self, n_channels_in=1, n_channels_out=1, bilinear=True, dropout_p=0.3):
        super(UNet, self).__init__()
        self.n_channels_in = n_channels_in
        self.n_channels_out = n_channels_out
        self.bilinear = bilinear
        self.dropout_p = dropout_p
        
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
        
        # Final upsampling to match HR patch size
        self.final_upsample = nn.Upsample(scale_factor=DOWNSAMPLE_FACTOR, mode='bilinear', align_corners=True)

        # 权重初始化
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)

    def forward(self, x):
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
        f2 = F.interpolate(self.msf_conv2(x2), size=size, mode='bilinear', align_corners=True)
        f3 = F.interpolate(self.msf_conv3(x3), size=size, mode='bilinear', align_corners=True)
        f4 = F.interpolate(self.msf_conv4(x4), size=size, mode='bilinear', align_corners=True)
        
        # 融合多尺度特征
        multi_scale_features = f1 + f2 + f3 + f4
        
        # 边界增强
        edge_features = self.edge_conv(multi_scale_features)
        x = x + edge_features  # 融合边界信息
        
        x = self.dropout(x)
        logits = self.outc(x)

        # 最终上采样
        output = self.final_upsample(logits)

        return output
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
import numpy as np

# 核心依赖项
try:
    from .diffusion import GaussianDiffusion, ConditionedUNet
except ImportError:
    try:
        from diffusion import GaussianDiffusion, ConditionedUNet
    except ImportError:
        pass

try:
    from .attention import SpatialTransformer
except ImportError:
    try:
        from attention import SpatialTransformer
    except ImportError:
        pass

# ==============================================================================
#  基础辅助函数
# ==============================================================================
def get_group_num(channels, num_groups=32):
    if channels <= 16: return 1
    if channels % num_groups == 0: return num_groups
    return 8 # Fallback

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    def forward(self, x): return self.conv(x)

# ==============================================================================
#  Old / Standard Component (供 PureUNet / Diffusion 使用，保持兼容性)
# ==============================================================================

class StdResBlock(nn.Module):
    """标准的 GroupNorm + SiLU + Drop + Conv 结构"""
    def __init__(self, in_channels, out_channels, dropout_rate=0.0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.in_layers = nn.Sequential(
            nn.GroupNorm(num_groups=get_group_num(in_channels), num_channels=in_channels, eps=1e-6, affine=True),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
        )

        self.out_layers = nn.Sequential(
            nn.GroupNorm(num_groups=get_group_num(out_channels), num_channels=out_channels, eps=1e-6, affine=True),
            nn.SiLU(),
            nn.Dropout(p=dropout_rate),
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
        )
        
        self.skip_connection = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        h = self.in_layers(x)
        h = self.out_layers(h)
        return self.skip_connection(x) + h

class DownBlock(nn.Module):
    """标准的 DownBlock (配合 StdResBlock)"""
    def __init__(self, in_channels, out_channels, dropout_rate=0.0):
        super().__init__()
        self.op = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1)
        self.resblock = StdResBlock(in_channels, out_channels, dropout_rate)
    
    def forward(self, x):
        x = self.op(x)
        return self.resblock(x)

class UpBlock(nn.Module):
    """标准的 UpBlock"""
    def __init__(self, dec_ch, skip_ch, out_ch, dropout_rate=0.0, use_norm=False):
        super().__init__()
        # 兼容旧逻辑，防止扩散模型报错，这里保留 Bilinear
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(dec_ch, dec_ch // 2, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True)
        )
        # 注意：这里并没有 DoubleConv 定义在上面，为了兼容性，我们在 PureUNet 里不深究 DoubleConv
        # 因为 PureUNet 主要靠 DownBlock/UpBlock 构建
        self.conv = StdResBlock(dec_ch // 2 + skip_ch, out_ch, dropout_rate)

    def forward(self, x1, x2, target_size=None):
        x1 = self.up(x1)
        if target_size is not None:
            x1 = F.interpolate(x1, size=target_size, mode='bilinear', align_corners=False)
            x2 = F.interpolate(x2, size=target_size, mode='bilinear', align_corners=False)
        else:
            diffY = x2.size()[2] - x1.size()[2]; diffX = x2.size()[3] - x1.size()[3]
            if diffX != 0 or diffY != 0:
                x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=8, head_dim=-1):
        super().__init__()
        if head_dim == -1: head_dim = channels // num_heads
        if head_dim == 0: head_dim = 1
        self.transformer = SpatialTransformer(in_channels=channels, n_heads=num_heads, d_head=head_dim, depth=1, dropout=0.1)
    
    def forward(self, x, context=None):
        return self.transformer(x, context)

class PureUNet(nn.Module):
    """
    扩散模型专用的骨干网络 (保持原样使用 StdResBlock，避免破坏预训练权重结构)
    """
    def __init__(self, n_channels_in=2, n_channels_out=1, dropout_rate=0.0,
                 model_channels=32, channel_mult=(1, 2, 4, 4)):
        super(PureUNet, self).__init__()
        ch = model_channels
        mults = channel_mult
        
        self.inc = StdResBlock(n_channels_in, ch, dropout_rate)
        self.down1 = DownBlock(ch, ch * mults[1], dropout_rate)
        self.down2 = DownBlock(ch * mults[1], ch * mults[2], dropout_rate)
        self.attn2 = AttentionBlock(ch * mults[2])
        self.down3 = DownBlock(ch * mults[2], ch * mults[3], dropout_rate)
        self.attn3 = AttentionBlock(ch * mults[3])
        bottleneck_ch = ch * mults[3] * 2 
        self.down4 = DownBlock(ch * mults[3], bottleneck_ch, dropout_rate)
        self.attn4 = AttentionBlock(bottleneck_ch)
        self.bottleneck_dropout = nn.Dropout(dropout_rate)
        
        self.up1 = UpBlock(bottleneck_ch, ch * mults[3], ch * mults[3], dropout_rate)
        self.up_attn1 = AttentionBlock(ch * mults[3])
        self.up2 = UpBlock(ch * mults[3], ch * mults[2], ch * mults[2], dropout_rate)
        self.up_attn2 = AttentionBlock(ch * mults[2])
        self.up3 = UpBlock(ch * mults[2], ch * mults[1], ch * mults[1], dropout_rate)
        self.up_attn3 = AttentionBlock(ch * mults[1])
        self.up4 = UpBlock(ch * mults[1], ch, ch, dropout_rate)
        self.up_attn4 = AttentionBlock(ch)

        self.final_head = OutConv(ch, n_channels_out)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2); x3 = self.attn2(x3)
        x4 = self.down3(x3); x4 = self.attn3(x4)
        x5 = self.down4(x4); x5 = self.attn4(x5); x5 = self.bottleneck_dropout(x5)
        
        x = self.up1(x5, x4); x = self.up_attn1(x)
        x = self.up2(x, x3); x = self.up_attn2(x)
        x = self.up3(x, x2); x = self.up_attn3(x)
        x = self.up4(x, x1); x = self.up_attn4(x)
        return self.final_head(x)

class DiffusionSuperResolution(nn.Module):
    def __init__(self, n_channels_out=1, upscale_factor=4, dropout_rate=0.0,
                 timesteps=1000, beta_schedule='cosine',
                 use_bbdm=False, model_mean_type='pred_x0', model_var_type='fixed_small',
                 cond_channels=1): 
        super().__init__()
        self.upscale_factor = upscale_factor 
        self.dropout_rate = dropout_rate
        unet_in_channels = n_channels_out + cond_channels
        
        base_unet = PureUNet(
            n_channels_in=unet_in_channels,
            n_channels_out=n_channels_out, 
            dropout_rate=dropout_rate,
            model_channels=32,
            channel_mult=(1, 2, 4, 8)   # (1,2,4,4)→(1,2,4,8)：down3 128→256, bottleneck 256→512，解决深层信息瓶颈
        )
        print(f"初始化扩散模型 (Expanded版), dropout率: {dropout_rate}, Unet输入通道: {unet_in_channels}")
        self.conditioned_unet = ConditionedUNet(base_unet, upscale_factor=1) 
        self.diffusion = GaussianDiffusion(
            self.conditioned_unet, timesteps=timesteps, beta_schedule=beta_schedule,
            use_bbdm=use_bbdm, model_mean_type=model_mean_type, model_var_type=model_var_type
        )
        
    def forward(self, lr_image, **kwargs):
        kwargs.setdefault('verbose', False)
        return self.diffusion.super_resolution(lr_image, **kwargs)
    def super_resolution(self, *args, **kwargs): return self.diffusion.super_resolution(*args, **kwargs)
    def training_losses(self, batch, t=None):
        if isinstance(batch, dict): lr, hr = batch['lr'], batch['hr']
        else: lr, hr = batch[0], batch[1]
        if t is None: t = torch.randint(0, self.diffusion.timesteps, (hr.shape[0],), device=hr.device).long()
        return self.diffusion.p_losses(x_start=hr, t=t, lr_cond=lr)
    def update_sr_factor(self, new_factor): self.upscale_factor = int(new_factor); return self

# ==============================================================================
#  J-Net / NAFNet 核心组件 (用于新的 UNet)
#  目标：平滑、去网格、强残差学习
# ==============================================================================

class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class SCA(nn.Module):
    """Simplified Channel Attention"""
    def __init__(self, channel):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(channel, channel, 1, padding=0, bias=True)
    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y)
        return x * torch.sigmoid(y)

class NAFBlock(nn.Module):
    def __init__(self, c, dropout_rate=0.0):
        super().__init__()
        self.c = c
        self.norm1 = nn.LayerNorm(c) 
        self.conv1 = nn.Conv2d(c, c, 1) 
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, groups=c) 
        self.sg_conv = nn.Conv2d(c, c * 2, 1)
        self.sg = SimpleGate()
        self.conv3 = nn.Conv2d(c, c, 1)
        self.norm2 = nn.LayerNorm(c)
        self.conv4 = nn.Conv2d(c, c * 2, 1) 
        self.conv5 = nn.Conv2d(c, c, 1)
        self.sca = SCA(c)
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, x):
        identity = x
        x = x.permute(0, 2, 3, 1)
        x = self.norm1(x)
        x = x.permute(0, 3, 1, 2)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg_conv(x)
        x = self.sg(x)
        x = self.conv3(x)
        x = self.sca(x)
        x = self.dropout(x)
        y = identity + x * self.beta
        
        identity = y
        x = y.permute(0, 2, 3, 1)
        x = self.norm2(x)
        x = x.permute(0, 3, 1, 2)
        x = self.conv4(x)
        x = self.sg(x) 
        x = self.conv5(x)
        x = self.dropout(x)
        return identity + x * self.gamma

class ResBlock(NAFBlock):
    """wrapper 适配接口"""
    def __init__(self, in_channels, out_channels, dropout_rate=0.0):
        super().__init__(out_channels, dropout_rate)
        self.adapter = nn.Sequential(
             nn.Conv2d(in_channels, out_channels, 1),
             nn.SiLU() 
        ) if in_channels != out_channels else nn.Identity()
    def forward(self, x):
        x = self.adapter(x)
        return super().forward(x)

class DoubleConv(nn.Module):
    """
    Decoder 部分使用的平滑卷积块
    使用 GroupNorm + SiLU 保证平滑
    """
    def __init__(self, in_channels, out_channels, mid_channels=None, dropout_rate=0.0, use_norm=False):
        super().__init__()
        if not mid_channels: mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=get_group_num(mid_channels), num_channels=mid_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=get_group_num(out_channels), num_channels=out_channels),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate)
        )
    def forward(self, x): return self.double_conv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_rate=0.0, use_norm=False):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            # 改用 Stride=2 的卷积来下采样，保留更多信息
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1),
            ResBlock(in_channels, out_channels, dropout_rate)
        )
    def forward(self, x): return self.maxpool_conv(x)

class Up(nn.Module):
    def __init__(self, dec_ch, skip_ch, out_ch, dropout_rate=0.0, use_norm=False):
        super().__init__()
        self.hidden_ch = dec_ch // 2

        # === 回归 Bilinear ===
        # 配合 CELoss，Bilinear 不会产生明显的鱼鳞纹，且能提供自然的平滑度
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        
        self.up_conv = nn.Conv2d(dec_ch, self.hidden_ch, kernel_size=3, padding=1, bias=False)
        
        self.act = nn.SiLU(inplace=True) 
        self.conv = DoubleConv(self.hidden_ch + skip_ch, out_ch, dropout_rate=dropout_rate, use_norm=use_norm)

    def forward(self, x1, x2, target_size=None):
        x1 = self.upsample(x1)
        x1 = self.up_conv(x1)
        x1 = self.act(x1)
        
        if target_size is not None:
             # 统一使用 bilinear
             if x1.size()[-2:] != target_size:
                x1 = F.interpolate(x1, size=target_size, mode='bilinear', align_corners=False)
             if x2.size()[-2:] != target_size:
                x2 = F.interpolate(x2, size=target_size, mode='bilinear', align_corners=False)
        else:
            diffY = x2.size()[2] - x1.size()[2]
            diffX = x2.size()[3] - x1.size()[3]
            x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
            
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_channels_in=1, n_channels_out=1, bilinear=True, upscale_factor=1, dropout_rate=0.0, use_norm=True, **kwargs):
        super(UNet, self).__init__()
        self.n_channels_in = n_channels_in
        self.n_channels_out = n_channels_out
        self.dropout_rate = dropout_rate
        self.upscale_factor = upscale_factor

        base = 64
        print(f"初始化 UNet (Base={base}, Mode=Resize-Conv(Bilinear), NAFBlock)")
        
        self.inc = DoubleConv(n_channels_in, base, dropout_rate=dropout_rate, use_norm=use_norm)
        self.down1 = Down(base, base*2, dropout_rate=dropout_rate, use_norm=use_norm)
        self.down2 = Down(base*2, base*4, dropout_rate=dropout_rate, use_norm=use_norm)
        self.down3 = Down(base*4, base*8, dropout_rate=dropout_rate, use_norm=use_norm)
        self.down4 = Down(base*8, base*16, dropout_rate=dropout_rate, use_norm=use_norm)
        
        self.bottleneck_dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()
        
        self.up1 = Up(base*16, base*8, base*8, dropout_rate=dropout_rate, use_norm=use_norm)
        self.up2 = Up(base*8, base*4, base*4, dropout_rate=dropout_rate, use_norm=use_norm)
        self.up3 = Up(base*4, base*2, base*2, dropout_rate=dropout_rate, use_norm=use_norm)
        self.up4 = Up(base*2, base, base, dropout_rate=dropout_rate, use_norm=use_norm)
        
        # === Final Upscale 也改回 Bilinear ===
        self.final_upscale = None
        if upscale_factor > 1:
            layers = []
            current_scale = 1
            while current_scale < upscale_factor:
                layers.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)) 
                layers.append(nn.Conv2d(base, base, kernel_size=3, padding=1))
                layers.append(nn.SiLU(inplace=True))
                current_scale *= 2
            self.final_upscale = nn.Sequential(*layers)

        self.outc = nn.Conv2d(base, n_channels_out, kernel_size=1) 
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
                init.constant_(m.weight, 1); init.constant_(m.bias, 0)

    def forward(self, x, target_hr_size=None):
        # Base 插值建议用 bicubic 保持底图平滑，或者 nearest 保持像素感，这里选 bicubic 作为平滑基底
        if self.n_channels_in > self.n_channels_out:
            base = x[:, 0:1, :, :]
        else:
            base = x
        
        # === 修改建议 2: Base 插值改为 'nearest' 或 'bicubic' ===
        if target_hr_size is not None and base.shape[-2:] != target_hr_size:
            # 改为 bilinear
            base = F.interpolate(base, size=target_hr_size, mode='bilinear', align_corners=False)
            
        # 2. 网络前向传播
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x5 = self.bottleneck_dropout(x5)
        
        out = self.up1(x5, x4)
        out = self.up2(out, x3)
        out = self.up3(out, x2)
        out = self.up4(out, x1)
        
        if self.final_upscale is not None:
             out = self.final_upscale(out)
        
        logits = self.outc(out)
        
        # Logits 也需要保持锐度，如果有尺寸不匹配
        if target_hr_size is not None and logits.shape[-2:] != target_hr_size:
            # 改为 bilinear
            logits = F.interpolate(logits, size=target_hr_size, mode='bilinear', align_corners=False)
            
        # 3. 对齐并相加
        if base.shape[-2:] != logits.shape[-2:]:
             # 改为 bilinear
             base = F.interpolate(base, size=logits.shape[-2:], mode='bilinear', align_corners=False)
             
        return base + logits

class DilatedResidualBlock(nn.Module):
    def __init__(self, channels, dilation=1, dropout_rate=0.0):
        super().__init__()
        padding = int(dilation)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=padding, dilation=dilation, bias=True)
        self.act1 = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=padding, dilation=dilation, bias=True)
        self.act2 = nn.LeakyReLU(0.2, inplace=True)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.act1(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.act2(out)
        return residual + out

class UNet_4x_Progressive(nn.Module):
    """
    【注意】类名保持为 UNet_4x_Progressive 是为了兼容你的 main.py 调用，
    但实质上这已经是一个 Flat Dilated ResNet (扁平空洞残差网络)。
    
    架构特点：
    1. 无下采样 (No Pooling)，全程保持高分辨率。
    2. 使用空洞卷积 (Dilated Conv) 扩大感受野，捕捉稀疏点之间的联系。
    3. 全局残差学习 (Global Residual Learning)。
    """
    def __init__(self, n_channels_in=1, n_channels_out=1, dropout_rate=0.0, **kwargs):
        super(UNet_4x_Progressive, self).__init__()
        self.upscale_factor = 1 # ✅ 新增：默认设置为 1 (因为是扁平网络)
        
        # 内部特征通道数 (可以根据显存大小调整，64是标准)
        n_feats = 64
        # 网络的深度 (残差块数量)
        n_resblocks = 16 
        
        print(f"初始化 Flat Dilated ResNet 模型 (去网格模式)")

        # === 1. 头部 (Head) ===
        # 将输入映射到特征空间
        self.head = nn.Conv2d(n_channels_in, n_feats, kernel_size=3, padding=1, bias=True)

        # === 2. 身体 (Body) - 混合空洞率 ===
        # 使用不同的空洞率序列来覆盖不同的尺度
        # 例如: 1, 2, 4, 8, 4, 2, 1... 循环
        blocks = []
        dilations = [1, 2, 4, 8] # 周期性空洞率
        for i in range(n_resblocks):
            current_dilation = dilations[i % len(dilations)]
            blocks.append(DilatedResidualBlock(n_feats, dilation=current_dilation, dropout_rate=dropout_rate))
        
        self.body = nn.Sequential(*blocks)

        # === 【新增】平滑层 (Smoothing Block) ===
        # 连续两个 d=1 的普通卷积，用于混合特征，消除棋盘格
        self.smooth = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # === 3. 尾部 (Tail) ===
        # 将特征映射回圖像空間 (1通道)
        self.tail = nn.Conv2d(n_feats, n_channels_out, kernel_size=3, padding=1, bias=True)

        # 归一化统计量 (保留以防加载报错)
        self.register_buffer("global_sqrt_max", torch.tensor(0.0))
        self.register_buffer("global_max_intensity", torch.tensor(0.0))
        self.register_buffer("res_gamma", torch.tensor(1.0)) # 用于控制残差权重的参数

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # 使用 Kaiming 初始化，更有利于深层网络收敛
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x, target_hr_size=None):
        # 1. 提取基础图像 (Base)
        base = x[:, 0:1, :, :] 

        # 2. 网络主体前向传播
        out = self.head(x)
        out = self.body(out)
        
        # === 应用平滑层 ===
        out = self.smooth(out)
        
        out = self.tail(out) 

        # === 【最终修正版】 ===
        # 1. 去掉 tanh：允许残差超过 1.0，解决"不够亮"的问题
        # 2. 加上 0.1 缩放：防止初始化时波动太大导致 NaN (必加！)
        final_output = base + out * 0.1 
        
        # 3. 修改：移除训练时的硬截断，防止梯度死区
        # 训练时允许轻微超出 [-1, 1]，让 Loss 函数去约束它，而不是强行切断梯度
        if not self.training:
             final_output = torch.clamp(final_output, -1.0, 1.0)
        
        # 裁剪逻辑
        if target_hr_size is not None:
             if final_output.shape[-2:] != target_hr_size:
                final_output = final_output[..., :target_hr_size[0], :target_hr_size[1]]

        return final_output

    def update_sr_factor(self, factor):
        pass
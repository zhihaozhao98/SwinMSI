# models 包的初始化文件 (已更新)

# 从 unet.py 导入核心模型和组件
from .unet import (
    DiffusionSuperResolution,
    PureUNet,
    ResBlock,
    DownBlock,
    UpBlock,
    AttentionBlock,
    OutConv
)

# 从 attention.py 导入关键的注意力组件
from .attention import (
    SpatialTransformer,
    CrossAttention
)

# 从 discriminator.py 导入 GAN 判别器 (2026-04-17 新增, 用于 --gan 训练模式)
from .discriminator import (
    UNetDiscriminatorSN,
    build_discriminator,
)

# 指定包的公共API
__all__ = [
    # --- 顶层模型 ---
    'DiffusionSuperResolution',

    # --- U-Net 骨干和构建模块 ---
    'PureUNet',
    'ResBlock',
    'DownBlock',
    'UpBlock',
    'OutConv',

    # --- 注意力机制关键组件 ---
    'AttentionBlock',
    'SpatialTransformer',
    'CrossAttention',

    # --- GAN 判别器 ---
    'UNetDiscriminatorSN',
    'build_discriminator',
]
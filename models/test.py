import os, sys
# 把项目根目录和脚本所在目录放到 sys.path 前端，避免运行时找不到本地模块（如 config.py）
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

# 在导入 torch/numpy 等会触发 OpenMP 的库之前设置环境变量，避免多次初始化的错误提示
# 说明：KMP_DUPLICATE_LIB_OK=True 可作为临时回退方案；若系统允许，推荐只保留单一OpenMP运行时以彻底解决
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'True')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
# 可选提示，便于诊断
print("[env] OpenMP/MKL env set: KMP_DUPLICATE_LIB_OK=True, OMP_NUM_THREADS=1, MKL_THREADING_LAYER=SEQUENTIAL")

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
from unet import UNet_4x_Progressive

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. 加载模型 (请替换为你最新的 checkpoint 路径)
model_path = r"D:\metaspace data\all\1-peak picking\UNet\64LRpatch+0.5mae+0.5ssim+1grad+channel_sqrt\unet_superres_x4_best.pth"
# 注意：你需要确保 config 中的 dropout_rate 等参数与训练时一致，否则加载会报错
# 这里假设你用的 c=64, dropout=0.0 (上一轮的配置)
model = UNet_4x_Progressive(n_channels_in=1, n_channels_out=1, dropout_rate=0.0).to(DEVICE)

# --- 新增：更鲁棒的 checkpoint 解析与加载函数 ---
def _filter_state_dict_for_model(state_dict, model):
    """移除 module. 前缀，按 key 存在性与形状做过滤，返回一个兼容的 state_dict"""
    model_sd = model.state_dict()
    filtered = {}
    for k, v in state_dict.items():
        k2 = k[7:] if k.startswith("module.") else k
        if k2 in model_sd and hasattr(v, "shape") and v.shape == model_sd[k2].shape:
            filtered[k2] = v
    return filtered

try:
    checkpoint = torch.load(model_path, map_location=DEVICE)
    # 支持多种封装形式
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            sd = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            sd = checkpoint['state_dict']
        elif 'state' in checkpoint and isinstance(checkpoint['state'], dict):
            sd = checkpoint['state']
        else:
            sd = checkpoint  # 可能就是 state_dict 或 包含其他键（如 config）
    else:
        sd = checkpoint

    # 如果 sd 看起来不是纯 state_dict（包含 unexpected keys），尝试直接从其中提取 dict 部分
    if not isinstance(sd, dict):
        raise RuntimeError("checkpoint 内容不是 dict，无法直接加载 state_dict")

    # 先尝试严格加载（如果完全匹配会成功）
    try:
        model.load_state_dict(sd, strict=True)
        print("模型加载成功 (strict=True)")
    except Exception as e_strict:
        print(f"严格加载失败: {e_strict}\n尝试兼容性加载 (过滤无效键/按形状匹配)...")
        filtered = _filter_state_dict_for_model(sd, model)
        inc = model.load_state_dict(filtered, strict=False)
        print("兼容加载完成 (strict=False)")
        print(f"  • 缺失键数量: {len(inc.missing_keys)}, 示例: {inc.missing_keys[:5]}")
        print(f"  • 意外键数量: {len(inc.unexpected_keys)}, 示例: {inc.unexpected_keys[:5]}")
        if len(inc.missing_keys) > 0:
            print("注意: 如果缺失关键参数，模型行为可能与训练时不同，请确认使用了正确的 checkpoint / model config")
    print("模型加载流程结束")
except Exception as e:
    import traceback
    print(f"模型加载失败: {e}")
    traceback.print_exc()
    sys.exit(1)

model.eval()

# 2. 模拟一个输入 LR Patch (或者读取真实图片)
# 这里我们用随机数模拟，或者你可以加载 input_file_19.png 的一部分
# 为了方便，我们直接造一个有纹理的假数据
img_size = 64
x, y = np.meshgrid(np.arange(img_size), np.arange(img_size))
# 造一个有条纹的 LR 图
lr_np = np.sin(x/2) + np.cos(y/2) 
lr_tensor = torch.from_numpy(lr_np).float().unsqueeze(0).unsqueeze(0).to(DEVICE)

# 3. 推理
with torch.no_grad():
    # 获取模型的最终输出 (SR)
    sr_pred = model(lr_tensor)
    
    # 获取双三次插值结果 (Bicubic Baseline)
    # 注意：模型内部也有这一步，我们手动复现一下
    # 使用 bicubic + align_corners=False (与模型一致)
    sr_bicubic = F.interpolate(lr_tensor, scale_factor=4, mode='bicubic', align_corners=False)

    # 4. 计算 Delta (模型到底学到了什么?)
    # Delta = SR_Pred - Bicubic
    delta = sr_pred - sr_bicubic

# 5. 可视化
plt.figure(figsize=(15, 5))

# 显示 Bicubic (基准)
plt.subplot(1, 3, 1)
plt.title("Baseline: Bicubic Interpolation")
plt.imshow(sr_bicubic.squeeze().cpu().numpy(), cmap='hot')
plt.colorbar()

# 显示 SR Prediction (模型输出)
plt.subplot(1, 3, 2)
plt.title("Model Output (SR)")
plt.imshow(sr_pred.squeeze().cpu().numpy(), cmap='hot')
plt.colorbar()

# 显示 Delta (差值 - 核心证据)
plt.subplot(1, 3, 3)
delta_np = delta.squeeze().cpu().numpy()
plt.title(f"Delta (Model - Bicubic)\nMax: {delta_np.max():.2e}, Min: {delta_np.min():.2e}")
plt.imshow(delta_np, cmap='seismic') # seismic 红蓝图适合看正负差值
plt.colorbar()

plt.tight_layout()
plt.savefig("debug_delta_analysis.png")
print("分析图已保存为 debug_delta_analysis.png")

# 打印统计信息
print(f"Bicubic Range: [{sr_bicubic.min():.4f}, {sr_bicubic.max():.4f}]")
print(f"Model SR Range: [{sr_pred.min():.4f}, {sr_pred.max():.4f}]")
print(f"Delta Range:    [{delta.min():.6f}, {delta.max():.6f}]")
print(f"Delta Mean Abs: {delta.abs().mean():.6f}")

if delta.abs().max() < 0.01:
    print("\n【结论】实锤了！Delta 几乎为 0。模型确实'躺平'了，完全依赖 Residual 连接。")
    print("建议方案：必须改变训练数据的下采样方式 (PSF -> Bicubic/Average)，或者极大幅度提高 Gradient Loss。")
else:
    print("\n【结论】Delta 有值，说明模型尝试了修改。如果图依然糊，说明它学到的修改是错误的（可能是噪声）。")
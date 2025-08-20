# 手动验证单个文件
from imzml_processing import load_imzml_to_cube
from pyimzml.ImzMLParser import ImzMLParser
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

hr_path = "D:/metaspace data/test/1-peak picking/2025_01_15_lipidoscreen1bis_norharmane_neg-total ion count.imzML"
lr_path = "D:/metaspace data/test/1-peak picking/downsampled-2-skip/2025_01_15_lipidoscreen1bis_norharmane_neg-total ion count_downsampled_2_skip.imzML"

# 1. 读取所有m/z
parser = ImzMLParser(hr_path)
all_mzs = []
for idx, (x, y, z) in enumerate(parser.coordinates):
    mzs, _ = parser.getspectrum(idx)
    all_mzs.extend(mzs)
all_mzs = np.array(sorted(set(all_mzs)))
print(f"总共m/z通道数: {len(all_mzs)}")

# 1.1 分箱（binning），误差为0.05Da
bin_width = 0.05
mz_min = all_mzs.min()
mz_max = all_mzs.max()
bins = np.arange(mz_min, mz_max + bin_width, bin_width)
bin_centers = bins[:-1] + bin_width / 2

# 2. 统计每个bin的总信号强度（仅统计，不提取cube，加速！）
print("统计每个m/z bin的总信号强度（仅统计，不提取cube）...")
# bin_sums = np.zeros(len(bin_centers))
# for idx, mz in enumerate(all_mzs):
#     bin_idx = int((mz - mz_min) // bin_width)
#     if 0 <= bin_idx < len(bin_sums):
#         bin_sums[bin_idx] += 1  # 这里只是计数，如需强度请用实际强度替换1

# 如果你想统计强度而不是计数，需要用pyimzML遍历所有像素点的谱，累加强度到bin_sums
# 下面是更精确的强度统计（会比计数慢，但比load_imzml_to_cube快很多）：
bin_sums = np.zeros(len(bin_centers))
for idx, (x, y, z) in tqdm(enumerate(parser.coordinates), total=len(parser.coordinates), desc="遍历像素点统计bin强度"):
    mzs, intensities = parser.getspectrum(idx)
    bin_indices = ((mzs - mz_min) // bin_width).astype(int)
    for bidx, inten in zip(bin_indices, intensities):
        if 0 <= bidx < len(bin_sums):
            bin_sums[bidx] += inten

# 3. 选出信号最强的10个bin中心
top10_indices = np.argsort(bin_sums)[-10:][::-1]
top10_mzs = [bin_centers[i] for i in top10_indices]
print("信号最强的10个bin中心m/z:", top10_mzs)

# 打印分箱的m/z范围和top10 bin的实际范围
print(f"分箱m/z范围: {mz_min:.4f} - {mz_max:.4f}, bin宽度: {bin_width}")
print(f"top10_mzs: {top10_mzs}")

# 4. 只对top10_mzs提取cube并可视化
cube, _, _ = load_imzml_to_cube(hr_path, top10_mzs)
if cube is None:
    print("cube加载失败")
    exit(1)

# HR单独成像（带强度标尺）
plt.figure(figsize=(20, 8))
for i, mz in enumerate(top10_mzs):
    plt.subplot(2, 5, i+1)
    im = plt.imshow(cube[:, :, i], cmap='hot')
    plt.title(f"HR m/z={mz:.2f}")
    plt.axis('off')
    plt.colorbar(im, fraction=0.046, pad=0.04)
plt.suptitle("Top 10 HR Ion Images")
plt.tight_layout()
plt.show()

lr_cube, _, _ = load_imzml_to_cube(lr_path, top10_mzs)

# 检查文件是否加载成功
if cube is None:
    print(f"HR文件加载失败: {hr_path}")
    exit(1)
if lr_cube is None:
    print(f"LR文件加载失败: {lr_path}")
    exit(1)

print(f"reference_mzs长度: {len(top10_mzs)}")
print(f"reference_mzs内容: {top10_mzs}")

# 批量画出前十个HR-LR对（每个m/z一行，左HR右LR，带强度标尺）
plt.figure(figsize=(10, 24))
for i, mz in enumerate(top10_mzs):
    # HR
    plt.subplot(len(top10_mzs), 2, 2*i+1)
    im1 = plt.imshow(cube[:, :, i], cmap='hot')
    plt.title(f"HR m/z={mz:.2f}")
    plt.axis('off')
    plt.colorbar(im1, fraction=0.046, pad=0.04)
    # LR
    plt.subplot(len(top10_mzs), 2, 2*i+2)
    im2 = plt.imshow(lr_cube[:, :, i], cmap='hot')
    plt.title(f"LR m/z={mz:.2f}")
    plt.axis('off')
    plt.colorbar(im2, fraction=0.046, pad=0.04)
plt.suptitle("Top 10 HR-LR Ion Image Pairs", fontsize=16)
plt.tight_layout()
plt.show()

# 检查相同通道
channel_idx = 3  # 如果top10_mzs只有一个元素，索引只能为0
if cube.shape[2] <= channel_idx or lr_cube.shape[2] <= channel_idx:
    print(f"通道索引超出范围，当前cube通道数: HR={cube.shape[2]}, LR={lr_cube.shape[2]}, channel_idx={channel_idx}")
    exit(1)

plt.figure(figsize=(15, 6))
plt.subplot(131)
plt.imshow(cube[:, :, channel_idx])
plt.title("Original HR")

plt.subplot(132)
plt.imshow(lr_cube[:, :, channel_idx])
plt.title("Downsampled LR")

# 创建理想的LR (HR下采样)
from skimage.transform import resize
ideal_lr = resize(cube[:, :, channel_idx], 
                  (lr_cube.shape[0], lr_cube.shape[1]), 
                  anti_aliasing=True)

plt.subplot(133)
plt.imshow(ideal_lr)
plt.title("Ideal LR from HR")
plt.show()

# 自动化对齐检查与可视化（增强版：自动填充到可比对的尺寸）
from skimage.transform import resize

def pad_to_shape(arr, target_shape):
    """将二维数组arr填充到target_shape（右下角补零）"""
    h, w = arr.shape
    target_h, target_w = target_shape
    pad_h = max(0, target_h - h)
    pad_w = max(0, target_w - w)
    return np.pad(arr, ((0, pad_h), (0, pad_w)), mode='constant')

def check_and_visualize_alignment(hr_patch, lr_patch, factor=2, show=True, allow_auto_pad=True):
    """
    自动检查HR/LR patch对齐，并可视化对齐效果。
    - hr_patch: 高分辨率patch (H, W)
    - lr_patch: 低分辨率patch (h, w)
    - factor: 下采样因子
    - allow_auto_pad: 是否自动填充到可比较区域
    """
    h_hr, w_hr = hr_patch.shape
    h_lr, w_lr = lr_patch.shape
    target_h_hr = h_lr * factor
    target_w_hr = w_lr * factor

    # 自动填充到可比较的区域
    if (h_hr != target_h_hr or w_hr != target_w_hr) and allow_auto_pad:
        # 填充HR到target_h_hr, target_w_hr
        hr_patch = pad_to_shape(hr_patch, (target_h_hr, target_w_hr))
        # 填充LR到h_hr//factor, w_hr//factor
        lr_patch = pad_to_shape(lr_patch, (target_h_hr // factor, target_w_hr // factor))
        h_hr, w_hr = hr_patch.shape
        h_lr, w_lr = lr_patch.shape
        print(f"[自动填充] HR({h_hr},{w_hr}), LR({h_lr},{w_lr}), factor={factor}")

    assert h_hr == h_lr * factor and w_hr == w_lr * factor, \
        f"HR({h_hr},{w_hr})不是LR({h_lr},{w_lr})的{factor}倍"

    # 上采样LR到HR尺寸
    lr_upsampled = resize(lr_patch, (h_hr, w_hr), order=1, anti_aliasing=True, preserve_range=True)

    # 归一化到相同强度范围后再计算差异和显示
    hr_norm = (hr_patch - np.min(hr_patch)) / (np.max(hr_patch) - np.min(hr_patch) + 1e-8)
    lr_norm = (lr_upsampled - np.min(lr_upsampled)) / (np.max(lr_upsampled) - np.min(lr_upsampled) + 1e-8)
    diff = hr_norm - lr_norm

    # 仅对有效区域计算MSE和显示差异（忽略填充区域）
    mask_hr = hr_patch > 0
    mask_lr = lr_upsampled > 0
    mask = mask_hr | mask_lr
    if np.sum(mask) > 0:
        mse = np.mean((hr_norm[mask] - lr_norm[mask]) ** 2)
    else:
        mse = np.mean((hr_norm - lr_norm) ** 2)

    if show:
        plt.figure(figsize=(15, 4))
        plt.subplot(1, 3, 1)
        plt.imshow(hr_norm, cmap='gray')
        plt.title("HR Patch (norm)")
        plt.axis('off')
        plt.subplot(1, 3, 2)
        plt.imshow(lr_norm, cmap='gray')
        plt.title("LR Upsampled to HR size (norm)")
        plt.axis('off')
        plt.subplot(1, 3, 3)
        diff_show = np.copy(diff)
        diff_show[~mask] = 0
        plt.imshow(diff_show, cmap='bwr', vmin=-1, vmax=1)
        plt.title("Difference (HR - LR_upsampled, norm)")
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    print(f"自动对齐检查: HR/LR空间尺寸严格对应, 有效区域归一化MSE={mse:.6f}")

# 示例：对前3个通道做自动化对齐检查
for i in range(min(3, cube.shape[2])):
    print(f"\n--- 自动对齐检查: m/z={top10_mzs[i]:.4f} ---")
    check_and_visualize_alignment(cube[:, :, i], lr_cube[:, :, i], factor=2, show=True, allow_auto_pad=True)
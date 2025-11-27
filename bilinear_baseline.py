# 双线性插值(Bilinear Interpolation)超分辨率基线
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import gc
import sys
from tkinter import filedialog, Tk, messagebox, simpledialog
import matplotlib.pyplot as plt

from pyimzml.ImzMLParser import ImzMLParser
from pyimzml.ImzMLWriter import ImzMLWriter

# 尝试加载与原脚本共享的加载函数
try:
    from data_utils.imzml_processing import load_imzml_to_cube
except ImportError:
    raise ImportError("缺少 data_utils.imzml_processing，请确保与原推理脚本相同的环境。")

# ================= 基础工具函数 =================
def bin_mzs(mz_array, bin_width=0.01):
    return np.round(mz_array / bin_width) * bin_width

# 新增：SSIM备用实现（与推理脚本一致）
def _box_filter_numpy(img, k=11):
    """用零填充做 k x k 的均值滤波。优先用 scipy，否则用 numpy 实现。"""
    try:
        from scipy.signal import convolve2d
        kernel = np.ones((k, k), dtype=np.float64) / (k * k)
        return convolve2d(img, kernel, mode='same', boundary='fill', fillvalue=0)
    except Exception:
        try:
            from scipy.ndimage import uniform_filter
            return uniform_filter(img, size=k, mode='constant', cval=0.0)
        except Exception:
            pad = k // 2
            img_p = np.pad(img, pad, mode='constant', constant_values=0.0)
            S = img_p.cumsum(axis=0).cumsum(axis=1)
            H, W = img.shape
            i1 = np.arange(k - 1, k - 1 + H)[:, None]
            j1 = np.arange(k - 1, k - 1 + W)[None, :]
            i0 = i1 - k
            j0 = j1 - k
            A = S
            def S_get(ii, jj):
                mask = (ii >= 0) & (jj >= 0)
                out = np.zeros_like(ii, dtype=A.dtype)
                ii_pos = np.clip(ii, 0, A.shape[0] - 1)
                jj_pos = np.clip(jj, 0, A.shape[1] - 1)
                out[mask] = A[ii_pos[mask], jj_pos[mask]]
                return out
            sum_win = S_get(i1, j1) - S_get(i0, j1) - S_get(i1, j0) + S_get(i0, j0)
            return sum_win / (k * k)

# 替换：评价指标实现（与推理脚本完全一致，含SSIM多重回退）
def calculate_metrics(original, prediction, mask=None):
    """
    计算图像质量评估指标: PSNR, SSIM, MAE, MSE
    说明：仅做非负裁剪（prediction < 0 → 0），不使用任何“爆炸”或像素剔除逻辑；
          与模型推理脚本 apply_superres_unet.py 中的实现保持一致，以保证可公平对比。
    """
    original = np.asarray(original, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if original.shape != prediction.shape:
        raise ValueError("original 和 prediction 的形状必须相同")

    orig_max = float(np.max(original)) if np.max(original) > 0 else 1.0
    prediction_clipped = np.maximum(prediction, 0.0)

    orig_norm = original / (orig_max + 1e-12)
    pred_norm = prediction_clipped / (orig_max + 1e-12)

    if mask is None:
        mask = (original > 0) | (prediction > 0)
    mask = np.asarray(mask, dtype=bool)

    if not np.any(mask):
        return {'psnr': 0.0, 'ssim': 0.0, 'mae': float('inf'), 'mse': float('inf')}

    orig_valid = original[mask]
    pred_valid = prediction_clipped[mask]
    mse = np.mean((orig_valid - pred_valid) ** 2)
    mae = np.mean(np.abs(orig_valid - pred_valid))
    max_val = orig_max
    psnr = 20 * np.log10(max_val) - 10 * np.log10(mse) if mse > 0 else float('inf')

    ssim_value = None
    try:
        import torch
        import torch.nn.functional as F
        a = torch.from_numpy(pred_norm).unsqueeze(0).unsqueeze(0).float()
        b = torch.from_numpy(orig_norm).unsqueeze(0).unsqueeze(0).float()
        C1 = (0.01 * 1) ** 2
        C2 = (0.03 * 1) ** 2

        mu_x = F.avg_pool2d(a, kernel_size=11, stride=1, padding=5)
        mu_y = F.avg_pool2d(b, kernel_size=11, stride=1, padding=5)

        mu_x_sq = mu_x * mu_x
        mu_y_sq = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x_sq = F.avg_pool2d(a * a, kernel_size=11, stride=1, padding=5) - mu_x_sq
        sigma_y_sq = F.avg_pool2d(b * b, kernel_size=11, stride=1, padding=5) - mu_y_sq
        sigma_xy = F.avg_pool2d(a * b, kernel_size=11, stride=1, padding=5) - mu_xy

        ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / ((mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2))
        ssim_map_np = ssim_map.squeeze().cpu().numpy()
        ssim_value = float(np.mean(ssim_map_np[mask]))
    except Exception:
        try:
            mu_x = _box_filter_numpy(pred_norm, k=11)
            mu_y = _box_filter_numpy(orig_norm, k=11)

            mu_x_sq = mu_x * mu_x
            mu_y_sq = mu_y * mu_y
            mu_xy = mu_x * mu_y

            sigma_x_sq = _box_filter_numpy(pred_norm * pred_norm, k=11) - mu_x_sq
            sigma_y_sq = _box_filter_numpy(orig_norm * orig_norm, k=11) - mu_y_sq
            sigma_xy = _box_filter_numpy(pred_norm * orig_norm, k=11) - mu_xy

            C1 = (0.01 * 1) ** 2
            C2 = (0.03 * 1) ** 2

            numerator = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
            denominator = (mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2)
            with np.errstate(divide='ignore', invalid='ignore'):
                ssim_map = np.where(denominator == 0, 0.0, numerator / denominator)

            ssim_value = float(np.mean(ssim_map[mask]))
        except Exception:
            try:
                from skimage.metrics import structural_similarity as ssim_func
                res = ssim_func(orig_norm, pred_norm, data_range=1.0, channel_axis=None)
                # skimage may return either a scalar score or (score, diff); handle both
                if isinstance(res, tuple) or (hasattr(res, "__len__") and not isinstance(res, (float, np.floating))):
                    ssim_value = float(res[0])
                else:
                    ssim_value = float(res)
            except Exception:
                ssim_value = 0.0

    return {'psnr': psnr, 'ssim': ssim_value, 'mae': mae, 'mse': mse}

def evaluate_hr_cube(hr_cube, original_hr_cube):
    h, w, c = hr_cube.shape
    oh, ow, oc = original_hr_cube.shape
    if (h, w, c) != (oh, ow, oc):
        print(f"警告：HR维度({h}x{w}x{c})与原始HR维度({oh}x{ow}x{oc})不匹配，已裁剪对齐")
        min_h, min_w, min_c = min(h, oh), min(w, ow), min(c, oc)
        hr_cube = hr_cube[:min_h, :min_w, :min_c]
        original_hr_cube = original_hr_cube[:min_h, :min_w, :min_c]
        h, w, c = hr_cube.shape
    channel_metrics = []
    for i in tqdm(range(c), desc="评估通道"):
        pred = hr_cube[:, :, i]
        orig = original_hr_cube[:, :, i]
        mask = (pred > 0) | (orig > 0)
        metrics = calculate_metrics(orig, pred, mask)
        channel_metrics.append(metrics)
    avg = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0}
    valid = 0
    for m in channel_metrics:
        if m['psnr'] > 0:
            for k in avg:
                avg[k] += m[k]
            valid += 1
    if valid > 0:
        for k in avg:
            avg[k] /= valid
    return {
        'average_metrics': avg,
        'channel_metrics': channel_metrics,
        'valid_channels': valid,
        'total_channels': c
    }

def plot_channel_metrics(channel_metrics, output_path, method='bilinear'):
    psnr_all = [m['psnr'] for m in channel_metrics if m['psnr'] > 0]
    ssim_all = [m['ssim'] for m in channel_metrics if m['ssim'] > 0]
    mae_all = [m['mae'] for m in channel_metrics if np.isfinite(m['mae'])]
    mse_all = [m['mse'] for m in channel_metrics if np.isfinite(m['mse'])]
    fig, axes = plt.subplots(1, 4, figsize=(20, 6))
    fig.suptitle(f'{method.capitalize()} Baseline Channel Metrics', fontsize=16)
    def _v(ax, data, title, ylabel):
        v = ax.violinplot([data], showmeans=True, showmedians=True)
        ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xticks([1]); ax.set_xticklabels(['All'])
        ax.grid(alpha=0.3)
        if data:
            ax.text(0.05, 0.95, f'Avg: {np.mean(data):.4f}', transform=ax.transAxes, va='top', fontsize=9)
    _v(axes[0], psnr_all, 'PSNR', 'PSNR(dB)')
    _v(axes[1], ssim_all, 'SSIM', 'SSIM')
    _v(axes[2], mae_all, 'MAE', 'MAE')
    _v(axes[3], mse_all, 'MSE', 'MSE')
    plt.tight_layout()
    out = output_path.replace('.imzML', f'_{method}_metrics.png')
    plt.savefig(out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"指标分布图已保存: {out}")

def save_imzml(hr_cube, reference_mzs, output_path, original_imzml_path, method='bilinear'):
    h, w, c = hr_cube.shape
    print(f"保存{method} SR结果: {h}x{w}, 通道={c}")
    parser = ImzMLParser(original_imzml_path)
    coords = np.array(parser.coordinates)
    min_x = int(np.min(coords[:, 0]))
    min_y = int(np.min(coords[:, 1]))
    with ImzMLWriter(output_path, mz_dtype=np.float64, intensity_dtype=np.float32, mode="processed") as writer:
        for y in tqdm(range(h), desc="写入行"):
            for x in range(w):
                pixel = hr_cube[y, x, :]
                nz = np.where(pixel > 1e-4)[0]
                if len(nz) > 0:
                    mzs = reference_mzs[nz].astype(np.float64)
                    ints = pixel[nz].astype(np.float32)
                    writer.addSpectrum(mzs, ints, (min_x + x, min_y + y, 1))
                else:
                    writer.addSpectrum(
                        np.array([reference_mzs[0]], dtype=np.float64),
                        np.array([1e-6], dtype=np.float32),
                        (min_x + x, min_y + y, 1)
                    )
    print(f"坐标映射: (0,0)->({min_x},{min_y}) , ({w-1},{h-1})->({min_x+w-1},{min_y+h-1})")

# ================= 双线性插值核心 =================
def bilinear_upsample(lr_cube, scale_factor, device=None, channel_batch=8, method='bilinear'):
    # 允许传入 str ('cpu'/'cuda') 或 torch.device；统一为 torch.device 使用
    if isinstance(device, str):
        device = torch.device(device if (device == 'cuda' and torch.cuda.is_available()) else 'cpu')
    elif device is None:
        device = torch.device('cpu')

    H, W, C = lr_cube.shape
    outH, outW = H * scale_factor, W * scale_factor
    hr_cube = np.zeros((outH, outW, C), dtype=np.float32)
    desc = f"上采样批次({method})"
    for start in tqdm(range(0, C, channel_batch), desc=desc):
        end = min(start + channel_batch, C)
        batch = lr_cube[:, :, start:end]  # (H,W,B)
        t = torch.from_numpy(batch.transpose(2,0,1)).unsqueeze(1).to(device)  # (B,1,H,W)
        with torch.no_grad():
            if method == 'bicubic':
                up = F.interpolate(t, size=(outH, outW), mode='bicubic', align_corners=False)
            else:
                up = F.interpolate(t, size=(outH, outW), mode='bilinear', align_corners=False)
        up_np = up.squeeze(1).cpu().numpy().transpose(1,2,0)  # (outH,outW,B)
        hr_cube[:, :, start:end] = up_np
        del t, up, up_np
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    return hr_cube

# ================= 参数与流程 =================
def parse_args():
    p = argparse.ArgumentParser(description="双线性/Bicubic 插值 MSI 超分辨率基线评估")
    p.add_argument('--input', type=str, help='输入LR imzML路径')
    p.add_argument('--original_hr', type=str, help='原始HR imzML路径(用于评估)')
    p.add_argument('--ref_mz', type=str, help='参考m/z数组npy文件(可选)')
    p.add_argument('--output', type=str, help='输出双线性SR imzML路径')
    p.add_argument('--scale_factor', type=int, default=4, help='放大倍数(整数)')
    p.add_argument('--bin_width', type=float, default=0.01, help='自动提取m/z时的bin宽度')
    p.add_argument('--max_mzs', type=int, default=10000, help='最大m/z通道数限制')
    p.add_argument('--device', type=str, default='cuda', choices=['cuda','cpu'], help='设备')
    p.add_argument('--method', type=str, default='bilinear', choices=['bilinear','bicubic'], help='上采样方法(默认: bilinear)')
    if len(sys.argv) > 1:
        args = p.parse_args()
        required = ['input','original_hr','output','ref_mz']  # 加入 ref_mz
        miss = [r for r in required if getattr(args, r) is None]
        if miss:
            p.error("缺少必要参数: " + ', '.join('--'+m for m in miss))
        return args
    # GUI 模式
    print("GUI模式: 逐步选择文件")
    args = p.parse_args([])
    root = Tk(); root.withdraw()
    args.input = filedialog.askopenfilename(title="选择LR imzML文件", filetypes=[("imzML文件","*.imzML")])
    if not args.input: sys.exit(0)
    args.original_hr = filedialog.askopenfilename(title="选择原始HR imzML文件(用于评估)", filetypes=[("imzML文件","*.imzML")])
    if not args.original_hr: sys.exit(0)
    args.ref_mz = filedialog.askopenfilename(title="选择参考m/z数组文件(.npy)", filetypes=[("NumPy数组","*.npy")])
    if not args.ref_mz:
        print("未选择参考m/z数组文件，程序退出")
        sys.exit(0)
    args.output = filedialog.asksaveasfilename(title="保存SR结果imzML文件", defaultextension=".imzML", filetypes=[("imzML文件","*.imzML")])
    if not args.output: sys.exit(0)
    sf = simpledialog.askinteger("放大倍数", "请输入放大倍数(整数, >=2)", initialvalue=4, minvalue=2, maxvalue=16)
    if sf: args.scale_factor = sf

    # 新增：GUI 交互选择上采样方法（为方便 VSCode 直接运行）
    method_choice = simpledialog.askstring("上采样方法", "请选择上采样方法 (输入 bilinear 或 bicubic)", initialvalue='bilinear')
    if method_choice is None:
        method_choice = 'bilinear'
    method_choice = method_choice.strip().lower()
    if method_choice not in ['bilinear', 'bicubic']:
        messagebox.showwarning("无效选择", "无效方法，已默认使用 bilinear")
        method_choice = 'bilinear'
    args.method = method_choice

    root.destroy()
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"选择完成: LR={args.input}\nHR={args.original_hr}\nref_mz={args.ref_mz}\n输出={args.output}\nscale_factor={args.scale_factor}\n设备={args.device}\nmethod={args.method}")
    return args

def extract_reference_mzs(input_path, bin_width, max_mzs):
    print("自动提取参考 m/z ...")
    parser = ImzMLParser(input_path)
    coords = parser.coordinates
    total = len(coords)
    sample_n = min(total, 8000)
    indices = np.linspace(0, total-1, sample_n, dtype=int)
    sample_set = set()
    for i in tqdm(indices, desc="采样m/z"):
        mzs,_ = parser.getspectrum(i)
        binned = bin_mzs(mzs, bin_width)
        sample_set.update(binned)
    sample_arr = np.array(sorted(sample_set))
    est_total = len(sample_arr) * (total / sample_n)
    print(f"采样唯一m/z={len(sample_arr)}, 估计总唯一≈{int(est_total)}")
    # 全量遍历
    all_mzs = set()
    for i in tqdm(range(total), desc="遍历全量m/z+binning"):
        mzs,_ = parser.getspectrum(i)
        binned = bin_mzs(mzs, bin_width)
        all_mzs.update(binned)
        if (i+1) % 2500 == 0:
            gc.collect()
    all_arr = np.array(sorted(all_mzs))
    if len(all_arr) > max_mzs:
        idx = np.linspace(0, len(all_arr)-1, max_mzs, dtype=int)
        all_arr = all_arr[idx]
        print(f"超过最大限制，降采样到 {len(all_arr)} 通道")
    save_path = input_path.replace(".imzML","_bilinear_extracted_mzs.npy")
    np.save(save_path, all_arr)
    print(f"参考m/z保存到: {save_path}")
    return all_arr

def main():
    args = parse_args()
    device = torch.device(args.device if (args.device=='cuda' and torch.cuda.is_available()) else 'cpu')
    print(f"使用设备: {device}")
    # 统一：必须从提供的 .npy 文件加载参考 m/z（不再自动提取）
    reference_mzs = np.unique(np.load(args.ref_mz))
    print(f"加载参考 m/z 数量: {len(reference_mzs)}")

    # 与推理脚本一致的 m/z 聚类归一
    try:
        from sklearn.cluster import DBSCAN
        mz_tolerance = 0.05
        ref_mzs_sorted = np.sort(reference_mzs)
        clustering = DBSCAN(eps=mz_tolerance, min_samples=1).fit(ref_mzs_sorted.reshape(-1, 1))
        unique_labels = np.unique(clustering.labels_)
        clustered_ref_mzs = []
        for label in unique_labels:
            if label != -1:
                cluster_points = ref_mzs_sorted[clustering.labels_ == label]
                clustered_ref_mzs.append(np.mean(cluster_points))
        reference_mzs = np.array(clustered_ref_mzs)
        print(f"统一聚类后参考m/z数量: {len(reference_mzs)} (容差: {mz_tolerance})")
    except Exception as e:
        print(f"m/z聚类归一失败，跳过（不影响运行）: {e}")

    print("加载LR数据立方体...")
    lr_cube, h, w = load_imzml_to_cube(args.input, reference_mzs)
    if lr_cube is None:
        print("LR数据加载失败"); return
    print(f"LR尺寸: {h}x{w} 通道={lr_cube.shape[2]}, 目标放大: x{args.scale_factor}")
    print(f"执行上采样方法: {args.method}")
    hr_cube = bilinear_upsample(lr_cube, args.scale_factor, device=device, channel_batch=8, method=args.method)
    print("加载原始HR数据用于评估...")
    orig_hr_cube, oh, ow = load_imzml_to_cube(args.original_hr, reference_mzs)
    if orig_hr_cube is None:
        print("原始HR加载失败"); return
    print("评估指标计算...")
    eval_res = evaluate_hr_cube(hr_cube, orig_hr_cube)
    print("\n===== {args.method.capitalize()} 插值评估结果 =====")
    print(f"平均PSNR: {eval_res['average_metrics']['psnr']:.2f} dB")
    print(f"平均SSIM: {eval_res['average_metrics']['ssim']:.4f}")
    print(f"平均MAE: {eval_res['average_metrics']['mae']:.6f}")
    print(f"平均MSE: {eval_res['average_metrics']['mse']:.6f}")
    print(f"有效通道: {eval_res['valid_channels']}/{eval_res['total_channels']}")
    # 保存结果
    eval_path = args.output.replace('.imzML', f'_{args.method}_evaluation.txt')
    with open(eval_path, 'w') as f:
        f.write(f"{args.method.capitalize()} 超分辨率基线评估结果\n")
        f.write("============================\n")
        f.write(f"LR文件: {args.input}\n")
        f.write(f"原始HR文件: {args.original_hr}\n")
        f.write(f"输出SR文件: {args.output}\n")
        f.write(f"放大倍数: {args.scale_factor}\n\n")
        f.write(f"平均PSNR: {eval_res['average_metrics']['psnr']:.4f} dB\n")
        f.write(f"平均SSIM: {eval_res['average_metrics']['ssim']:.4f}\n")
        f.write(f"平均MAE: {eval_res['average_metrics']['mae']:.6f}\n")
        f.write(f"平均MSE: {eval_res['average_metrics']['mse']:.6f}\n")
        f.write(f"有效通道: {eval_res['valid_channels']}/{eval_res['total_channels']}\n")
    print(f"评估结果已保存: {eval_path}")
    # 是否绘图
    if len(sys.argv) == 1:
        root = Tk(); root.withdraw()
        plot_opt = messagebox.askyesno("绘制指标分布", "是否生成各通道指标小提琴分布图？")
        root.destroy()
    else:
        plot_opt = True
    if plot_opt:
        plot_channel_metrics(eval_res['channel_metrics'], args.output, args.method)
    # 保存插值生成的SR为imzML
    print(f"保存{args.method} SR结果到imzML...")
    save_imzml(hr_cube, reference_mzs, args.output, args.input, method=args.method)
    print("完成。")

if __name__ == "__main__":
    main()
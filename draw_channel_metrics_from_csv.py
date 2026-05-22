import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import glob

def plot_channel_metrics_from_data(channel_metrics, output_path, label="All"):
    """
    绘制每个通道的评估指标小提琴图，并保存为PNG文件。
    与 apply_superres_unet.py 中的格式完全一致
    """
    label = label or "All"
    psnr_all = [m['psnr'] for m in channel_metrics if m['psnr'] > 0]
    ssim_all = [m['ssim'] for m in channel_metrics if m['ssim'] is not None and m['ssim'] > 0]
    pcc_all = [m.get('pcc', 0) for m in channel_metrics if m['psnr'] > 0]
    
    # 获取 LPIPS 和 NIQE（如果存在且 >= 0）
    lpips_all = [m.get('lpips', -1.0) for m in channel_metrics if m['psnr'] > 0 and m.get('lpips', -1.0) >= 0]
    niqe_all = [m.get('niqe', -1.0) for m in channel_metrics if m['psnr'] > 0 and m.get('niqe', -1.0) >= 0]
    
    mae_all = [m['mae'] for m in channel_metrics if m['mae'] < float('inf')]
    mse_all = [m['mse'] for m in channel_metrics if m['mse'] < float('inf')]

    has_lpips = len(lpips_all) > 0
    has_niqe = len(niqe_all) > 0
    ncols = 5 + (1 if has_lpips else 0) + (1 if has_niqe else 0)
    
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 6))
    if ncols == 1: axes = [axes]
    fig.suptitle(f'Channel Metrics Distribution ({label})', fontsize=16)

    def _violin(ax, data, title, ylabel, fmt='.2f'):
        if data:
            ax.violinplot([data], showmeans=True, showmedians=True)
            ax.text(0.05, 0.95, f'Avg: {np.mean(data):{fmt}}', transform=ax.transAxes, fontsize=10, va='top')
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks([1])
        ax.set_xticklabels([label])
        ax.grid(True, alpha=0.3)

    idx = 0
    _violin(axes[idx], psnr_all, 'PSNR (dB)', 'PSNR', '.2f'); idx += 1
    _violin(axes[idx], ssim_all, 'SSIM', 'SSIM', '.4f'); idx += 1
    _violin(axes[idx], pcc_all, 'PCC', 'PCC', '.4f'); idx += 1
    if has_lpips:
        _violin(axes[idx], lpips_all, 'LPIPS ↓', 'LPIPS', '.4f'); idx += 1
    if has_niqe:
        _violin(axes[idx], niqe_all, 'NIQE ↓', 'NIQE', '.4f'); idx += 1
    _violin(axes[idx], mae_all, 'MAE', 'MAE', '.6f'); idx += 1
    _violin(axes[idx], mse_all, 'MSE', 'MSE', '.6f')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"通道指标分析图已保存到: {output_path}")

def process_csv(csv_path):
    print(f"读取 CSV 数据: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # 重新构造 channel_metrics 字典列表
    channel_metrics = []
    for _, row in df.iterrows():
        m = {
            'psnr': float(row.get('PSNR', 0)),
            'ssim': float(row.get('SSIM', 0)),
            'pcc': float(row.get('PCC', 0)),
            'mae': float(row.get('MAE', 0)),
            'mse': float(row.get('MSE', 0))
        }
        if 'LPIPS' in df.columns and pd.notna(row['LPIPS']):
            m['lpips'] = float(row['LPIPS'])
        if 'NIQE' in df.columns and pd.notna(row['NIQE']):
            m['niqe'] = float(row['NIQE'])
        channel_metrics.append(m)
    
    # 确定标签和输出文件名
    base_name = os.path.basename(csv_path)
    dir_name = os.path.dirname(csv_path)
    
    # 判断是 Top-K 还是 All Valid
    if "topk" in base_name.lower() or "top" in base_name.lower():
        k = len(df)
        label = f"Top {k}"
        tag_norm = f"top_{k}"
        # 提取前缀 (例如获取 'SR-399' 从 'SR-399_evaluation_details_topk.csv')
        prefix = base_name.split('_evaluation_details')[0]
        return_png = os.path.join(dir_name, f"{prefix}_channel_metrics_{tag_norm}.png")
    else:
        prefix = base_name.split('_evaluation_details')[0]
        label = "All Valid"
        return_png = os.path.join(dir_name, f"{prefix}_channel_metrics_all_valid.png")
        
    plot_channel_metrics_from_data(channel_metrics, return_png, label=label)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='根据评估详细数据的 CSV 生成通道指标小提琴图')
    parser.add_argument('path', type=str, nargs='?', help='输入 CSV 文件路径，或者包含 CSV 的文件夹路径')
    
    args = parser.parse_args()
    
    if not args.path:
        # 如果未传入参数，可用让用户交互式输入
        path = input("请输入 CSV 文件或者包含 CSV 的文件夹路径: ").strip('\'"')
    else:
        path = args.path
        
    if os.path.isdir(path):
        csvs = glob.glob(os.path.join(path, "*_evaluation_details*.csv"))
        if not csvs:
            print(f"在目录 {path} 中没有找到任何以 '_evaluation_details' 命名的 CSV 文件。")
        for c in csvs:
            process_csv(c)
    elif os.path.isfile(path):
        process_csv(path)
    else:
        print(f"无效的路径: {path}")
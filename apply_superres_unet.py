# 添加环境变量设置，解决OpenMP错误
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
from pyimzml.ImzMLParser import ImzMLParser
from pyimzml.ImzMLWriter import ImzMLWriter
from models.unet import DiffusionSuperResolution
from data_utils.imzml_processing import load_imzml_to_cube
import sys
from tkinter import filedialog, Tk, messagebox, simpledialog
from config import (
    DOWNSAMPLE_FACTOR, NORM_STRATEGY, GLOBAL_SCALE_FACTOR, PATCH_SIZE_LR,
    DIFFUSION_ETA, DIFFUSION_SAMPLING_STEPS, INFERENCE_CHANNEL_BATCH_SIZE, 
    LOG_EXPAND_RATIO, MZ_TOLERANCE, MSI_ZERO_MASK_THRESHOLD, LOG_HIGH_CLIP,
    INFERENCE_EMPTY_CHANNEL_MIN_ACTIVE_RATIO, DESPIKE_MEDIAN_K,
    INFERENCE_LR_INTENSITY_GATE, INFERENCE_LR_GATE_POWER, SAVE_MIN_INTENSITY,
    EVAL_USE_TOP_K, EVAL_TOP_K_NUM, EVAL_SORT_METRIC
)
import matplotlib.pyplot as plt
import torch.nn as nn
import scipy.ndimage as ndimage

# --- 配置参数 ---

OVERLAP_FACTOR = 0.75  
STEP_LR = int(PATCH_SIZE_LR * (1 - OVERLAP_FACTOR))  # 步长更大，推理时更快

# 添加m/z值binning函数
def bin_mzs(mz_array, bin_width=0.01):
    """
    对m/z值进行binning处理，减少唯一值数量
    
    Args:
        mz_array: m/z值数组
        bin_width: bin宽度(Da)，默认为0.01 Da
        
    Returns:
        binning后的m/z值数组
    """
    return np.round(mz_array / bin_width) * bin_width

# --- 其他函数和主程序 ---
def parse_args():
    parser = argparse.ArgumentParser(description='应用训练好的U-Net模型进行超分辨率处理')
    parser.add_argument('--input', type=str, required=False, help='输入低分辨率imzML文件路径')
    parser.add_argument('--output', type=str, required=False, help='输出高分辨率imzML文件路径')
    parser.add_argument('--model', type=str, required=False, help='训练好的模型路径')
    parser.add_argument('--ref_mz', type=str, required=False, help='参考m/z数组文件路径')
    parser.add_argument('--batch_size', type=int, default=64, help='推理批次大小')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='使用设备')
    parser.add_argument('--bin_width', type=float, default=0.01, help='m/z值binning宽度(Da)')
    parser.add_argument('--max_mzs', type=int, default=10000, help='最大处理的m/z值数量')
    parser.add_argument('--scale_factor', type=int, default=DOWNSAMPLE_FACTOR, 
                      help=f'放大倍数 (默认: {DOWNSAMPLE_FACTOR})')
    
    # 手动指定global_max_log参数
    parser.add_argument('--global_max_log', type=float, default=None,
                      help='手动指定训练时的global_max_log值（用于log_unified_diffusion_norm归一化）')
    # === 新增：采样与归一化严格模式开关 ===
    parser.add_argument('--sampling_steps', type=int, default=None,
                        help='覆盖扩散采样步数（默认使用配置 DIFFUSION_SAMPLING_STEPS）')
    parser.add_argument('--eta', type=float, default=None,
                        help='覆盖DDIM的eta（默认使用配置 DIFFUSION_ETA）')
    parser.add_argument('--allow_norm_fallback', action='store_true',
                        help='当模型权重缺少 file_log_params 时，允许回退使用当前LR数据估计的log范围')
    # =======================================
    
    # 如果没有提供参数，则启用VSCode运行模式
    if len(sys.argv) == 1:
        print("VSCode运行模式启动...")
        print("将通过文件选择对话框选择所需文件")
        
        # 打印配置信息
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        PATCH_SIZE_HR = PATCH_SIZE_LR * DOWNSAMPLE_FACTOR
        STEP_HR = STEP_LR * DOWNSAMPLE_FACTOR
        print(f"配置: PATCH_SIZE_LR={PATCH_SIZE_LR}, PATCH_SIZE_HR={PATCH_SIZE_HR}, STEP_LR={STEP_LR}, STEP_HR={STEP_HR}")
        
        # 创建一个临时的参数对象
        args = parser.parse_args([])
        
        # 设置默认设备和批次大小
        args.device = device
        args.batch_size = 64
        # GUI 默认保持严格：不允许回退
        args.allow_norm_fallback = False
        
        # 通过文件对话框选择文件
        root = Tk()
        root.withdraw()  # 隐藏主窗口
        
        print("请选择输入的低分辨率imzML文件...")
        args.input = filedialog.askopenfilename(title="选择输入的低分辨率imzML文件", 
                                               filetypes=[("imzML文件", "*.imzML")])
        if not args.input:
            print("未选择输入文件，程序退出")
            sys.exit(0)
            
        print("请选择输出的高分辨率imzML文件保存位置...")
        args.output = filedialog.asksaveasfilename(title="选择输出的高分辨率imzML文件保存位置", 
                                                  filetypes=[("imzML文件", "*.imzML")],
                                                  defaultextension=".imzML")
        if not args.output:
            print("未选择输出文件，程序退出")
            sys.exit(0)
            
        print("请选择训练好的模型文件...")
        args.model = filedialog.askopenfilename(title="选择训练好的模型文件", 
                                               filetypes=[("PyTorch模型", "*.pth")])
        if not args.model:
            print("未选择模型文件，程序退出")
            sys.exit(0)
            
        print("请选择参考m/z数组文件(.npy)...")
        args.ref_mz = filedialog.askopenfilename(
            title="选择参考m/z数组文件",
            filetypes=[("NumPy数组", "*.npy")]
        )
        if not args.ref_mz:
            print("未选择参考m/z数组文件，程序退出")
            sys.exit(0)
            
        print(f"已选择文件: \n输入: {args.input} \n输出: {args.output} \n模型: {args.model}")
        if args.ref_mz:
            print(f"参考m/z: {args.ref_mz}")
        else:
            print("将自动从输入文件提取所有m/z值")
            
        root.destroy()
        return args
    else:
        # 命令行模式
        args = parser.parse_args()
        required_args = ['input', 'output', 'model', 'ref_mz']
        missing = [arg for arg in required_args if not getattr(args, arg)]
        if missing:
            missing_str = ', '.join(f'--{arg}' for arg in missing)
            parser.error(f"以下参数是必需的: {missing_str}")
        return args

def top_pixel_locations(hr_cube, N=50):
    # hr_cube: (H, W, C)
    pix_sums = hr_cube.sum(axis=2)   # 按像素总强度
    flat_idx = np.argsort(pix_sums.ravel())[-N:]
    coords = [(int(i // hr_cube.shape[1]), int(i % hr_cube.shape[1])) for i in flat_idx]
    return coords

def load_model(model_path, device):
    """加载U-Net模型，并自动读取训练配置参数"""
    import warnings
    import torch.nn as nn

    # 新增：对齐与过滤权重键，解决历史检查点层索引不一致与形状不匹配问题
    def _align_and_filter_state_dict(model, sd):
        """
        返回与当前模型兼容的 state_dict:
          - 跳过 BN 统计（running_*、num_batches_tracked）
          - 修正 DoubleConv 第二组层的索引错位(.5 -> .4；.4.weight -> .3.weight)
          - 修正 upsample_block_2x_final 的部分层索引(4->3, 7->6)
          - 仅保留与当前模型形状一致的键
        """
        msd = model.state_dict()
        new_sd = {}
        moved = []
        dropped = []

        for k, v in sd.items():
            # 跳过 BN 统计
            if any(s in k for s in ('running_mean', 'running_var', 'num_batches_tracked')):
                dropped.append(k)
                continue

            # 1) 形状直接匹配则保留
            if k in msd and msd[k].shape == v.shape:
                new_sd[k] = v
                continue

            # 2) DoubleConv 兼容：.double_conv.5.* -> .double_conv.4.*
            k2 = None
            if '.double_conv.5.' in k:
                k2 = k.replace('.double_conv.5.', '.double_conv.4.')
                if k2 in msd and msd[k2].shape == v.shape:
                    new_sd[k2] = v
                    moved.append((k, k2))
                    continue
                else:
                    k2 = None  # 回退继续尝试其他规则

            # 3) DoubleConv 兼容：将旧检查点把第二个Conv权重放在 .4.weight 的情况映射到 .3.weight
            if k.endswith('.double_conv.4.weight'):
                k2 = k.replace('.double_conv.4.weight', '.double_conv.3.weight')
                if k2 in msd and msd[k2].shape == v.shape:
                    new_sd[k2] = v
                    moved.append((k, k2))
                    continue
                else:
                    k2 = None

            # 4) upsample_block_2x_final 索引回退（4->3, 7->6）
            if 'upsample_block_2x_final.' in k:
                parts = k.split('.')
                if len(parts) > 2 and parts[2].isdigit():
                    idx = int(parts[2])
                    if idx in (4, 7):
                        parts[2] = str(idx - 1)
                        k2 = '.'.join(parts)
                        if k2 in msd and msd[k2].shape == v.shape:
                            new_sd[k2] = v
                            moved.append((k, k2))
                            continue
                        else:
                            k2 = None

            # 5) 其他不匹配键丢弃
            dropped.append(k)

        print(f"权重对齐: 保留 {len(new_sd)}/{len(sd)} 个键，重映射 {len(moved)}，丢弃 {len(dropped)}（含不匹配与BN统计）")
        if moved:
            print("  映射示例（最多10条）:")
            for a, b in moved[:10]:
                print(f"    {a} -> {b}")
        return new_sd

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model_info = torch.load(model_path, map_location=device)
            if isinstance(model_info, dict) and 'state_dict' in model_info:
                state_dict = model_info['state_dict']
                config = dict(model_info.get('config', {}))
                global_norm_from_ckpt = model_info.get('global_norm', None)  # 新增读取
                
                # === 关键修复: 完整的参数读取逻辑 ===
                file_log_params = None
                
                # 策略1: 从config中读取file_log_params
                if 'file_log_params' in config and config['file_log_params']:
                    file_log_params = config['file_log_params']
                    print(f"✓ 从 config 中读取到 file_log_params ({len(file_log_params)} 个文件)")
                
                # 策略2: 从model_info顶层读取
                elif 'file_log_params' in model_info and model_info['file_log_params']:
                    file_log_params = model_info['file_log_params']
                    config['file_log_params'] = file_log_params
                    print(f"✓ 从模型顶层读取到 file_log_params ({len(file_log_params)} 个文件)")
                
                # 策略3: 检查旧版本的global_max_log(已废弃)
                elif 'global_max_log' in config or 'global_max_log' in model_info:
                    global_max = config.get('global_max_log', model_info.get('global_max_log'))
                    if global_max is not None:
                        print(f"⚠️  检测到旧版本模型(单一global_max_log={global_max:.3f})")
                        print("   此模型缺少文件级归一化参数,推理可能出现强度偏差")
                    else:
                        print(f"⚠️  检测到旧版本模型,global_max_log=None(未初始化)")
                    print("   解决方案:")
                    print("   1) 使用最新训练代码重新训练模型")
                    print("   2) 手动指定: --global_max_log <值>")
                    print("   3) 允许自动估计: --allow_norm_fallback")
                    file_log_params = {}
                
                else:
                    file_log_params = {}
                
                # 同步其他BBDM参数
                for key in ['use_bbdm', 'bbdm_model_mean_type', 'bbdm_model_var_type']:
                    if key not in config and key in model_info:
                        config[key] = model_info[key]
                # ===============================================
            else:
                state_dict = model_info if isinstance(model_info, dict) else model_info
                config = {}
                global_norm_from_ckpt = None
                file_log_params = {}

            # 读取其他配置参数
            norm_strategy = config.get('norm_strategy', NORM_STRATEGY)
            global_scale_factor = config.get('global_scale_factor', GLOBAL_SCALE_FACTOR)
            sr_factor = int(config.get('sr_factor', config.get('upscale_factor', DOWNSAMPLE_FACTOR)))
            
            # === 新增：读取归一化参数 ===
            file_log_params = config.get('file_log_params', {})
            # === 打印调试信息 ===
            if file_log_params:
                sample_keys = list(file_log_params.keys())[:3]
                print("  归一化参数示例:")
                for key in sample_keys:
                    params = file_log_params[key]
                    if isinstance(params, tuple) and len(params) == 3:
                        min_log, max_log, eps = params
                        print(f"    • {os.path.basename(key)}: [{min_log:.3f}, {max_log:.3f}]")

            patch_size_lr = config.get('patch_size_lr', PATCH_SIZE_LR)
            patch_size_hr = config.get('patch_size_hr', PATCH_SIZE_LR * sr_factor)
            downsample_method = config.get('downsample_method', 'skip')
            loss_type = config.get('loss_type', 'l1')
            model_config = config.get('model_config', {})
            uses_groupnorm = model_config.get('uses_groupnorm', True)
            stable_for_small_batch = model_config.get('stable_for_small_batch', True)

            # 新增：读取/推断 dropout_rate，并用于构建模型，避免层索引错位
            sd_keys = list(state_dict.keys()) if isinstance(state_dict, dict) else []
            dropout_rate = model_config.get('dropout_rate', config.get('dropout_rate', 0.0))
            if ('dropout_rate' not in model_config) and ('dropout_rate' not in config):
                # 简单启发式：出现 .double_conv.5. 往往意味着训练时启用了dropout（层索引被后移）
                if any('.double_conv.5.' in k for k in sd_keys):
                    dropout_rate = 0.1  # 合理缺省

            print(f"检测到训练配置:")
            print(f"  - 归一化策略: {norm_strategy}")
            print(f"  - 全局缩放因子: {global_scale_factor}")
            print(f"  - 超分辨率因子: {sr_factor}")
            print(f"  - LR Patch大小: {patch_size_lr}")
            print(f"  - HR Patch大小: {patch_size_hr}")
            print(f"  - 下采样方法: {downsample_method}")
            print(f"  - 使用GroupNorm: {uses_groupnorm}")
            print(f"  - 小batch优化: {stable_for_small_batch}")
            if 'epoch' in config: print(f"  - 训练轮次: {config['epoch']}")
            if 'val_loss' in config: print(f"  - 验证损失: {config['val_loss']:.6f}")
            if 'loss_type' in config: print(f"  - 损失类型: {loss_type}")
            if 'batch_size' in config: print(f"  - 训练batch size: {config['batch_size']}")
            print(f"  - Dropout率: {dropout_rate}")

            # === 关键修改：将BBDM参数读取移到这里（build_model之前）===
            use_bbdm = config.get('use_bbdm', False)
            bbdm_model_mean_type = config.get('bbdm_model_mean_type', 'epsilon')
            bbdm_model_var_type = config.get('bbdm_model_var_type', 'fixed_small')
            
            # === 🛠️ 手动修正 Config ===
            if use_bbdm:
                print("🛠️ [推理修复] 检测到 BBDM 模型，正在强制修正预测目标为 pred_x0...")
                bbdm_model_mean_type = 'pred_x0'  # 强制改掉变量
                config['bbdm_model_mean_type'] = 'pred_x0'  # 更新配置字典
                config['loss_type'] = 'l1'  # 确保不是 mse (虽然推理不用 loss)
            
            sd_keys = list(state_dict.keys()) if isinstance(state_dict, dict) else []
            if not use_bbdm:
                # 如果配置中没有明确标记，尝试从模型结构推断
                is_diffusion_model = any(k.startswith('diffusion.') or k.startswith('conditioned_unet.') for k in sd_keys)
                if is_diffusion_model and config.get('loss_type') in ['mse', 'l1']:
                    use_bbdm = True
                    print("  ⚠ 提示: 配置中未明确标记use_bbdm，基于损失类型推断为BBDM模式")
            
            print(f"  - 使用BBDM模式: {use_bbdm}")
            if use_bbdm:
                print(f"  - BBDM预测目标: {bbdm_model_mean_type}")
                print(f"  - BBDM方差类型: {bbdm_model_var_type}")
            # ===========================================================

            count_progressive = sum(k.startswith('upsample_block_2x_final') for k in sd_keys)
            count_final_up = sum(k.startswith('final_upconv') for k in sd_keys)
            prefer_progressive = count_progressive > count_final_up

            is_diffusion_model = any(k.startswith('diffusion.') or k.startswith('conditioned_unet.') for k in sd_keys)
            
            if is_diffusion_model and 'diffusion.betas' in state_dict:
                # 直接从参数维度推断时间步数
                inferred_timesteps = state_dict['diffusion.betas'].shape[0]
                timesteps = inferred_timesteps
                print(f"  - 从模型权重推断的时间步数: {timesteps}")
            else:
                # 回退到配置中的值或默认值
                timesteps = config.get('diffusion_timesteps', config.get('timesteps', 1000))
            
            beta_schedule = config.get('beta_schedule', 'cosine')
            
            print(f"  - 扩散时间步数: {timesteps}")
            print(f"  - Beta调度: {beta_schedule}")

            def build_model(progressive: bool, is_diffusion: bool = False):
                # 确保 m 在所有路径下都有定义，避免静态分析器提示未绑定
                m = None
                if is_diffusion:
                    print("选择模型: DiffusionSuperResolution")
                    # === 关键修改：传递BBDM参数 ===
                    m = DiffusionSuperResolution(
                        n_channels_out=1,
                        upscale_factor=sr_factor, 
                        dropout_rate=dropout_rate,
                        timesteps=timesteps,
                        beta_schedule=beta_schedule,
                        # 传递BBDM配置
                        use_bbdm=use_bbdm,
                        model_mean_type=bbdm_model_mean_type,
                        model_var_type=bbdm_model_var_type
                    )
                    # ================================
                # elif progressive:
                #     print("选择模型: UNet_4x_Progressive")
                #     m = UNet_4x_Progressive(n_channels_in=1, n_channels_out=1, dropout_rate=dropout_rate)
                # else:
                #     print("选择模型: UNet")
                #     m = UNet(n_channels_in=1, n_channels_out=1, upscale_factor=sr_factor, dropout_rate=dropout_rate)
                
                # 如权重中无注意力相关键，则禁用对应模块，避免缺失键
                if m is not None:
                    if not any(k.startswith('non_local.') for k in sd_keys) and hasattr(m, 'non_local'):
                        m.non_local = nn.Identity()
                    if not any(k.startswith('global_context.') for k in sd_keys) and hasattr(m, 'global_context'):
                        m.global_context = nn.Identity()
                    return m
                else:
                    # 回退：如果未构建任何模型实例，则构建一个与扩散路径兼容的默认模型以保证返回值非空
                    # 这可避免静态分析错误并在运行时保证后续代码有模型可用
                    print("警告: 未能在 build_model 中构建特定模型，使用 DiffusionSuperResolution 作为回退。")
                    m = DiffusionSuperResolution(
                        n_channels_out=1,
                        upscale_factor=sr_factor, 
                        dropout_rate=dropout_rate,
                        timesteps=timesteps,
                        beta_schedule=beta_schedule,
                        use_bbdm=use_bbdm,
                        model_mean_type=bbdm_model_mean_type,
                        model_var_type=bbdm_model_var_type
                    )
                    if not any(k.startswith('non_local.') for k in sd_keys) and hasattr(m, 'non_local'):
                        m.non_local = nn.Identity()
                    if not any(k.startswith('global_context.') for k in sd_keys) and hasattr(m, 'global_context'):
                        m.global_context = nn.Identity()
                    return m

            # 优先检测是否为扩散模型
            model = build_model(prefer_progressive, is_diffusion_model) if not is_diffusion_model else build_model(False, True)
            model.to(device); model.eval()

            # 先尝试严格加载（若dropout匹配，通常可直接成功）
            try:
                model.load_state_dict(state_dict, strict=True)
                print("✓ 模型权重加载成功 (strict=True)")
            except RuntimeError as e:
                print(f"严格加载失败: {e}")
                # 如果架构不匹配，尝试切换一次
                switched = False
                if prefer_progressive and count_final_up > 0:
                    print("检测到final_upconv权重，切换为UNet重试...")
                    model = build_model(False); switched = True
                elif (not prefer_progressive) and count_progressive > 0:
                    print("检测到upsample_block_2x_final权重，切换为UNet_4x_Progressive重试...")
                    model = build_model(True); switched = True
                if switched:
                    try:
                        model.load_state_dict(state_dict, strict=True)
                        print("✓ 切换后权重加载成功 (strict=True)")
                    except RuntimeError as e2:
                        print(f"切换后严格加载仍失败: {e2} -> 进行兼容模式加载")
                        filtered_sd = _align_and_filter_state_dict(model, state_dict)
                        inc = model.load_state_dict(filtered_sd, strict=False)
                        print("✓ 兼容加载成功 (strict=False)")
                        print(f"  缺失键: {len(inc.missing_keys)}, 意外键: {len(inc.unexpected_keys)}")
                else:
                    filtered_sd = _align_and_filter_state_dict(model, state_dict)
                    inc = model.load_state_dict(filtered_sd, strict=False)
                    print("✓ 兼容加载成功 (strict=False)")
                    print(f"  缺失键: {len(inc.missing_keys)}, 意外键: {len(inc.unexpected_keys)}")

            # 仅一次放置设备+eval
            def _finalize_and_report(model_obj, sd_loaded=False):
                model_obj.to(device)
                model_obj.eval()
                total_params = sum(p.numel() for p in model_obj.parameters())
                trainable_params = sum(p.numel() for p in model_obj.parameters() if p.requires_grad)
                print(f"模型参数统计: 总计 {total_params:,}, 可训练 {trainable_params:,}")
                if isinstance(model, DiffusionSuperResolution):
                    print("说明: 条件UNet在扩散去噪路径中保持等尺预测；最终HR尺寸由调用 super_resolution 时传入的 target_hr_size 决定。")                
                return model_obj

            model = _finalize_and_report(model)

            # === 再次确认 ===
            if hasattr(model, 'diffusion'):
                model.diffusion.model_mean_type = 'pred_x0'
                model.diffusion.objective = 'pred_x0'

            # === 返回增加 global_norm ===
            return model, norm_strategy, global_scale_factor, sr_factor, downsample_method, file_log_params, global_norm_from_ckpt
            
        except Exception as e:
            print(f"加载模型时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, NORM_STRATEGY, GLOBAL_SCALE_FACTOR, DOWNSAMPLE_FACTOR, 'skip', {}, None
# 新增：验证Dropout在推理阶段是否被禁用（eval模式下应禁用）
def verify_dropout_status(model):

    total, active_train = 0, 0
    names_train = []
    for name, m in model.named_modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.AlphaDropout)):
            total += 1
            if m.training:
                active_train += 1
                names_train.append(name)
    print(f"Dropout模块统计: 共 {total} 个；模型模式: {'train' if model.training else 'eval'}；处于训练态的Dropout: {active_train}")
    if active_train > 0:
        print(f"  训练态Dropout层示例: {names_train[:5]}{' ...' if len(names_train) > 5 else ''}")

# 新增：测试和保存单个m/z通道的LR和HR对比图
def visualize_channel_comparison(lr_cube, hr_cube, original_hr=None, channel_idx=None, output_path=None):
    """
    可视化对比单个通道的LR输入、HR输出和原始HR图像（如果提供）
    
    Args:
        lr_cube: 低分辨率立方体
        hr_cube: 高分辨率立方体
        original_hr: 原始高分辨率立方体（可选）
        channel_idx: 要可视化的通道索引（如未提供，自动选择强度最高的通道）
        output_path: 保存路径（可选）
    """
    # 如果未指定通道，选择总强度最高的通道
    if channel_idx is None:
        # 计算每个通道的总强度
        channel_sums = np.sum(hr_cube, axis=(0, 1))
        channel_idx = np.argmax(channel_sums)
        
    # 提取对应通道
    lr_channel = lr_cube[:, :, channel_idx]
    hr_channel = hr_cube[:, :, channel_idx]
    
    # 归一化以便可视化
    def norm_for_viz(img):
        min_val = np.min(img)
        max_val = np.max(img)
        if max_val > min_val:
            return (img - min_val) / (max_val - min_val)
        return img - min_val  # 如果是常数图像
    
    lr_viz = norm_for_viz(lr_channel)
    hr_viz = norm_for_viz(hr_channel)
    
    # 设置图形
    if original_hr is not None:
        # 如果有原始HR图像，创建3列比较图
        original_channel = original_hr[:, :, channel_idx]
        original_viz = norm_for_viz(original_channel)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        axes[0].imshow(lr_viz, cmap='hot')
        axes[0].set_title(f'LR输入 (m/z通道 {channel_idx})')
        axes[0].axis('off')
        
        axes[1].imshow(hr_viz, cmap='hot')
        axes[1].set_title(f'HR输出 (重建)')
        axes[1].axis('off')
        
        axes[2].imshow(original_viz, cmap='hot')
        axes[2].set_title(f'原始HR')
        axes[2].axis('off')
        
        # 添加强度信息
        fig.suptitle(f"通道 {channel_idx} 比较 - LR范围: [{lr_channel.min():.2f}, {lr_channel.max():.2f}], " + 
                     f"HR输出: [{hr_channel.min():.2f}, {hr_channel.max():.2f}], " +
                     f"原始HR: [{original_channel.min():.2f}, {original_channel.max():.2f}]", y=0.95)
    else:
        # 如果没有原始HR，只创建LR和HR的比较图
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(lr_viz, cmap='hot')
        axes[0].set_title(f'LR输入 (m/z通道 {channel_idx})')
        axes[0].axis('off')
        
        axes[1].imshow(hr_viz, cmap='hot')
        axes[1].set_title(f'HR输出 (重建)')
        axes[1].axis('off')
        
        # 添加强度信息
        fig.suptitle(f"通道 {channel_idx} 比较 - LR范围: [{lr_channel.min():.2f}, {lr_channel.max():.2f}], " + 
                     f"HR输出: [{hr_channel.min():.2f}, {hr_channel.max():.2f}]", y=0.95)
    
    plt.tight_layout()
    
    # 保存或显示
    if output_path:
        # 确保文件名合法
        channel_str = f"channel_{channel_idx}"
        viz_path = output_path.replace('.imzML', f'_{channel_str}_viz.png')
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"可视化比较图已保存到: {viz_path}")
        return viz_path
    else:
        plt.show()
        return None

def compute_global_log_range(lr_cube, mask_thr=1e-6, high_clip=100, expand_ratio=LOG_EXPAND_RATIO):
    vals = lr_cube[lr_cube > mask_thr]
    if vals.size == 0:
        return 0.0, 1.0, 1e-8
    epsilon = 1e-8
    logs = np.log(vals + 1.0 + epsilon)
    max_log = np.percentile(logs, high_clip)
    min_log = logs.min()
    if max_log <= min_log:
        max_log = min_log + 1.0
    # 轻度外推，允许比 LR 高一点点
    span = max_log - min_log
    max_log = max_log + expand_ratio * span
    return float(min_log), float(max_log), epsilon

def compute_global_minmax(lr_cube, mask_thr=1e-6, high_clip=99.5):
    vals = lr_cube[lr_cube > mask_thr]
    if vals.size == 0:
        return 0.0, 1.0
    vmin = float(vals.min())
    # 使用指定的分位数防止极端峰拉伸（默认 99.5%）
    vmax = float(np.percentile(vals, high_clip))
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax

def apply_model_to_image(model, lr_cube, patch_size, step, batch_size, device,
                         downsample_method='skip',
                         downsample_factor=None,
                         norm_strategy=None,
                         global_scale_factor=None,
                         global_max_log_override=None,
                         sampling_steps=None,
                         eta=None,
                         allow_norm_fallback=False,
                         global_norm=None):
    """
    整图推理：批量按通道归一化并重建。
    不再使用背景掩码与形态学操作，仅基于通道强度阈值(active_ratio)过滤空通道。
    """
    # 缺省参数
    if downsample_factor is None:
        downsample_factor = DOWNSAMPLE_FACTOR
    if norm_strategy is None:
        norm_strategy = NORM_STRATEGY
    if global_scale_factor is None:
        global_scale_factor = GLOBAL_SCALE_FACTOR

    # 动态更新模型的 SR 因子
    if hasattr(model, "update_sr_factor"):
        current_factor = getattr(model, 'sr_factor', None)
        if current_factor != downsample_factor:
            print(f"更新推理模型SR因子: {current_factor} -> {downsample_factor}")
            model.update_sr_factor(downsample_factor)
            model.to(device).eval()

    # 检测是否为扩散模型
    is_diffusion_model = isinstance(model, DiffusionSuperResolution)
    if is_diffusion_model:
        sampling_steps_use = sampling_steps if sampling_steps is not None else DIFFUSION_SAMPLING_STEPS
        eta_use = eta if eta is not None else DIFFUSION_ETA
        print(f"检测到扩散模型，将使用扩散采样进行超分辨率重建")
        print(f"使用 {sampling_steps_use} 步扩散采样 (总步数: {model.diffusion.timesteps})")
        if hasattr(model.diffusion, 'sampling_steps'):
            model.diffusion.sampling_steps = sampling_steps_use
    else:
        sampling_steps_use, eta_use = None, None

    # 计算 padding 到16的倍数
    h_orig, w_orig, c = lr_cube.shape
    pad_h = (16 - h_orig % 16) % 16
    pad_w = (16 - w_orig % 16) % 16
    padded_lr_cube = np.pad(lr_cube, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant', constant_values=0)
    h_padded, w_padded, _ = padded_lr_cube.shape
    print(f"原始LR尺寸: {h_orig}x{w_orig}, padding后: {h_padded}x{w_padded}")

    # 目标 HR 尺寸
    hr_h_padded = h_padded * downsample_factor
    hr_w_padded = w_padded * downsample_factor
    hr_cube = np.zeros((hr_h_padded, hr_w_padded, c), dtype=np.float32)

    if torch.cuda.is_available():
        try:
            print(f"GPU内存使用: {torch.cuda.memory_allocated(device) / 1024**3:.2f} GB")
        except Exception:
            pass

    # 预计算“文件级”归一化参数
    file_level_norm_params = None
    if norm_strategy == 'image_shared_minmax':
        lr_min_file = float(lr_cube.min())
        lr_max_file = float(lr_cube.max())
        if lr_max_file <= lr_min_file:
            lr_max_file = lr_min_file + 1.0
        file_level_norm_params = (lr_min_file, lr_max_file)
        print(f"[推理归一化] 'image_shared_minmax': min={lr_min_file:.2f}, max={lr_max_file:.2f}")

    global_minmax_params = None
    # "unified_diffusion_norm" 必须使用数据集级的全局线性参数
    if norm_strategy == 'unified_diffusion_norm':
        # 1. 初始化变量
        g_min = 0.0
        g_max_train = None # 初始化该变量，防止报错

        # 2. 尝试从 global_norm 获取训练时的最大值
        if global_norm and 'linear' in global_norm:
            g_min = global_norm['linear'].get('min', 0.0)
            g_max_train = global_norm['linear'].get('max') # 获取训练集的最大值
        
        # 3. 如果没获取到，使用当前文件的 99.5 分位作为回退
        if g_max_train is None:
            # 注意：这里最好打印一个警告，因为这意味着归一化标准不统一
            print("警告: 未找到全局训练最大值，使用当前文件 99.5% 分位数作为基准。")
            g_max_train = float(np.percentile(lr_cube[lr_cube > 0], 99.5)) if np.any(lr_cube > 0) else 1.0

        # 4. 计算当前文件的真实最大值
        file_max = float(np.max(lr_cube)) if np.any(lr_cube > 0) else g_max_train
        
        # 5. 决定最终使用的归一化上限 (c_max_used)
        # 逻辑：如果当前文件比训练集还亮，必须扩大上限，否则高亮区域会被截断成一片死白
        if file_max > g_max_train:
            print(f"[归一化调整] 文件最大值 {file_max:.1f} > 训练上界 {g_max_train:.1f}。临时扩大归一化上限。")
            c_max_used = file_max
        else:
            # 否则，坚持使用训练集的上限，保证强度映射的绝对统一
            print(f"[归一化] 文件最大值 {file_max:.1f} <= 训练上界 {g_max_train:.1f}。使用训练上界。")
            c_max_used = g_max_train

        # 6. 安全检查
        if c_max_used <= g_min:
            c_max_used = g_min + 1.0
            
        global_minmax_params = (g_min, c_max_used)
        print(f"[最终线性范围] min={g_min:.2f} max={c_max_used:.2f}")
    
    # 其他策略（如 diffusion_norm, joint_scale）可以保留文件级计算（如果需要的话）
    elif norm_strategy in ('diffusion_norm', 'joint_scale'):
        g_min, g_max = compute_global_minmax(lr_cube, mask_thr=MSI_ZERO_MASK_THRESHOLD, high_clip=99.5)
        global_minmax_params = (g_min, g_max)
        print(f"[推理归一化] 文件级 min/max: min={g_min:.2f}, max={g_max:.2f}")

    # === 【修改 1: 激进的 Log 范围扩展】 ===
    global_log_params = None
    if norm_strategy == 'log_unified_diffusion_norm':
        file_min_val = float(lr_cube.min())
        file_max_val = float(lr_cube.max())
        train_min_log, train_max_log, train_eps = 0.0, 10.0, 1e-8
        if global_norm and 'log' in global_norm:
            train_min_log = global_norm['log']['min_log']
            train_max_log = global_norm['log']['max_log']
            train_eps = global_norm['log']['eps']
        current_eps = train_eps
        current_file_max_log = np.log(file_max_val + 1.0 + current_eps)
        current_file_min_log = np.log(max(file_min_val, 0) + 1.0 + current_eps)
        # 激进扩展 max_log，增加 5% 余量
        final_max_log = max(train_max_log, current_file_max_log) * 1.05
        final_min_log = min(train_min_log, current_file_min_log)
        print(f"[Fix Normalization] Log范围调整: [{final_min_log:.3f}, {final_max_log:.3f}] (含5%余量)")
        global_log_params = (final_min_log, final_max_log, current_eps)

    CHANNEL_BATCH_SIZE = INFERENCE_CHANNEL_BATCH_SIZE

    # === 新增 log_unified_diffusion_norm 归一化参数读取 ===
    if norm_strategy == 'log_unified_diffusion_norm':
        if global_norm and 'log_unified' in global_norm:
            train_log_max = global_norm['log_unified']['global_log_max']
            train_eps = global_norm['log_unified']['eps']
        else:
            file_max = float(np.percentile(lr_cube, 99.5))
            train_log_max = np.log(file_max + 1.0 + 1e-8)
            train_eps = 1e-8
            print(f"警告: 使用文件级 Log Max: {train_log_max:.2f}")
        print(f"[Log Norm] 使用 Global Log Max: {train_log_max:.2f}")

    # === 新增 Sqrt 归一化参数读取 ===
    MANUAL_TRAIN_MAX = 1550.465
    train_log_max = 1.0
    train_eps = 1e-8
    train_sqrt_max = 1.0

    # === 初始化 Sqrt 参数 ===
    if norm_strategy == 'sqrt_unified_diffusion_norm':
        found_params = False
        if global_norm and 'sqrt_unified' in global_norm:
            train_sqrt_max = global_norm['sqrt_unified']['global_sqrt_max']
            print(f"[Sqrt Norm] 从模型权重加载 Global Sqrt Max: {train_sqrt_max:.4f}")
            found_params = True
        if not found_params:
            print(f"⚠️ 警告: 使用手动预设值 (Safe Mode)")
            train_sqrt_max = MANUAL_TRAIN_MAX  # 直接赋值，不再开根号
            print(f"[Sqrt Norm] 使用手动 Global Sqrt Max: {train_sqrt_max:.4f}")

    for batch_start in tqdm(range(0, c, INFERENCE_CHANNEL_BATCH_SIZE), desc=f"处理通道批次", position=0):
        batch_end = min(batch_start + INFERENCE_CHANNEL_BATCH_SIZE, c)
        batch_channels = range(batch_start, batch_end)
        batch_inputs, batch_denorm_params, batch_has_data = [], [], []
        batch_lr_masks = []
        for channel_idx in batch_channels:
            channel_image = padded_lr_cube[:, :, channel_idx]
            lr_mask = channel_image > MSI_ZERO_MASK_THRESHOLD
            batch_lr_masks.append(torch.from_numpy(lr_mask).float())
            active_ratio = float(lr_mask.mean())
            has_data = (float(channel_image.max()) > MSI_ZERO_MASK_THRESHOLD) and (
                active_ratio >= INFERENCE_EMPTY_CHANNEL_MIN_ACTIVE_RATIO
            )
            batch_has_data.append(has_data)
            if not has_data:
                batch_inputs.append(None); batch_denorm_params.append(None)
                continue
            input_tensor = torch.from_numpy(channel_image.astype(np.float32)).unsqueeze(0).unsqueeze(0)
            # === Sqrt 前向归一化 ===
            if norm_strategy == 'sqrt_unified_diffusion_norm':
                local_sqrt_max = float(np.sqrt(np.max(channel_image) + 1e-8))
                used_sqrt_max = train_sqrt_max
                if local_sqrt_max < 0.7 * train_sqrt_max:
                    used_sqrt_max = max(local_sqrt_max, 0.4 * train_sqrt_max)
                sqrts = torch.sqrt(input_tensor)
                v = sqrts / (used_sqrt_max + 1e-8)
                input_tensor = torch.clamp(v * 2 - 1, -1, 1).float()
                denorm_params = ('sqrt_unified', used_sqrt_max)
            # === Sqrt 前向归一化 ===
            elif norm_strategy == 'log_unified_diffusion_norm':
                logs = torch.log(input_tensor + 1.0 + train_eps)
                v = logs / (train_log_max + 1e-8)
                input_tensor = torch.clamp(v * 2 - 1, -1, 1).float()
                denorm_params = ('log_unified', train_log_max, train_eps)
            elif norm_strategy == 'image_shared_minmax' and file_level_norm_params is not None:
                mn, mx = file_level_norm_params
                if mx > mn:
                    v = (input_tensor - mn)/(mx - mn + 1e-8)
                    input_tensor = torch.clamp(v * 2 - 1, -1, 1).float()
                else:
                    input_tensor.fill_(-1.0)
                denorm_params = ('minmax', mn, mx)
            elif norm_strategy in ('unified_diffusion_norm','diffusion_norm','joint_scale'):
                # 如果 global_minmax_params 未初始化，回退到基于当前文件的估计值
                if global_minmax_params is None:
                    print("警告: global_minmax_params 未初始化，使用基于当前文件的估计 min/max")
                    c_min, c_max = compute_global_minmax(lr_cube, mask_thr=MSI_ZERO_MASK_THRESHOLD, high_clip=99.5)
                else:
                    c_min, c_max = global_minmax_params
                # 防止除零或异常范围
                 # 线性公式
                if c_max <= c_min:
                    c_max = c_min + 1.0
                v = (input_tensor - c_min) / (c_max - c_min + 1e-8)
                input_tensor = torch.clamp(v * 2.0 - 1.0, -1.0, 1.0).float()
                denorm_params = ('minmax', c_min, c_max)
            elif norm_strategy == 'absolute':
                if global_scale_factor is not None:
                    input_tensor = input_tensor * global_scale_factor
                input_tensor = input_tensor.float()
                denorm_params = ('absolute', global_scale_factor if global_scale_factor else 1.0)
            else:
                mn = float(input_tensor.min()); mx = float(input_tensor.max())
                if mx > mn:
                    v = (input_tensor - mn)/(mx - mn + 1e-8)
                    input_tensor = torch.clamp(v*2 - 1, -1, 1).float()
                else:
                    input_tensor.fill_(-1.0)
                denorm_params = ('minmax', mn, mx)
            batch_inputs.append(input_tensor); batch_denorm_params.append(denorm_params)

        # 批量推理
        if any(inp is not None for inp in batch_inputs):
            with torch.no_grad():
                valid_inputs = [inp for inp in batch_inputs if inp is not None]
                lr_batch = torch.cat(valid_inputs, dim=0).to(device).float().contiguous()
                hr_norm = model.super_resolution(
                    lr_image=lr_batch,
                    sampler='ddim',
                    num_sampling_steps=sampling_steps_use if is_diffusion_model else None,
                    eta=eta_use if is_diffusion_model else None,
                    verbose=False,
                    target_hr_size=(hr_h_padded, hr_w_padded),
                ).float().cpu()
                bidx = 0
                for ci, has_data in enumerate(batch_has_data):
                    if not has_data: continue
                    denorm_params = batch_denorm_params[ci]
                    out_norm = torch.clamp(hr_norm[bidx, 0], -1.0, 1.0)
                    lr_mask_tensor = batch_lr_masks[ci].unsqueeze(0).unsqueeze(0)
                    hr_mask = F.interpolate(lr_mask_tensor, size=(hr_h_padded, hr_w_padded), mode='bilinear', align_corners=False)
                    hr_mask = (hr_mask > 0.5).float().squeeze()
                    tag = denorm_params[0] if denorm_params else None
                    
                    # ==================================================
                    # 1. 先进行基础的反归一化 (计算 out_int)
                    # ==================================================
                    if tag == 'sqrt_unified':
                        _, s_max = denorm_params
                        out01 = (out_norm + 1.0) * 0.5
                        out_sqrt = out01 * s_max
                        out_int = out_sqrt ** 2
                        threshold = (s_max ** 2) * 0.0001
                        out_int[out_int < threshold] = 0.0
                        
                    elif tag == 'log_unified':
                        _, l_max, eps = denorm_params
                        out01 = (out_norm + 1.0) * 0.5
                        out_log = out01 * l_max
                        out_int = torch.exp(out_log) - 1.0 - eps
                        out_int = torch.clamp(out_int, min=0.0)
                        threshold = np.exp(l_max) * 0.001
                        out_int[out_int < threshold] = 0.0
                        
                    elif tag == 'minmax':
                        _, c_min, c_max = denorm_params
                        out01 = (out_norm + 1.0) * 0.5
                        out_int = out01 * (c_max - c_min) + c_min
                        out_int = torch.clamp(out_int, min=0.0)
                    # ... 其他反归一化 ...
                    else:
                        # 默认兜底
                        out_int = torch.clamp(out_norm, min=0.0)

                    # ==================================================
                    # 2. 强度校准 (Intensity Calibration) - 移到外面来！
                    # ==================================================
                    if batch_inputs[ci] is not None and denorm_params is not None:
                        input_tensor_norm = batch_inputs[ci]
                        try:
                            # 计算 LR 的真实总强度
                            lr_int_calc = None
                            
                            if tag == 'sqrt_unified':
                                _, s_max = denorm_params
                                lr_01 = (input_tensor_norm + 1.0) * 0.5
                                lr_int_calc = (lr_01 * s_max) ** 2
                            elif tag == 'log_unified':
                                _, l_max, eps = denorm_params
                                lr_01 = (input_tensor_norm + 1.0) * 0.5
                                lr_int_calc = torch.exp(lr_01 * l_max) - 1.0 - eps
                                lr_int_calc = torch.clamp(lr_int_calc, min=0.0)
                            elif tag == 'minmax':
                                _, c_min, c_max = denorm_params
                                lr_01 = (input_tensor_norm + 1.0) * 0.5
                                lr_int_calc = lr_01 * (c_max - c_min) + c_min
                            
                            if lr_int_calc is not None:
                                lr_sum = lr_int_calc.sum().item()
                                # 理论上 HR 总能量 = LR 总能量 * (放大倍数^2)
                                expected_hr_sum = lr_sum * (downsample_factor ** 2)
                                current_hr_sum = out_int.sum().item() + 1e-8
                                
                                ratio = current_hr_sum / expected_hr_sum
                                
                                # 执行校准 (保护范围 0.5 ~ 1.5)
                                if 0.5 < ratio < 1.5:
                                    out_int = out_int / ratio
                                elif ratio <= 0.5:
                                    # 如果只有原来的一半不到，说明模糊严重，强制拉回
                                    out_int = out_int / 0.6
                        except Exception:
                            pass

                    # 3. 应用 Mask 并保存
                    out_int = out_int * hr_mask
                    hr_cube[..., batch_start + ci] = out_int.numpy()
                    bidx += 1

        # 适度清理
        if (batch_start // CHANNEL_BATCH_SIZE) % 10 == 0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    # 裁剪回原尺寸
    hr_cube = hr_cube[0:h_orig * downsample_factor, 0:w_orig * downsample_factor, :]

    print(f"HR数据全局最大强度: {np.max(hr_cube):.2f}")
    return hr_cube

def save_imzml(hr_cube, reference_mzs, output_path, original_imzml_path, scale_factor=DOWNSAMPLE_FACTOR):
    h, w, c = hr_cube.shape
    print(f"保存imzML文件，图像大小: {h}x{w}，通道数: {c}")
    
    # 从原始文件中获取坐标系统信息
    parser = ImzMLParser(original_imzml_path)
    all_coords = np.array(parser.coordinates)
    
    # 计算最小坐标（假设步长为1）
    min_x = int(np.min(all_coords[:, 0]))
    min_y = int(np.min(all_coords[:, 1]))

    with ImzMLWriter(output_path, mz_dtype=np.float64, intensity_dtype=np.float32, mode="processed") as writer:
        for y_idx in tqdm(range(h), desc="保存imzML (行)"):
            for x_idx in range(w):
                # 直接使用整数坐标，考虑缩放因子
                imzml_x = min_x + x_idx
                imzml_y = min_y + y_idx
                
                pixel_data = hr_cube[y_idx, x_idx, :]
                non_zero_indices = np.where(pixel_data > SAVE_MIN_INTENSITY)[0]  # 从 1e-4 提高到数据量级匹配的阈值
                
                if len(non_zero_indices) > 0:
                    mzs = reference_mzs[non_zero_indices].astype(np.float64)
                    ints = pixel_data[non_zero_indices].astype(np.float32)
                    writer.addSpectrum(mzs, ints, (imzml_x, imzml_y, 1))
                else:
                    writer.addSpectrum(
                        np.array([reference_mzs[0]], dtype=np.float64),
                        np.array([1e-6], dtype=np.float32),
                        (imzml_x, imzml_y, 1)
                    )
    
    print(f"坐标系统映射:")
    print(f"  HR像素(0,0) -> 坐标({min_x}, {min_y})")
    print(f"  HR像素({w-1},{h-1}) -> 坐标({min_x + w-1}, {min_y + h-1})")

def calculate_image_quality_score(image, method='intensity'):
    """
    计算单张离子图像的质量分数，用于排序。
    
    Args:
        image: 2D numpy array (HR ground truth)
        method: 'intensity' 或 'structure'
    """
    if image is None: 
        return 0.0
    
    # 基础指标：总强度 (Total Ion Intensity)
    # 高强度的离子通常信噪比更好
    total_intensity = np.sum(image)
    
    if method == 'intensity':
        return total_intensity
        
    elif method == 'structure':
        # 进阶指标：强度 * 空间覆盖率 (模拟结构性)
        # 简单的阈值分割
        threshold = np.max(image) * 0.01
        binary_mask = image > threshold
        pixel_count = np.sum(binary_mask)
        
        # 避免全黑图像
        if pixel_count == 0:
            return 0.0
            
        # 连通组件分析 (惩罚只有散点噪声的图)
        labeled_mask, num_components = ndimage.label(binary_mask, structure=ndimage.generate_binary_structure(2, 1))
        
        if num_components == 0:
            return 0.0
            
        # 计算最大连通域的大小
        component_sizes = ndimage.sum(binary_mask, labeled_mask, range(1, num_components + 1))
        max_component_size = np.max(component_sizes) if len(component_sizes) > 0 else 0
        
        # 分数 = 总强度 * (最大连通域占比权重)
        # 含义：既要强度高，又要主要能量集中在大的组织区域，而不是散落的噪点
        connectivity_ratio = max_component_size / (pixel_count + 1e-8)
        score = total_intensity * connectivity_ratio
        return score
    
    return 0.0

def calculate_metrics(original, prediction, mask=None):
    """
    计算 Masked 图像质量评估指标: PSNR, SSIM, MAE, MSE
    重点：SSIM 现在会计算全图 Map，然后只取 Mask 区域的均值。
    """
    original = np.asarray(original, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    
    if original.shape != prediction.shape:
        raise ValueError("original 和 prediction 的形状必须相同")

    # 计算原始数据的最大值作为数据范围
    orig_max = float(np.max(original)) if np.max(original) > 0 else 1.0

    # 1. 非负裁剪
    prediction_clipped = np.maximum(prediction, 0.0)

    # 2. 确定 Mask
    # 如果外部没传 Mask，默认创建一个基于阈值的 Mask (排除纯黑背景)
    if mask is None:
        # 阈值设为最大值的 0.1%，比纯 0 更鲁棒
        threshold = orig_max * 0.001 
        mask = original > threshold
    
    mask = np.asarray(mask, dtype=bool)

    # 如果 Mask 为空（全是背景），返回 0
    if not np.any(mask):
        return {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0}

    # 3. 提取 Mask 区域的像素进行 MSE/MAE/PSNR 计算
    orig_valid = original[mask]
    pred_valid = prediction_clipped[mask]
    
    # 计算 MSE & MAE (只针对 Mask 区域)
    mse = np.mean((orig_valid - pred_valid) ** 2)
    mae = np.mean(np.abs(orig_valid - pred_valid))
    
    # 计算 PSNR (基于 Masked MSE，但 Peak Value 使用全局最大值)
    if mse > 0:
        psnr = 20 * np.log10(orig_max) - 10 * np.log10(mse)
    else:
        psnr = 100.0 # 完美匹配

    # 4. 计算 SSIM (基于 Mask)
    # 准备归一化数据 [0, 1]
    orig_norm = original / (orig_max + 1e-12)
    pred_norm = prediction_clipped / (orig_max + 1e-12)
    
    ssim_value = 0.0
    
    import torch
    import torch.nn.functional as F
    
    a = torch.from_numpy(pred_norm).unsqueeze(0).unsqueeze(0).float()
    b = torch.from_numpy(orig_norm).unsqueeze(0).unsqueeze(0).float()
    
    # 标准 SSIM 参数
    C1 = (0.01 * 1) ** 2
    C2 = (0.03 * 1) ** 2
    
    # 使用 reflect padding 减少边界效应，之后所有 avg_pool2d 使用 padding=0 保持尺寸一致
    a = F.pad(a, (5,5,5,5), mode='reflect')
    b = F.pad(b, (5,5,5,5), mode='reflect')
    mu_x = F.avg_pool2d(a, kernel_size=11, stride=1, padding=0)
    mu_y = F.avg_pool2d(b, kernel_size=11, stride=1, padding=0)
    
    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y
    
    # 注意：在对已 pad 的张量做 avg_pool2d 时，padding 必须和上面一致（这里用 0）
    sigma_x_sq = F.avg_pool2d(a * a, kernel_size=11, stride=1, padding=0) - mu_x_sq
    sigma_y_sq = F.avg_pool2d(b * b, kernel_size=11, stride=1, padding=0) - mu_y_sq
    sigma_xy = F.avg_pool2d(a * b, kernel_size=11, stride=1, padding=0) - mu_xy
    
    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
            ((mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2))
    
    # 【关键】只取 Mask 区域的平均值
    ssim_map_np = ssim_map.squeeze().cpu().numpy()
    ssim_value = float(np.mean(ssim_map_np[mask]))

    return {
        'psnr': psnr,
        'ssim': ssim_value,
        'mae': mae,
        'mse': mse
    }

def evaluate_hr_cube(hr_cube, original_hr_cube=None, calc_high_quality=True):
    """
    评估HR图像立方体质量。
    【修改点】加入 Top-K 筛选机制，只报告高质量通道的指标。
    """
    # 如果未提供原始HR，仅返回统计
    if original_hr_cube is None:
        non_zero = hr_cube[hr_cube > 0]
        stats = {
            'min': hr_cube.min(),
            'max': hr_cube.max(),
            'mean': hr_cube.mean(),
            'non_zero_mean': non_zero.mean() if len(non_zero) > 0 else 0
        }
        return {'type': 'stats_only', 'stats': stats}
    
    # 确保维度匹配
    h, w, c = hr_cube.shape
    orig_h, orig_w, orig_c = original_hr_cube.shape
    
    if h != orig_h or w != orig_w or c != orig_c:
        print(f"警告：裁剪维度以匹配: ({h}x{w}x{c}) vs ({orig_h}x{orig_w}x{orig_c})")
        min_h, min_w, min_c = min(h, orig_h), min(w, orig_w), min(c, orig_c)
        hr_cube = hr_cube[:min_h, :min_w, :min_c]
        original_hr_cube = original_hr_cube[:min_h, :min_w, :min_c]
    
    h, w, c = hr_cube.shape
    
    # 存储详细结果的列表
    # 格式: {'metrics': dict, 'quality_score': float, 'channel_idx': int}
    detailed_results = []

    print(f"开始评估 {c} 个通道 (筛选模式: {EVAL_SORT_METRIC if EVAL_USE_TOP_K else 'ALL'})...")

    for i in tqdm(range(c), desc="计算指标"):
        hr_channel = hr_cube[:, :, i]
        orig_channel = original_hr_cube[:, :, i]
        
        ch_max = orig_channel.max()
        
        # 1. 计算该通道的质量分数 (基于原始 GT 图像)
        # 我们希望找到在 Ground Truth 中本身就是高质量的图，看模型恢复得怎么样
        q_score = calculate_image_quality_score(orig_channel, method=EVAL_SORT_METRIC)
        
        # 如果通道本身全是 0 (无信号通道)，直接跳过或给0分
        if ch_max <= 1e-6:
            metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0}
            detailed_results.append({'metrics': metrics, 'quality_score': 0.0, 'channel_idx': i})
            continue
            
        threshold = ch_max * 0.001
        
        # Mask 定义：只计算原始图像中大于阈值的点
        mask = orig_channel > threshold
        
        # 确保 Mask 至少有几个像素
        if mask.sum() < 5:
            metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0}
        else:
            metrics = calculate_metrics(orig_channel, hr_channel, mask)
            
        detailed_results.append({
            'metrics': metrics, 
            'quality_score': q_score, 
            'channel_idx': i
        })

    # --- 筛选逻辑 ---
    
    # 1. 按质量分数降序排序
    detailed_results.sort(key=lambda x: x['quality_score'], reverse=True)
    
    # 2. 决定取多少个通道
    total_valid = len([r for r in detailed_results if r['metrics']['psnr'] > 0])
    
    if EVAL_USE_TOP_K:
        # 取前 K 个，但不能超过实际有效通道数
        top_k = min(EVAL_TOP_K_NUM, total_valid)
        print(f"正在筛选 Top {top_k} (Total Valid: {total_valid}) 个最佳通道进行平均计算...")
        selected_results = detailed_results[:top_k]
        selection_tag = f"Top {top_k}"
    else:
        # 使用所有有效通道
        selected_results = [r for r in detailed_results if r['metrics']['psnr'] > 0]
        selection_tag = "All Valid"

    # 3. 计算平均指标
    avg_metrics = {'psnr': 0.0, 'ssim': 0.0, 'mae': 0.0, 'mse': 0.0}
    count = 0
    
    # 用于绘图的纯指标列表
    final_channel_metrics = []
    
    for item in selected_results:
        m = item['metrics']
        # 再次确保只统计有效的
        if m['psnr'] > 0:
            for k in avg_metrics:
                avg_metrics[k] += m[k]
            final_channel_metrics.append(m)
            count += 1
            
    if count > 0:
        for k in avg_metrics:
            avg_metrics[k] /= count

    print(f"评估完成。筛选范围: {selection_tag}, 实际计算通道数: {count}")

    return {
        'type': 'full_comparison',
        'average_metrics': avg_metrics,
        'channel_metrics': final_channel_metrics, # 只返回筛选后的用于绘图
        'valid_channels': count,
        'total_channels': c,
        'selection_tag': selection_tag # 用于后续打印或保存文件名
    }

def plot_channel_metrics(channel_metrics, output_path, show_high_quality=True):
    """
    绘制每个通道的评估指标小提琴图，并保存为PNG文件。
    已移除高质量通道分组，只绘制全部通道。
    """
    # 只绘制全部通道，不区分高质量
    psnr_all = [m['psnr'] for m in channel_metrics if m['psnr'] > 0]
    ssim_all = [m['ssim'] for m in channel_metrics if m['ssim'] is not None and m['ssim'] > 0]
    mae_all = [m['mae'] for m in channel_metrics if m['mae'] < float('inf')]
    mse_all = [m['mse'] for m in channel_metrics if m['mse'] < float('inf')]

    fig, axes = plt.subplots(1, 4, figsize=(20, 6))
    fig.suptitle('Channel Metrics Distribution', fontsize=16)

    # PSNR
    ax = axes[0]
    vplt = ax.violinplot([psnr_all], showmeans=True, showmedians=True)
    ax.set_title('PSNR (dB)')
    ax.set_ylabel('PSNR')
    ax.set_xticks([1])
    ax.set_xticklabels(['All'])
    ax.grid(True, alpha=0.3)
    if psnr_all:
        ax.text(0.05, 0.95, f'Avg: {np.mean(psnr_all):.2f}dB', transform=ax.transAxes, fontsize=10, va='top')

    # SSIM
    ax = axes[1]
    vplt = ax.violinplot([ssim_all], showmeans=True, showmedians=True)
    ax.set_title('SSIM')
    ax.set_ylabel('SSIM')
    ax.set_xticks([1])
    ax.set_xticklabels(['All'])
    ax.grid(True, alpha=0.3)
    if ssim_all:
        ax.text(0.05, 0.95, f'Avg: {np.mean(ssim_all):.4f}', transform=ax.transAxes, fontsize=10, va='top')

    # MAE
    ax = axes[2]
    vplt = ax.violinplot([mae_all], showmeans=True, showmedians=True)
    ax.set_title('MAE')
    ax.set_ylabel('MAE')
    ax.set_xticks([1])
    ax.set_xticklabels(['All'])
    ax.grid(True, alpha=0.3)
    if mae_all:
        ax.text(0.05, 0.95, f'Avg: {np.mean(mae_all):.6f}', transform=ax.transAxes, fontsize=10, va='top')

    # MSE
    ax = axes[3]
    vplt = ax.violinplot([mse_all], showmeans=True, showmedians=True)
    ax.set_title('MSE')
    ax.set_ylabel('MSE')
    ax.set_xticks([1])
    ax.set_xticklabels(['All'])
    ax.grid(True, alpha=0.3)
    if mse_all:
        ax.text(0.05, 0.95, f'Avg: {np.mean(mse_all):.6f}', transform=ax.transAxes, fontsize=10, va='top')

    plt.tight_layout()
    plot_path = output_path.replace('.imzML', '_channel_metrics.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"通道指标分析图已保存到: {plot_path}")
    print(f"  - 通道数: {len(psnr_all)}, 平均PSNR: {np.mean(psnr_all) if psnr_all else 0:.2f}dB")
    print(f"  - 平均SSIM: {np.mean(ssim_all) if ssim_all else 0:.4f}")

def run_gui_evaluation(args, hr_cube, reference_mzs):
    """抽取 GUI 评估流程，已移除高质量通道相关内容"""
    root = Tk(); root.withdraw()
    evaluate_option = messagebox.askyesno(
        "评估选项",
        "是否要计算PSNR等评估指标？\n\n如果选择是，您将需要提供原始高分辨率imzML文件进行比较。"
    )
    if not evaluate_option:
        root.destroy()
        return
    print("请选择用于比较的原始高分辨率imzML文件...")
    original_hr_path = filedialog.askopenfilename(
        title="选择原始高分辨率imzML文件",
        filetypes=[("imzML文件", "*.imzML")]
    )
    if not original_hr_path:
        root.destroy()
        return
    print(f"加载原始HR文件进行比较: {original_hr_path}")
    
    # 添加内存检查
    import psutil
    memory = psutil.virtual_memory()
    print(f"系统内存状态: 总共 {memory.total / (1024**3):.1f} GB, 可用 {memory.available / (1024**3):.1f} GB")
    
    try:
        original_hr_cube, _, _ = load_imzml_to_cube(original_hr_path, reference_mzs)
        if original_hr_cube is None:
            print("加载原始HR文件失败")
            root.destroy()
            return
    except MemoryError:
        print("内存不足: 无法加载原始高分辨率文件")
        messagebox.showerror("内存错误", "系统内存不足，无法加载原始高分辨率文件。\n\n建议:\n1. 关闭其他程序\n2. 增加系统内存\n3. 减少参考m/z数量")
        root.destroy()
        return
    except Exception as e:
        print(f"加载原始HR文件时出错: {e}")
        messagebox.showerror("加载错误", f"加载原始HR文件失败: {str(e)}")
        root.destroy()
        return
    
    root.destroy()
    print("计算评估指标...")
    # === 新增：中心裁剪预测和真实HR到共同区域 ===
    # 确保 hr_cube 可用（可能在保存失败/内存不足时被删除）
    if locals().get('hr_cube', None) is None:
        backup_path = args.output.replace('.imzML', '_backup.npy')
        if os.path.isfile(backup_path):
            try:
                hr_cube = np.load(backup_path)
                print(f"已从备份加载 hr_cube: {backup_path}")
            except Exception as e:
                print(f"无法从备份加载 hr_cube: {e}")
                print("跳过评估。")
                return
        else:
            print("hr_cube 不可用，跳过评估。")
            return

    h_pred, w_pred, _ = hr_cube.shape
    h_true, w_true, _ = original_hr_cube.shape
    h_target = min(h_pred, h_true)
    w_target = min(w_pred, w_true)
    h_start_pred = (h_pred - h_target) // 2
    w_start_pred = (w_pred - w_target) // 2
    hr_cube_cropped = hr_cube[h_start_pred : h_start_pred + h_target,
                             w_start_pred : w_start_pred + w_target, :]
    h_start_true = (h_true - h_target) // 2
    w_start_true = (w_true - w_target) // 2
    original_hr_cropped = original_hr_cube[h_start_true : h_start_true + h_target,
                                           w_start_true : w_start_true + w_target, :]
    # 用裁剪后的数据计算评估指标
    eval_results = evaluate_hr_cube(hr_cube_cropped, original_hr_cropped)
    # 输出评估结果
    print("\n===== 评估结果 =====")
    print(f"筛选策略: {eval_results.get('selection_tag', 'Unknown')}")
    print(f"  平均PSNR: {eval_results['average_metrics']['psnr']:.2f} dB")
    print(f"  平均SSIM: {eval_results['average_metrics']['ssim']:.4f}")
    print(f"  平均MAE: {eval_results['average_metrics']['mae']:.6f}")
    print(f"  平均MSE: {eval_results['average_metrics']['mse']:.6f}")
    print(f"  统计通道数: {eval_results['valid_channels']}")
    
    # 保存评估结果
    eval_output_path = args.output.replace('.imzML', '_evaluation.txt')
    with open(eval_output_path, 'w') as f:
        f.write("超分辨率重建评估结果\n")
        f.write("====================\n\n")
        f.write(f"原始HR文件: {original_hr_path}\n")
        f.write(f"重建HR文件: {args.output}\n")
        f.write(f"筛选策略: {eval_results.get('selection_tag', 'Unknown')} (Best Quality Channels)\n\n")
        f.write(f"平均PSNR: {eval_results['average_metrics']['psnr']:.4f} dB\n")
        f.write(f"平均SSIM: {eval_results['average_metrics']['ssim']:.4f}\n")
        f.write(f"平均MAE: {eval_results['average_metrics']['mae']:.6f}\n")
        f.write(f"平均MSE: {eval_results['average_metrics']['mse']:.6f}\n")
        f.write(f"统计通道数: {eval_results['valid_channels']}\n\n")
    print(f"评估结果已保存到: {eval_output_path}")
    
    # 添加绘制图表的选项
    plot_option = messagebox.askyesno("绘制图表", 
                                    "是否要绘制各通道的评估指标小提琴图？\n\n这将生成一个PNG文件，显示每个通道的PSNR、SSIM、MAE和MSE分布。")
    
    if plot_option:
        print("正在生成通道指标小提琴图...")
        # 正确地将评估指标 eval_results['channel_metrics'] 传递给绘图函数
        plot_channel_metrics(eval_results['channel_metrics'], args.output)
        print("图表生成完成。")

def load_global_norm_json(path="global_norm_params.json"):
    """读取训练阶段计算的全局归一化参数JSON；不存在则返回None"""
    import json, os
    if not os.path.isfile(path):
        print(f"未找到全局归一化JSON: {path}，回退到输入文件即时统计")
        return None
    try:
        with open(path, 'r') as f:
            d = json.load(f)
        # 新增：容错校正，保证物理非负
        fixed = False
        if 'linear' in d and isinstance(d['linear'], dict):
            if d['linear'].get('min', 0.0) < 0.0:
                d['linear']['min'] = 0.0
                fixed = True
        if 'log' in d and isinstance(d['log'], dict):
            if d['log'].get('min_log', 0.0) < 0.0:
                d['log']['min_log'] = 0.0
                fixed = True
        if fixed:
            print("⚠ 检测到全局归一化JSON包含负的最小值，已在推理时校正为0（建议重新生成该JSON）")
        print(f"[推理加载全局归一化] linear=({d['linear']['min']:.3f},{d['linear']['max']:.3f}) "
              f"log=({d['log']['min_log']:.3f},{d['log']['max_log']:.3f})")
        return d
    except Exception as e:
        print(f"读取全局归一化JSON失败: {e}")
        return None

def main():
    try:
        args = parse_args()
        # Ensure hr_cube is always defined to avoid "may be unbound" warnings
        hr_cube = None
        device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')

        print(f"使用设备: {device}")
        
        # 检查CUDA可用性和设备兼容性
        if args.device == 'cuda' and torch.cuda.is_available():
            print(f"CUDA设备信息: {torch.cuda.get_device_name(device)}")
            print(f"CUDA内存: {torch.cuda.get_device_properties(device).total_memory / 1024**3:.1f} GB")
        elif args.device == 'cuda' and not torch.cuda.is_available():
            print("警告: 请求使用CUDA但CUDA不可用，改用CPU")
            device = torch.device('cpu')

        # 只加载模型一次，避免重复输出
        print(f"\n正在加载模型: {args.model}")
        model, norm_strategy, global_scale_factor, sr_factor, downsample_method, file_log_params_trained, global_norm_ckpt = load_model(args.model, device)
        # 移除强制启用 BBDM
        if hasattr(model, 'diffusion'):
            print(f"BBDM 标志: {model.diffusion.use_bbdm}")
        
        # 优化：只在开始时验证一次Dropout状态
        verify_dropout_status(model)
        # 新增：推理阶段同步 log 域标记
        if hasattr(model, 'diffusion') and norm_strategy == 'log_unified_diffusion_norm':
            try:
                model.diffusion.use_log_domain = True
                print("✓ 推理阶段: diffusion.use_log_domain = True")
            except Exception as e:
                print(f"设置 use_log_domain 失败: {e}")
        # 使用模型返回的sr_factor覆盖命令行参数
        downsample_factor = sr_factor

        # 打印配置信息，确保只输出一次
        PATCH_SIZE_HR = PATCH_SIZE_LR * downsample_factor
        STEP_HR = STEP_LR * downsample_factor

        print(f"\n===== 最终配置 =====")
        print(f"  - 设备: {device}")
        print(f"  - 模型结构: 使用GroupNorm + LeakyReLU/SiLU激活函数")
        print(f"  - LR Patch大小: {PATCH_SIZE_LR}")
        print(f"  - HR Patch大小: {PATCH_SIZE_HR}")
        print(f"  - LR步长: {STEP_LR}")
        print(f"  - HR步长: {STEP_HR}")
        print(f"  - 放大倍数: {downsample_factor}")
        print(f"  - 归一化策略: {norm_strategy}")
        print(f"  - 全局缩放因子: {global_scale_factor}")
        print(f"  - 下采样方法: {downsample_method}")
        print(f"  - 扩散采样步数: {args.sampling_steps if args.sampling_steps is not None else DIFFUSION_SAMPLING_STEPS}")
        print(f"  - 扩散随机因子eta: {args.eta if args.eta is not None else DIFFUSION_ETA}")
        print(f"=====================\n")

        # === 逻辑优化：归一化参数加载 (合并模式) ===
        # 1. 以模型权重中的参数为基础 (如果存在)
        global_norm = global_norm_ckpt if global_norm_ckpt is not None else {}
        if global_norm_ckpt is not None:
            print("✓ 已从模型权重加载基础归一化参数")

        # 2. 尝试加载外部 JSON
        # 策略优化：优先查找模型所在目录，其次查找当前工作目录
        json_norm = None
        if args.model:
            model_dir = os.path.dirname(args.model)
            json_path_model = os.path.join(model_dir, "global_norm_params.json")
            json_norm = load_global_norm_json(json_path_model)
            if json_norm:
                print(f"✓ 从模型目录加载 JSON: {json_path_model}")

        if json_norm is None:
            # 回退查找当前目录
            json_norm = load_global_norm_json("global_norm_params.json")
            if json_norm:
                print(f"✓ 从当前目录加载 JSON: global_norm_params.json")
        
        # 3. 合并逻辑：外部 JSON 补充/覆盖模型权重
        #    关键点：如果 JSON 是旧的（只有 linear/log），它不会清除模型权重里的 sqrt_unified
        if json_norm:
            print("✓ 合并外部 JSON 参数")
            for k, v in json_norm.items():
                global_norm[k] = v
        
        # 4. 最终检查
        if not global_norm:
            global_norm = None
            print("⚠️ 未找到任何全局归一化参数 (JSON缺失且模型权重中未保存)")
        else:
            keys = list(global_norm.keys())
            print(f"✓ 最终生效的归一化参数键: {keys}")
            if 'sqrt_unified' in global_norm:
                print(f"  - Sqrt Max: {global_norm['sqrt_unified'].get('global_sqrt_max', 'N/A'):.4f}")

        # 修改加载参考m/z的逻辑，优化内存清理
        if not args.ref_mz:
            print("未提供 ref_mz 文件，将从输入 imzML 中提取所有 m/z")
            parserIMZ = ImzMLParser(args.input)
            
            # 获取所有光谱的坐标
            coordinates = parserIMZ.coordinates
            total_spectra = len(coordinates)
            print(f"正在从 {total_spectra} 个光谱中提取m/z值...")
            
            # 首先采样部分光谱以估计m/z值数量
            max_spectra_to_sample = min(total_spectra, 10000)  # 最多采样1000个光谱
            sample_indices = np.linspace(0, total_spectra-1, max_spectra_to_sample, dtype=int)
            
            print(f"采样 {max_spectra_to_sample} 个光谱以估计m/z值数量...")
            sample_mzs = []
            for i in tqdm(sample_indices, desc="采样m/z值"):
                mz_array, _ = parserIMZ.getspectrum(i)
                sample_mzs.extend(mz_array)
            
            # 估计唯一m/z值的数量
            unique_sample_mzs = np.unique(sample_mzs)
            estimated_total_unique_mzs = len(unique_sample_mzs) * (total_spectra / max_spectra_to_sample)
            estimated_memory_gb = estimated_total_unique_mzs * 4 / (1024**3) # 估计单个通道内存需求(GB)
            
                       
            print(f"估计唯一m/z值数量: {estimated_total_unique_mzs:.0f}")
            print(f"处理全部数据估计需要内存: {estimated_memory_gb:.2f} GB")
            
            # 确定bin宽度
            bin_width = args.bin_width
            
            # 在GUI模式下，询问用户是否调整binning宽度和最大m/z数量
            if len(sys.argv) == 1 and estimated_total_unique_mzs > 5000:
                root = Tk()
                root.withdraw()
                
                # 显示警告，询问操作
                msg = (f"检测到约 {estimated_total_unique_mzs:.0f} 个唯一m/z值，\n"
                       f"处理全部数据可能需要大量内存。\n\n"
                       f"请选择如何处理m/z值:")
                
                options = ["使用默认binning (0.01 Da)", 
                          "自定义binning宽度", 
                          "限制最大m/z数量", 
                          "取消处理"]
                
                choice = simpledialog.askinteger(
                    "m/z值处理策略",
                    msg + "\n\n" + "\n".join([f"{i+1}. {opt}" for i, opt in enumerate(options)]),
                    minvalue=1,
                    maxvalue=len(options),
                    initialvalue=1
                )
                
                if choice == 4 or choice is None:
                    print("用户取消了处理")
                    root.destroy()
                    return
                
                if choice == 2:  # 自定义binning宽度
                   
                    custom_bin_width = simpledialog.askfloat(
                        "设置binning宽度",
                        "请输入m/z binning宽度 (Da):",
                        minvalue=0.001,
                        maxvalue=1.0,
                        initialvalue=0.01
                    )
                   
                    if custom_bin_width:
                        bin_width = custom_bin_width
                

                
                if choice == 3:  # 限制最大m/z数量
                    max_mzs = simpledialog.askinteger(
                        "限制m/z数量",
                        "请输入最大处理的m/z值数量:",
                        minvalue=100,
                        maxvalue=100000,
                        initialvalue=args.max_mzs
                    )
                    if max_mzs:
                        args.max_mzs = max_mzs
                
                root.destroy()
            
            print(f"使用binning宽度: {bin_width} Da")
            print(f"最大处理的m/z值数量: {args.max_mzs}")
            
            # 清除采样数据并开始提取完整的m/z集合
            del sample_mzs, unique_sample_mzs
            all_mzs = set()  # 使用集合减少内存使用
            
            # 对所有光谱的m/z进行binning处理
            for i in tqdm(range(total_spectra), desc="提取并binning m/z值"):
                mz_array, _ = parserIMZ.getspectrum(i)
                # 应用binning
                binned_mzs = bin_mzs(mz_array, bin_width)
                all_mzs.update(binned_mzs)  # 修复：binned_mzs 而不是 binnedzs
                
                # 优化：减少内存清理频率，从500改为2000
                if (i+1) % 2000 == 0:
                    gc.collect()
            
            # 转换为数组并排序
            all_mzs_array = np.array(list(all_mzs))
            all_mzs_array.sort()
            
            # 如果m/z值数量超过限制，进行降采样
            if len(all_mzs_array) > args.max_mzs:
                print(f"m/z值数量 ({len(all_mzs_array)}) 超过限制 ({args.max_mzs})，进行降采样...")
                indices = np.linspace(0, len(all_mzs_array)-1, args.max_mzs, dtype=int)
                reference_mzs = all_mzs_array[indices]
            else:
                reference_mzs = all_mzs_array
            
            del parserIMZ, all_mzs, all_mzs_array
            gc.collect()
            print(f"从输入文件提取了 {len(reference_mzs)} 个唯一 m/z 值")
            
            # 保存提取的m/z值，方便下次使用
            mz_save_path = args.input.replace(".imzML", "_extracted_mzs.npy")
            np.save(mz_save_path, reference_mzs)
            print(f"已将提取的m/z值保存到: {mz_save_path}")
        else:
            reference_mzs = np.load(args.ref_mz)
            # reference_mzs = np.unique(reference_mzs)
            print(f"从参考文件中加载了 {len(reference_mzs)} 个唯一 m/z 值")

        # ====== 统一m/z通道聚类处理 ======
        from sklearn.cluster import DBSCAN
        mz_tolerance = MZ_TOLERANCE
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

        # 加载输入LR图像
        print(f"\n正在加载输入文件: {args.input}")
        # 抑制pyimzml的警告输出
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lr_cube, height, width = load_imzml_to_cube(args.input, reference_mzs)
        
        if lr_cube is None:
            print("加载输入图像失败!")
            return
        
        print(f"输入LR图像大小: {height}x{width}, 预计输出HR图像大小: {height*downsample_factor}x{width*downsample_factor}")
        
        # === 新增：显示坐标信息用于诊断 ===
        try:
            parser = ImzMLParser(args.input)
            coords = np.array(parser.coordinates)
            unique_x = np.unique(coords[:, 0])
            unique_y = np.unique(coords[:, 1])
            print(f"LR文件坐标系统信息:")
            print(f"  - X坐标: 范围={unique_x[0]}~{unique_x[-1]}, 数量={len(unique_x)}")
            print(f"  - Y坐标: 范围={unique_y[0]}~{unique_y[-1]}, 数量={len(unique_y)}")
            if len(unique_x) > 1:
                x_diffs = np.diff(np.sort(unique_x))
                common_x_diff = np.bincount(x_diffs).argmax()
                print(f"  - X间距: 最常见={common_x_diff}")
            if len(unique_y) > 1:
                y_diffs = np.diff(np.sort(unique_y))
                common_y_diff = np.bincount(y_diffs).argmax()
                print(f"  - Y间距: 最常见={common_y_diff}")
        except Exception as e:
            print(f"无法分析LR文件坐标系统: {e}")
            
        # === 新增：添加信号强度统计信息用于诊断 ===
        non_zero_lr = lr_cube[lr_cube > 0]
        if len(non_zero_lr) > 0:
            print(f"LR数据统计信息:")
            print(f"  - 最小值(非零): {np.min(non_zero_lr):.2f}")
            print(f"  - 最大值: {np.max(lr_cube):.2f}")
            print(f"  - 平均值(非零): {np.mean(non_zero_lr):.2f}")
            print(f"  - 95%分位点: {np.percentile(non_zero_lr, 95):.2f}")
        
        # 应用模型进行超分辨率处理
        print("应用模型生成超分辨率图像中...")
        hr_cube = apply_model_to_image(
            model, lr_cube, PATCH_SIZE_LR, STEP_LR, args.batch_size, device,
            downsample_factor=downsample_factor,
            norm_strategy=norm_strategy,
            global_scale_factor=global_scale_factor,
            global_max_log_override=args.global_max_log,
            sampling_steps=args.sampling_steps,
            eta=args.eta,
            allow_norm_fallback=args.allow_norm_fallback,
            global_norm=global_norm  # 可能来自权重
        )

        # === 新增：HR数据分析 ===
        non_zero_hr = hr_cube[hr_cube > 0]
        if len(non_zero_hr) > 0:
            print(f"\nHR数据统计信息:")
            print(f"  - 最小值(非零): {np.min(non_zero_hr):.2f}")
            print(f"  - 最大值: {np.max(hr_cube):.2f}")
            print(f"  - 平均值(非零): {np.mean(non_zero_hr):.2f}")
            print(f"  - 95%分位点: {np.percentile(non_zero_hr, 95):.2f}")
            
            # 计算和显示强度变化比例
            lr_max = np.max(lr_cube)
            hr_max = np.max(hr_cube)
            ratio = hr_max / lr_max if lr_max > 0 else 0

            print(f"LR->HR最大强度比例: {ratio:.4f}×")

        # 添加基本检查，确保HR数据有效
        if hr_cube is None or hr_cube.size == 0:
            raise ValueError("生成的高分辨率数据无效")
        
        if np.all(hr_cube == 0):
            print("警告: 生成的高分辨率数据全为零，可能存在问题")
            
        # 检查是否有NaN或无限值
        if np.any(~np.isfinite(hr_cube)):
            print("警告: 生成的高分辨率数据包含NaN或无限值，已修正")
            hr_cube = np.nan_to_num(hr_cube, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 保存结果之前释放所有不必要的内存
        del lr_cube  # 不再需要LR图像
        gc.collect()
        
        # 在保存之前添加验证步骤
        try:
            print("开始保存结果到imzML文件...")
            
            # 释放GPU内存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model.cpu()
            del model
            gc.collect()
            
            # 检查HR数据中是否有足够的非零值
            non_zero_ratio = np.count_nonzero(hr_cube) / hr_cube.size
            print(f"HR数据中非零值比例: {non_zero_ratio:.6f}")
            
            # HR数据统计信息
            print(f"HR数据统计: 最小值={hr_cube.min()}, 最大值={hr_cube.max()}, 平均值={hr_cube.mean()}")
            
            # 使用转置后的数据保存
            save_imzml(hr_cube, reference_mzs, args.output, args.input)
            print(f"超分辨率处理完成，结果已保存到 {args.output}")
            
        except MemoryError as me:
            print(f"保存时内存不足: {str(me)}")
            print("尝试使用更节省内存的方法保存...")
            
            # 内存优化方案：逐通道保存为npy文件
            backup_path = args.output.replace('.imzML', '_backup.npy')
            np.save(backup_path, hr_cube)
            print(f"已将数据备份到 {backup_path}")
            
            # 清理内存
            del hr_cube
            gc.collect()

        # 检测是否需要进行PSNR评估
        if len(sys.argv) == 1:  # GUI模式
            # 添加评估选项对话框
            root = Tk()
            root.withdraw()
            evaluate_option = messagebox.askyesno("评估选项", 
                                                "是否要计算PSNR等评估指标？\n\n如果选择是，您将需要提供原始高分辨率imzML文件进行比较。")
            if evaluate_option:
                print("请选择用于比较的原始高分辨率imzML文件...")
                original_hr_path = filedialog.askopenfilename(
                    title="选择原始高分辨率imzML文件", 
                    filetypes=[("imzML文件", "*.imzML")]
                )
                if original_hr_path:
                    print(f"加载原始HR文件进行比较: {original_hr_path}")
                    original_hr_cube, orig_hr_height, orig_hr_width = load_imzml_to_cube(
                        original_hr_path, reference_mzs
                    )
                    print("计算评估指标...")
                    # === 新增：中心裁剪预测和真实HR到共同区域 ===
                    # 在访问 hr_cube 之前确保其已定义；否则尝试从备份加载或跳过评估
                    hr_cube_local = locals().get('hr_cube', None)
                    if hr_cube_local is None:
                        backup_path = args.output.replace('.imzML', '_backup.npy')
                        if os.path.isfile(backup_path):
                            try:
                                hr_cube_local = np.load(backup_path)
                                print(f"已从备份加载 hr_cube: {backup_path}")
                            except Exception as e:
                                print(f"无法从备份加载 hr_cube: {e}")
                                print("跳过评估。")
                                return
                        else:
                            print("hr_cube 不可用，跳过评估。")
                            return
                    # 确保后续代码使用已绑定的 hr_cube 变量
                    hr_cube = hr_cube_local

                    h_pred, w_pred, _ = hr_cube.shape
                    h_true, w_true, _ = original_hr_cube.shape
                    h_target = min(h_pred, h_true)
                    w_target = min(w_pred, w_true)
                    h_start_pred = (h_pred - h_target) // 2
                    w_start_pred = (w_pred - w_target) // 2
                    hr_cube_cropped = hr_cube[h_start_pred : h_start_pred + h_target,
                                             w_start_pred : w_start_pred + w_target, :]
                    h_start_true = (h_true - h_target) // 2
                    w_start_true = (w_true - w_target) // 2
                    original_hr_cropped = original_hr_cube[h_start_true : h_start_true + h_target,
                                                           w_start_true : w_start_true + w_target, :]
                    # 用裁剪后的数据计算评估指标
                    eval_results = evaluate_hr_cube(hr_cube_cropped, original_hr_cropped)
                    print("\n===== 评估结果 =====")
                    print(f"所有有效通道:")
                    print(f"  平均PSNR: {eval_results['average_metrics']['psnr']:.2f} dB")
                    print(f"  平均SSIM: {eval_results['average_metrics']['ssim']:.4f}")
                    print(f"  平均MAE: {eval_results['average_metrics']['mae']:.6f}")
                    print(f"  平均MSE: {eval_results['average_metrics']['mse']:.6f}")
                    print(f"  有效通道数: {eval_results['valid_channels']}/{eval_results['total_channels']}")
                    eval_output_path = args.output.replace('.imzML', '_evaluation.txt')
                    with open(eval_output_path, 'w') as f:
                        f.write("超分辨率重建评估结果\n")
                        f.write("====================\n\n")
                        f.write(f"原始HR文件: {original_hr_path}\n")
                        f.write(f"重建HR文件: {args.output}\n\n")
                        f.write(f"[所有有效通道]\n")
                        f.write(f"平均PSNR: {eval_results['average_metrics']['psnr']:.4f} dB\n")
                        f.write(f"平均SSIM: {eval_results['average_metrics']['ssim']:.4f}\n")
                        f.write(f"平均MAE: {eval_results['average_metrics']['mae']:.6f}\n")
                        f.write(f"平均MSE: {eval_results['average_metrics']['mse']:.6f}\n")
                        f.write(f"有效通道数: {eval_results['valid_channels']}/{eval_results['total_channels']}\n\n")
                    print(f"评估结果已保存到: {eval_output_path}")
                    plot_option = messagebox.askyesno("绘制图表", 
                                                    "是否要绘制各通道的评估指标小提琴图？\n\n这将生成一个PNG文件，显示每个通道的PSNR、SSIM、MAE和MSE分布。")
                    
                    if plot_option:
                        print("正在生成通道指标小提琴图...")
                        plot_channel_metrics(eval_results['channel_metrics'], args.output)
                        print("图表生成完成。")
    except SystemExit as e:
        # 检查是否是用户主动退出（如在文件选择中取消）
        if e.code != 0:
            print("\n使用示例:")
            print("python apply_superres_unet.py --input input.imzML --output output.imzML --model model.pth --ref_mz ref_mzs.npy --batch_size 32 --device cuda")
            print("\n参数说明:")
            print("  --input: 输入低分辨率imzML文件路径")
            print("  --output: 输出高分辨率imzML文件路径")
            print("  --model: 训练好的模型路径")
            print("  --ref_mz: 参考m/z数组文件路径")
            print("  --batch_size: 推理批次大小 (默认: 32)")
            print("  --device: 使用设备，可选 'cuda' 或 'cpu' (默认: cuda)")

    except Exception as e:
        error_msg = f"发生错误: {str(e)}"
        print(error_msg)
        
        # 如果在GUI模式下，显示错误对话框
        if len(sys.argv) == 1:
            try:
                root = Tk()
                root.withdraw()
                messagebox.showerror("错误", error_msg)
                root.destroy()
            except:
                pass  # 如果显示错误对话框时也出错，就忽略
                
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
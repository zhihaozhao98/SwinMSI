import os
import subprocess
import argparse
import time
from datetime import datetime

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="渐进式超分辨率训练执行脚本")
    parser.add_argument('--method', type=str, choices=['average', 'skip'], default='skip',
                        help='下采样方法 (average 或 skip)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='每个阶段的训练轮数')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='初始学习率')
    parser.add_argument('--stages', type=str, default='2,4,8',
                        help='要训练的阶段，用逗号分隔，例如: 2,4,8')
    parser.add_argument('--start_stage', type=int, default=None,
                        help='起始阶段，如果指定，则仅从该阶段开始训练')
    parser.add_argument('--skip_existing', action='store_true',
                        help='如果已存在最终模型，则跳过该阶段')
    return parser.parse_args()

def main():
    """主函数，执行渐进式训练流程"""
    args = parse_args()
    
    # 切换到项目目录
    project_dir = r"G:\python\GitHub\models\ZZh-CSU-MSI-Super-Resolution-Reconstruction"
    os.chdir(project_dir)
    print(f"切换到项目目录: {project_dir}")
    
    # 解析需要训练的阶段
    try:
        stages = [int(s) for s in args.stages.split(',')]
        valid_stages = [s for s in stages if s in [2, 4, 8]]
        
        if not valid_stages:
            raise ValueError("没有有效的训练阶段。有效值为: 2, 4, 8")
        
        # 如果指定了起始阶段，则过滤掉之前的阶段
        if args.start_stage is not None:
            valid_stages = [s for s in valid_stages if s >= args.start_stage]
            if not valid_stages:
                raise ValueError(f"起始阶段 {args.start_stage} 之后没有有效的训练阶段")
            
        print(f"将按顺序训练以下阶段: {valid_stages}")
    except Exception as e:
        print(f"解析阶段参数时出错: {e}")
        print("使用默认阶段: [2, 4, 8]")
        valid_stages = [2, 4, 8]
        if args.start_stage is not None:
            valid_stages = [s for s in valid_stages if s >= args.start_stage]
    
    # 记录开始时间
    start_time = time.time()
    print(f"\n=== 渐进式超分辨率训练开始 [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ===")
    print(f"训练方法: {args.method}")
    print(f"训练阶段: {valid_stages}")
    print(f"每阶段轮数: {args.epochs}")
    print(f"批次大小: {args.batch_size}")
    print(f"学习率: {args.lr}")
    print("="*60)
    
    # 用于存储每个阶段的最佳模型路径
    previous_model = None
    
    # 逐阶段训练
    for i, stage in enumerate(valid_stages):
        print(f"\n--- 开始训练阶段 {i+1}/{len(valid_stages)}: x{stage} 超分辨率 ---")
        
        # 构建基础路径
        base_folder = r"D:\metaspace data"
        results_folder = os.path.join(base_folder, f"results_x{stage}_{args.method}")
        os.makedirs(results_folder, exist_ok=True)
        
        # 检查是否需要跳过此阶段
        if args.skip_existing:
            final_model_path = os.path.join(results_folder, f"unet_superres_x{stage}_final.pth")
            if os.path.exists(final_model_path):
                print(f"发现现有的 x{stage} 最终模型，跳过此阶段: {final_model_path}")
                previous_model = final_model_path
                continue
        
        # 构建命令
        cmd = [
            "python", "main.py",
            "--stage", str(stage),
            "--method", args.method,
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr)
        ]
        
        # 如果有前一阶段的模型，添加渐进式训练参数
        if previous_model:
            cmd.extend(["--progressive", "--model_path", previous_model])
        
        # 执行命令
        print(f"执行命令: {' '.join(cmd)}")
        try:
            process = subprocess.run(cmd, check=True)
            
            # 检查模型文件是否生成
            best_model_path = os.path.join(results_folder, f"unet_superres_x{stage}_best.pth")
            final_model_path = os.path.join(results_folder, f"unet_superres_x{stage}_final.pth")
            
            # 优先使用最佳模型作为下一阶段的输入
            if os.path.exists(best_model_path):
                previous_model = best_model_path
                print(f"阶段 x{stage} 训练完成，将使用最佳模型进行下一阶段: {best_model_path}")
            elif os.path.exists(final_model_path):
                previous_model = final_model_path
                print(f"阶段 x{stage} 训练完成，将使用最终模型进行下一阶段: {final_model_path}")
            else:
                print(f"警告: 未找到阶段 x{stage} 的模型文件!")
                # 如果找不到模型文件，尝试默认路径
                default_best = os.path.join(results_folder, "unet_superres_best_model.pth")
                if os.path.exists(default_best):
                    previous_model = default_best
                    print(f"使用默认最佳模型路径: {default_best}")
            
        except subprocess.CalledProcessError as e:
            print(f"阶段 x{stage} 训练失败: {e}")
            # 如果当前阶段失败但这不是第一个阶段，我们仍然可以尝试继续下一阶段
            if i > 0:
                retry = input(f"是否尝试继续训练下一阶段? [y/N]: ").strip().lower()
                if retry != 'y':
                    print("终止训练流程")
                    break
            else:
                print("首个阶段训练失败，终止训练流程")
                break
    
    # 训练完成
    end_time = time.time()
    total_time = end_time - start_time
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    print("\n=== 渐进式训练完成 ===")
    print(f"总耗时: {int(hours)}小时 {int(minutes)}分钟 {seconds:.2f}秒")
    print(f"完成阶段: {valid_stages}")
    if previous_model:
        print(f"最终模型: {previous_model}")
    print("="*60)

if __name__ == "__main__":
    main()
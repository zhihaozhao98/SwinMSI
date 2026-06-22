# --- repo-root path bootstrap (auto-added for the train/evaluation/preprocess layout) ---
import os as _os, sys as _sys
_repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)
# --- end bootstrap ---

import os
import subprocess
import argparse
import time
from datetime import datetime


def parse_args():
    parser = argparse.ArgumentParser(description="Progressive super-resolution training driver")
    parser.add_argument('--method', type=str, choices=['average', 'skip'], default='skip',
                        help='downsampling method (average or skip)')
    parser.add_argument('--epochs', type=int, default=100, help='epochs per stage')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='initial learning rate')
    parser.add_argument('--stages', type=str, default='2,4,8',
                        help='comma-separated stages to train, e.g. 2,4,8')
    parser.add_argument('--start_stage', type=int, default=None,
                        help='if set, only train from this stage onward')
    parser.add_argument('--data_root', type=str, default='data',
                        help='root folder that holds the per-stage results directories')
    parser.add_argument('--skip_existing', action='store_true',
                        help='skip a stage if its final model already exists')
    return parser.parse_args()


def main():
    args = parse_args()

    # parse the stages to train (valid stages are 2, 4, 8)
    try:
        stages = [int(s) for s in args.stages.split(',')]
        valid_stages = [s for s in stages if s in [2, 4, 8]]
        if not valid_stages:
            raise ValueError("no valid training stage; valid values are 2, 4, 8")
        if args.start_stage is not None:
            valid_stages = [s for s in valid_stages if s >= args.start_stage]
            if not valid_stages:
                raise ValueError(f"no valid stage at or after start_stage {args.start_stage}")
        print(f"training stages in order: {valid_stages}")
    except Exception as e:
        print(f"failed to parse stages ({e}); using default [2, 4, 8]")
        valid_stages = [2, 4, 8]
        if args.start_stage is not None:
            valid_stages = [s for s in valid_stages if s >= args.start_stage]

    start_time = time.time()
    print(f"\n=== progressive SR training started [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ===")
    print(f"method={args.method}  stages={valid_stages}  epochs={args.epochs} "
          f"batch_size={args.batch_size}  lr={args.lr}")
    print("=" * 60)

    previous_model = None
    for i, stage in enumerate(valid_stages):
        print(f"\n--- stage {i + 1}/{len(valid_stages)}: x{stage} super-resolution ---")
        results_folder = os.path.join(args.data_root, f"results_x{stage}_{args.method}")
        os.makedirs(results_folder, exist_ok=True)

        if args.skip_existing:
            final_model_path = os.path.join(results_folder, f"unet_superres_x{stage}_final.pth")
            if os.path.exists(final_model_path):
                print(f"existing x{stage} final model found, skipping: {final_model_path}")
                previous_model = final_model_path
                continue

        cmd = ["python", "main.py", "--stage", str(stage), "--method", args.method,
               "--epochs", str(args.epochs), "--batch_size", str(args.batch_size),
               "--lr", str(args.lr)]
        # warm-start from the previous stage's model (progressive training)
        if previous_model:
            cmd.extend(["--progressive", "--model_path", previous_model])

        print(f"running: {' '.join(cmd)}")
        try:
            subprocess.run(cmd, check=True)
            best_model_path = os.path.join(results_folder, f"unet_superres_x{stage}_best.pth")
            final_model_path = os.path.join(results_folder, f"unet_superres_x{stage}_final.pth")
            if os.path.exists(best_model_path):
                previous_model = best_model_path
            elif os.path.exists(final_model_path):
                previous_model = final_model_path
            else:
                print(f"warning: no model file found for stage x{stage}")
                default_best = os.path.join(results_folder, "unet_superres_best_model.pth")
                if os.path.exists(default_best):
                    previous_model = default_best
        except subprocess.CalledProcessError as e:
            print(f"stage x{stage} training failed: {e}")
            if i > 0:
                retry = input("continue with the next stage? [y/N]: ").strip().lower()
                if retry != 'y':
                    break
            else:
                break

    total_time = time.time() - start_time
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    print("\n=== progressive training finished ===")
    print(f"total time: {int(hours)}h {int(minutes)}m {seconds:.1f}s")
    print(f"completed stages: {valid_stages}")
    if previous_model:
        print(f"final model: {previous_model}")
    print("=" * 60)


if __name__ == "__main__":
    main()

import torch

model_path = "D:/metaspace data/test/扩散模型-2/筛选-mae+log_unified_diffusion_norm+注意力+BBDM/diffusion_superres_best_model.pth"

# 加载模型（保持兼容老版本）
checkpoint = torch.load(model_path, map_location='cpu')  # weights_only=True 在部分版本不可用

dirty = False

# 优先写入 config 子字典
if isinstance(checkpoint, dict) and isinstance(checkpoint.get('config', None), dict):
    cfg = checkpoint['config']
    if not cfg.get('use_bbdm', False):
        cfg['use_bbdm'] = True
        cfg['bbdm_model_mean_type'] = 'epsilon'
        cfg['bbdm_model_var_type'] = 'fixed_small'
        dirty = True
else:
    # 若没有 config，则写入顶层
    if checkpoint.get('use_bbdm', None) is not True:
        checkpoint['use_bbdm'] = True
        checkpoint['bbdm_model_mean_type'] = 'epsilon'
        checkpoint['bbdm_model_var_type'] = 'fixed_small'
        dirty = True

if dirty:
    torch.save(checkpoint, model_path)
    print("✓ 已写入BBDM标记（包含config路径兼容）")
else:
    print("模型文件已包含BBDM标记（无需修改）")

import pickle

pkl_path = r"D:\metaspace data\test\扩散模型-2\筛选-0.5mae0.5ssim+log_unified_diffusion_norm+修改归一化\preprocessed_data_df4 - 副本.pkl"

with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

# 检查常见的全局归一化参数
for key in ['global_max', 'global_min', 'global_max_log', 'global_min_log', 'global_log_params']:
    if hasattr(data, key):
        print(f"{key}: {getattr(data, key)}")
    elif isinstance(data, dict) and key in data:
        print(f"{key}: {data[key]}")
    else:
        print(f"{key}: 未找到")

# 如果是自定义类对象，也可以用 dir(data) 查看所有属性
print("\n所有属性/键：")
if isinstance(data, dict):
    print(list(data.keys()))
else:
    print(dir(data))
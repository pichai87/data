import pandas as pd
import numpy as np
import torch
import os
import argparse

def generate_pytorch_tensors(merged_csv_path, output_dir):
    print(f"🚀 开始将二维宽表转换为 PyTorch 三维张量...\n")

    # 1. 读取完美对齐的大宽表
    print("[1/4] 正在加载大宽表数据...")
    df = pd.read_csv(merged_csv_path)

    # 获取基本维度信息
    unique_patients = df['patientunitstayid'].unique()
    num_patients = len(unique_patients)
    time_steps = 48
    
    # 提取纯特征列（去掉前两列的 ID 和 hour）
    feature_cols = list(df.columns)[2:]
    num_features = len(feature_cols)

    print(f"检测到 {num_patients} 名患者，{time_steps} 个时间步，{num_features} 个特征。")

    # 2. 提取特征数据并塑形 (Reshape)
    print("[2/4] 正在重塑为 3D 张量 [B, T, D]...")
    # 提取纯数据 values，形状为 (1973*48, 18)
    raw_values = df[feature_cols].values
    
    # 强行折叠成三维魔方 (1973, 48, 18)
    # 注意：这要求你之前的数据必须是严格按照 ID 和 hour 排序好的（我们在上一个脚本已经做到了！）
    X_3d = raw_values.reshape(num_patients, time_steps, num_features)

    # 3. 核心计算：生成 Mask 掩码与特征归一化
    print("[3/4] 正在生成掩码矩阵并执行 Z-score 归一化...")
    
    # 【生成掩码 M】：如果原本是 NaN，掩码就是 0；有真实值就是 1
    M_3d = ~np.isnan(X_3d)
    M_3d = M_3d.astype(np.float32)

    # 【特征归一化】：计算每个特征的均值和标准差 (忽略 NaN)
    # 这对于扩散模型极其重要！
    X_normalized = np.copy(X_3d)
    
    for i in range(num_features):
        feature_slice = X_3d[:, :, i]
        # 只拿真实存在的数据来算均值和标准差
        mean_val = np.nanmean(feature_slice)
        std_val = np.nanstd(feature_slice)
        
        # 防止标准差为 0 导致除以零的错误
        if std_val == 0 or np.isnan(std_val):
            std_val = 1e-6
            
        # (X - Mean) / Std
        X_normalized[:, :, i] = (feature_slice - mean_val) / std_val

    # 【消灭 NaN】：PyTorch 是不能做反向传播算 NaN 的
    # 把归一化后依然是 NaN 的窟窿，强行填上 0.0（代表平均水平）
    X_normalized = np.nan_to_num(X_normalized, nan=0.0)

    # 4. 转换为 PyTorch Tensor 并保存盘
    print("[4/4] 正在导出 PyTorch .pt 文件...")
    os.makedirs(output_dir, exist_ok=True)

    tensor_X = torch.tensor(X_normalized, dtype=torch.float32)
    tensor_M = torch.tensor(M_3d, dtype=torch.float32)
    tensor_pids = torch.tensor(unique_patients, dtype=torch.long) # 保存患者 ID，留给下游预测死亡率用

    out_X_path = os.path.join(output_dir, "X.pt")
    out_M_path = os.path.join(output_dir, "M.pt")
    out_pids_path = os.path.join(output_dir, "pids.pt")

    torch.save(tensor_X, out_X_path)
    torch.save(tensor_M, out_M_path)
    torch.save(tensor_pids, out_pids_path)

    print("\n================ 炼丹材料准备完毕 ================")
    print(f"✅ 特征张量 X.pt 形状: {tensor_X.shape}")
    print(f"✅ 掩码张量 M.pt 形状: {tensor_M.shape}")
    print(f"✅ 患者 ID 列表 pids.pt 形状: {tensor_pids.shape}")
    print(f"文件已存放至: {output_dir}")
    print("==================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将 48 小时多模态宽表转换为 PyTorch 张量")
    
    parser.add_argument("--input_csv", type=str, default="./data/eicu_merged_48h.csv", help="上一步拼接好的宽表")
    parser.add_argument("--output_dir", type=str, default="./data/tensors", help="存放最终 .pt 文件的文件夹")
    
    args = parser.parse_args()

    if not os.path.exists(args.input_csv):
        raise FileNotFoundError(f"❌ 找不到输入文件: {args.input_csv}")

    generate_pytorch_tensors(args.input_csv, args.output_dir)
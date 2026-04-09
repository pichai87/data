import pandas as pd
import torch
import os
import argparse

def generate_death_labels(patient_csv_path, pids_pt_path, output_dir):
    print(f"🚀 开始提取死亡率标签 Y.pt ...\n")

    # 1. 加载白名单 ID
    print("[1/3] 加载目标患者 ID 列表...")
    target_pids = torch.load(pids_pt_path, weights_only=True).numpy()
    target_pids_set = set(target_pids)
    print(f"待匹配患者总数: {len(target_pids)}")

    # 2. 读取 patient.csv 并筛选
    print("[2/3] 正在从 patient.csv 中检索结局状态...")
    # 【修复点】：使用正确的 eICU 列名
    df_patient = pd.read_csv(
        patient_csv_path, 
        usecols=['patientunitstayid', 'hospitaldischargestatus', 'unitdischargestatus']
    )
    
    # 过滤出我们那 1973 个病人的记录
    df_filtered = df_patient[df_patient['patientunitstayid'].isin(target_pids_set)].copy()

    # 3. 标签映射 (Mapping)
    print("[3/3] 执行标签二值化双重校验映射...")
    
    def map_status(row):
        # 优先看最终出院结局，如果没有记录，再看离开 ICU 时的结局
        status = row['hospitaldischargestatus']
        if pd.isna(status):
            status = row['unitdischargestatus']
            
        # 如果依然为空，我们在医学统计上通常保守记为存活 (0)
        if pd.isna(status):
            return 0
            
        status = str(status).lower()
        if 'expired' in status:
            return 1  # 去世
        return 0      # 存活 ('alive' 等)

    # 对每一行应用映射函数
    df_filtered['label'] = df_filtered.apply(map_status, axis=1)

    # 4. 严格按照 pids.pt 的顺序进行排序对齐
    df_filtered.set_index('patientunitstayid', inplace=True)
    
    # 按照 pids.pt 的顺序把 label 抽出来，如果极少数患者在表里没找到，默认填 0
    y_list = [df_filtered.loc[pid, 'label'] if pid in df_filtered.index else 0 for pid in target_pids]
    
    # 5. 保存为 Tensor
    tensor_Y = torch.tensor(y_list, dtype=torch.long)
    
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "Y.pt")
    torch.save(tensor_Y, out_path)

    # 打印最终统计
    death_count = tensor_Y.sum().item()
    alive_count = len(tensor_Y) - death_count
    print("\n================ 标签生成完毕 ================")
    print(f"✅ 标签张量 Y.pt 形状: {tensor_Y.shape}")
    print(f"💀 死亡案例 (Label 1): {death_count}")
    print(f"🏠 存活案例 (Label 0): {alive_count}")
    print(f"📈 整体死亡率: {death_count/len(tensor_Y)*100:.2f}%")
    print(f"文件保存至: {out_path}")
    print("================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成 eICU 死亡率预测标签 Y.pt")
    
    parser.add_argument("--data_dir", type=str, required=True, help="eICU 原始 patient.csv 所在文件夹")
    parser.add_argument("--pids_path", type=str, default="./data/tensors/pids.pt", help="上一步生成的 pids.pt 路径")
    parser.add_argument("--output_dir", type=str, default="./data/tensors", help="标签存放目录")
    
    args = parser.parse_args()

    PATIENT_FILE = os.path.join(args.data_dir, "patient.csv")
    if not os.path.exists(PATIENT_FILE):
        raise FileNotFoundError(f"❌ 找不到文件: {PATIENT_FILE}")

    generate_death_labels(PATIENT_FILE, args.pids_path, args.output_dir)
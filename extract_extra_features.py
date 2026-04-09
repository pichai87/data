import pandas as pd
import os
import argparse
from tqdm import tqdm

def get_whitelist_ids(vitals_csv_path: str) -> set:
    """
    第 0 步：从上一步生成的高频体征表中，提取那 1973 个绝对白名单 ID
    """
    print(f"正在从 {vitals_csv_path} 中读取白名单 ID...")
    df_vitals = pd.read_csv(vitals_csv_path, usecols=['patientunitstayid'])
    whitelist_ids = set(df_vitals['patientunitstayid'].unique())
    print(f"成功锁定 {len(whitelist_ids)} 名目标患者的 ID。")
    return whitelist_ids

def stream_extract_labs(lab_csv_path: str, output_csv_path: str, target_ids: set, chunk_size: int = 1_000_000):
    """
    第 1 步：从 lab.csv 中提取 10 项核心血液化验指标
    """
    print(f"\n================ 开始挖掘化验室金矿: {lab_csv_path} ================")
    
    # eICU 中化验单的核心列
    needed_columns = ['patientunitstayid', 'labresultoffset', 'labname', 'labresult']
    
    # 我们需要的 10 个核心特征（全部转小写匹配，防止大小写坑人）
    target_labs = {
        'glucose', 'wbc x 1000', 'hgb', 'platelets x 1000', 
        'creatinine', 'bun', 'potassium', 'sodium', 'lactate', 'bicarbonate'
    }
    
    is_first_chunk = True
    chunk_iterator = pd.read_csv(lab_csv_path, chunksize=chunk_size, usecols=needed_columns)
    
    for chunk in tqdm(chunk_iterator, desc="扫描 lab.csv 进度"):
        # 1. 过滤白名单患者
        df_filtered = chunk[chunk['patientunitstayid'].isin(target_ids)]
        
        # 2. 过滤前 48 小时的数据 (2880分钟)
        df_filtered = df_filtered[
            (df_filtered['labresultoffset'] >= 0) & 
            (df_filtered['labresultoffset'] <= 2880)
        ]
        
        # 3. 过滤我们需要的 10 个核心化验项目 (忽略大小写)
        if not df_filtered.empty:
            # 将 labname 转小写后进行匹配
            mask = df_filtered['labname'].str.lower().isin(target_labs)
            df_final = df_filtered[mask]
            
            if not df_final.empty:
                df_final.to_csv(output_csv_path, mode='a', header=is_first_chunk, index=False)
                is_first_chunk = False
                
    print(f"[化验数据提取完成] 已保存至: {output_csv_path}")

def stream_extract_aperiodic_vitals(vital_ap_csv_path: str, output_csv_path: str, target_ids: set, chunk_size: int = 1_000_000):
    """
    第 2 步：从 vitalAperiodic.csv 提取低频无创血压 (袖带血压)
    """
    print(f"\n================ 开始挖掘低频体征金矿: {vital_ap_csv_path} ================")
    
    needed_columns = [
        'patientunitstayid', 'observationoffset', 
        'noninvasivesystolic', 'noninvasivediastolic', 'noninvasivemean'
    ]
    
    is_first_chunk = True
    chunk_iterator = pd.read_csv(vital_ap_csv_path, chunksize=chunk_size, usecols=needed_columns)
    
    for chunk in tqdm(chunk_iterator, desc="扫描 vitalAperiodic.csv 进度"):
        df_filtered = chunk[chunk['patientunitstayid'].isin(target_ids)]
        
        df_filtered = df_filtered[
            (df_filtered['observationoffset'] >= 0) & 
            (df_filtered['observationoffset'] <= 2880)
        ]
        
        # 去除全是 NaN 的废行（如果收缩压、舒张压、平均压都是空的，这行就没意义）
        df_filtered = df_filtered.dropna(subset=['noninvasivesystolic', 'noninvasivediastolic', 'noninvasivemean'], how='all')
        
        if not df_filtered.empty:
            df_filtered.to_csv(output_csv_path, mode='a', header=is_first_chunk, index=False)
            is_first_chunk = False
            
    print(f"[低频体征提取完成] 已保存至: {output_csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="eICU 核心特征扩充挖掘脚本")
    
    # 必须提供的参数
    parser.add_argument("--data_dir", type=str, required=True, help="eICU 原始 CSV 所在文件夹")
    parser.add_argument("--base_csv", type=str, required=True, help="上一步生成的 eicu_vitals_2000.csv 路径")
    
    # 输出文件夹（默认生成在 data 目录下）
    parser.add_argument("--out_dir", type=str, default="./data", help="生成的子数据集存放目录")
    
    args = parser.parse_args()

    # 校验基础文件
    if not os.path.exists(args.base_csv):
        raise FileNotFoundError(f"❌ 找不到白名单文件: {args.base_csv}，请检查路径！")
    
    # 定义输入路径
    LAB_FILE = os.path.join(args.data_dir, "lab.csv")
    VITAL_AP_FILE = os.path.join(args.data_dir, "vitalAperiodic.csv")
    
    # 定义输出路径
    os.makedirs(args.out_dir, exist_ok=True)
    OUT_LAB_FILE = os.path.join(args.out_dir, "eicu_labs_2000.csv")
    OUT_VITAL_AP_FILE = os.path.join(args.out_dir, "eicu_aperiodic_2000.csv")
    
    # 删掉旧文件，防止重复追加
    for f in [OUT_LAB_FILE, OUT_VITAL_AP_FILE]:
        if os.path.exists(f):
            os.remove(f)

    print("🚀 特征矿工已启动 🚀\n")
    
    # 1. 拿到绝对白名单
    target_patient_ids = get_whitelist_ids(args.base_csv)
    
    # 2. 挖掘化验单
    if os.path.exists(LAB_FILE):
        stream_extract_labs(LAB_FILE, OUT_LAB_FILE, target_patient_ids)
    else:
        print(f"⚠️ 警告: 找不到 {LAB_FILE}，跳过化验单提取。")
        
    # 3. 挖掘低频袖带血压
    if os.path.exists(VITAL_AP_FILE):
        stream_extract_aperiodic_vitals(VITAL_AP_FILE, OUT_VITAL_AP_FILE, target_patient_ids)
    else:
        print(f"⚠️ 警告: 找不到 {VITAL_AP_FILE}，跳过低频体征提取。")


# python extract_extra_features.py --data_dir "D:\Desktop\eicu" --base_csv "D:\Desktop\data\data\eicu_vitals_2000.csv" 
import pandas as pd
import os
import argparse
from tqdm import tqdm

def get_eicu_target_cohort(patient_csv_path: str, sample_size: int = 2000) -> set:
    """
    第一步：从 patient.csv 中筛选目标患者
    """
    print(f"正在从 {patient_csv_path} 中筛选目标患者...")
    df_patient = pd.read_csv(patient_csv_path)
    
    # 筛选在 ICU 活了/待了超过 48 小时的记录 (2880分钟)
    valid_patients = df_patient[df_patient['unitdischargeoffset'] >= 2880]
    
    target_ids_list = valid_patients['patientunitstayid'].drop_duplicates().sample(n=sample_size, random_state=42).tolist()
    target_ids_set = set(target_ids_list)
    
    print(f"成功锁定 {len(target_ids_set)} 名目标患者的 patientunitstayid。")
    return target_ids_set

def stream_filter_eicu_vitals(vital_csv_path: str, output_csv_path: str, target_ids: set, chunk_size: int = 1_000_000):
    """
    第二步：流式读取庞大的 vitalPeriodic.csv
    """
    print(f"开始流式处理超大文件: {vital_csv_path}")
    
    needed_columns = [
        'patientunitstayid', 'observationoffset', 
        'heartrate', 'sao2', 'systemicsystolic', 'systemicdiastolic', 'respiration'
    ]
    
    is_first_chunk = True
    chunk_iterator = pd.read_csv(vital_csv_path, chunksize=chunk_size, usecols=needed_columns)
    
    for chunk in tqdm(chunk_iterator, desc="扫描 vitalPeriodic 进度"):
        filtered_chunk = chunk[chunk['patientunitstayid'].isin(target_ids)]
        
        # 只保留前 48 小时的数据
        filtered_chunk = filtered_chunk[
            (filtered_chunk['observationoffset'] >= 0) & 
            (filtered_chunk['observationoffset'] <= 2880)
        ]
        
        if not filtered_chunk.empty:
            filtered_chunk.to_csv(
                output_csv_path, 
                mode='a', 
                header=is_first_chunk, 
                index=False
            )
            is_first_chunk = False 

    print(f"\n[大功告成] eICU 高频体征提取完毕！已保存至: {output_csv_path}")

if __name__ == "__main__":
    # ================= 1. 定义命令行接口 =================
    parser = argparse.ArgumentParser(description="eICU 数据集轻量级流式清洗脚本")
    
    parser.add_argument(
        "--data_dir", 
        type=str, 
        required=True, 
        help="eICU 原始 CSV 文件所在的文件夹路径"
    )
    parser.add_argument(
        "--output_file", 
        type=str, 
        default="./data/eicu_vitals_2000.csv", 
        help="清洗后生成的小 CSV 文件保存路径"
    )
    parser.add_argument(
        "--sample_size", 
        type=int, 
        default=2000, 
        help="需要提取的目标重症患者数量"
    )
    
    args = parser.parse_args()

    # ================= 2. 动态拼接路径 (绝对不再写死!) =================
    EICU_PATIENT_FILE = os.path.join(args.data_dir, "patient.csv")
    EICU_VITAL_PERIODIC_FILE = os.path.join(args.data_dir, "vitalPeriodic.csv")
    
    # 提前做文件存在性校验，防止跑一半崩溃
    if not os.path.exists(EICU_PATIENT_FILE):
        raise FileNotFoundError(f"❌ 找不到文件: {EICU_PATIENT_FILE}，请检查 data_dir 路径是否正确！")
    if not os.path.exists(EICU_VITAL_PERIODIC_FILE):
        raise FileNotFoundError(f"❌ 找不到文件: {EICU_VITAL_PERIODIC_FILE}，请检查 data_dir 路径是否正确！")

    # 创建输出文件夹
    output_dir = os.path.dirname(os.path.abspath(args.output_file))
    os.makedirs(output_dir, exist_ok=True)
    if os.path.exists(args.output_file):
        os.remove(args.output_file)

    # ================= 3. 执行流水线 =================
    print(f"============== eICU 流式清洗启动 ==============")
    print(f"数据源目录: {args.data_dir}")
    print(f"目标提取人数: {args.sample_size}")
    print(f"输出结果至: {args.output_file}")
    print("===============================================\n")

    target_ids = get_eicu_target_cohort(EICU_PATIENT_FILE, sample_size=args.sample_size)
    
    stream_filter_eicu_vitals(
        vital_csv_path=EICU_VITAL_PERIODIC_FILE,
        output_csv_path=args.output_file,
        target_ids=target_ids,
        chunk_size=1_000_000 
    )


# python prepare_eicu.py --data_dir "D:\Desktop\eicu"
import pandas as pd
import os
import argparse

def build_48h_tensor_matrix(vitals_csv, labs_csv, aperiodic_csv, output_csv):
    print("🚀 开始构建 48 小时多模态时序矩阵...\n")

    # ==========================================
    # 1. 处理高频体征表 (Vitals)
    # ==========================================
    print("[1/4] 正在按小时重采样: 高频体征...")
    df_vitals = pd.read_csv(vitals_csv)
    # 将分钟转换为小时 (0, 1, 2... 47)
    df_vitals['hour'] = df_vitals['observationoffset'] // 60
    # 过滤掉超出 47 小时的数据 (0-47 共 48 小时)
    df_vitals = df_vitals[(df_vitals['hour'] >= 0) & (df_vitals['hour'] < 48)]
    # 同一小时内的数据求平均值
    # 丢掉原始的分钟列
    df_vitals = df_vitals.drop(columns=['observationoffset'])
    vitals_hourly = df_vitals.groupby(['patientunitstayid', 'hour']).mean().reset_index()

    # ==========================================
    # 2. 处理低频袖带血压 (Aperiodic Vitals)
    # ==========================================
    print("[2/4] 正在按小时重采样: 低频体征...")
    df_ap = pd.read_csv(aperiodic_csv)
    df_ap['hour'] = df_ap['observationoffset'] // 60
    df_ap = df_ap[(df_ap['hour'] >= 0) & (df_ap['hour'] < 48)]
    df_ap = df_ap.drop(columns=['observationoffset'])
    ap_hourly = df_ap.groupby(['patientunitstayid', 'hour']).mean().reset_index()

    # ==========================================
    # 3. 处理化验单 (Labs) - 需要进行长宽表透视
    # ==========================================
    print("[3/4] 正在按小时重采样与透视: 化验单...")
    df_labs = pd.read_csv(labs_csv)
    df_labs['hour'] = df_labs['labresultoffset'] // 60
    df_labs = df_labs[(df_labs['hour'] >= 0) & (df_labs['hour'] < 48)]
    # 把不同化验项目(行) 变成 特征列(列)
    labs_hourly = df_labs.pivot_table(
        index=['patientunitstayid', 'hour'], 
        columns='labname', 
        values='labresult', 
        aggfunc='mean'
    ).reset_index()
    labs_hourly.columns.name = None # 清理索引名称

    # ==========================================
    # 4. 终极大一统与强行对齐 (The Magic Step)
    # ==========================================
    print("[4/4] 正在进行全特征拼接与强制 48 小时网格对齐...")
    
    # 获取所有独特的患者 ID
    unique_patients = vitals_hourly['patientunitstayid'].unique()
    
    # 强行生成 (1938名患者 × 48小时) 的完美坐标网格
    multi_index = pd.MultiIndex.from_product(
        [unique_patients, range(48)], 
        names=['patientunitstayid', 'hour']
    )
    df_grid = pd.DataFrame(index=multi_index).reset_index()

    # 依次把三张表的数据“贴”到这个完美网格上
    df_merged = pd.merge(df_grid, vitals_hourly, on=['patientunitstayid', 'hour'], how='left')
    df_merged = pd.merge(df_merged, ap_hourly, on=['patientunitstayid', 'hour'], how='left')
    df_merged = pd.merge(df_merged, labs_hourly, on=['patientunitstayid', 'hour'], how='left')

    # 按病人和时间排序，确保深度学习读取时的顺序正确
    df_merged = df_merged.sort_values(by=['patientunitstayid', 'hour']).reset_index(drop=True)

    # 保存最终大宽表
    df_merged.to_csv(output_csv, index=False)
    
    # 打印最终战报
    features_count = len(df_merged.columns) - 2 # 减去 ID 和 hour
    print("\n================ 拼接完成 ================")
    print(f"最终矩阵行数: {len(df_merged)} (应等于 患者数 × 48)")
    print(f"有效患者数量: {len(unique_patients)}")
    print(f"提取特征总数: {features_count} 个")
    print(f"包含的特征列: {list(df_merged.columns)[2:]}")
    print(f"最终大宽表已保存至: {output_csv}")
    print("==========================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="多模态时序特征按小时对齐与拼接脚本")
    
    parser.add_argument("--data_dir", type=str, default="./data", help="之前生成的三张小CSV所在的文件夹")
    parser.add_argument("--output_file", type=str, default="./data/eicu_merged_48h.csv", help="最终生成的矩阵宽表路径")
    
    args = parser.parse_args()

    # 自动拼接输入文件路径
    VITALS_FILE = os.path.join(args.data_dir, "eicu_vitals_2000.csv")
    LABS_FILE = os.path.join(args.data_dir, "eicu_labs_2000.csv")
    AP_FILE = os.path.join(args.data_dir, "eicu_aperiodic_2000.csv")

    # 检查文件是否都存在
    for f in [VITALS_FILE, LABS_FILE, AP_FILE]:
        if not os.path.exists(f):
            raise FileNotFoundError(f"❌ 找不到关键文件: {f}，请确保上一步已成功运行！")

    # 执行大一统拼接
    build_48h_tensor_matrix(VITALS_FILE, LABS_FILE, AP_FILE, args.output_file)

# python build_tensor_matrix.py
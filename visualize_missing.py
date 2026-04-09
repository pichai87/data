import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import argparse

def plot_missing_dashboard(csv_path, output_image):
    print("🚀 开始生成多模态特征缺失率可视化看板...")
    
    # 强制设置绘图风格和字体大小
    sns.set_theme(style="whitegrid")
    
    # 读取数据
    df = pd.read_csv(csv_path)
    features = [c for c in df.columns if c not in ['patientunitstayid', 'hour']]

    # === 数据处理 ===
    # 1. 计算每个小时每个特征的缺失率
    missing_df = df[features].isnull()
    missing_df['hour'] = df['hour']
    hourly_missing = missing_df.groupby('hour').mean() * 100
    
    # 2. 计算整体特征缺失率并用于排序
    overall_missing = df[features].isnull().mean() * 100
    sorted_features = overall_missing.sort_values(ascending=False).index
    
    # 3. 热力图矩阵转置 (特征在 Y，时间在 X)
    hourly_missing_t = hourly_missing.T.loc[sorted_features]

    # === 构建画布 (三联纵向排版) ===
    fig = plt.figure(figsize=(16, 22))

    # ---------------------------------------------------------
    # 图 1：时空缺失热力图 (Heatmap)
    # ---------------------------------------------------------
    ax1 = plt.subplot(3, 1, 1)
    # YlOrRd：深红色代表 100% 缺失，浅黄色代表数据完整
    sns.heatmap(hourly_missing_t, cmap="YlOrRd", cbar_kws={'label': 'Missing Rate (%)'}, ax=ax1)
    ax1.set_title("1. Missing Rate Heatmap: Clinical Features vs. Time (0-47 Hours)", fontsize=18, fontweight='bold', pad=15)
    ax1.set_xlabel("Hour of ICU Stay", fontsize=14)
    ax1.set_ylabel("Clinical Features", fontsize=14)

    # ---------------------------------------------------------
    # 图 2：特征整体缺失率条形图 (Bar Chart)
    # ---------------------------------------------------------
    ax2 = plt.subplot(3, 1, 2)
    sns.barplot(x=overall_missing[sorted_features].values, y=sorted_features, palette="rocket", ax=ax2)
    ax2.set_title("2. Overall Missing Rate by Feature", fontsize=18, fontweight='bold', pad=15)
    ax2.set_xlabel("Missing Rate (%)", fontsize=14)
    ax2.set_ylabel("Clinical Features", fontsize=14)
    ax2.set_xlim(0, 105)
    # 标注具体数值
    for i, v in enumerate(overall_missing[sorted_features].values):
        ax2.text(v + 1, i, f"{v:.1f}%", color='black', va='center', fontsize=12)

    # ---------------------------------------------------------
    # 图 3：缺失率时间趋势曲线 (Time Trend)
    # ---------------------------------------------------------
    ax3 = plt.subplot(3, 1, 3)
    
    # 全局平均线
    overall_trend = hourly_missing.mean(axis=1)
    ax3.plot(overall_trend.index, overall_trend.values, label='Overall Average', color='black', linewidth=4, marker='o')

    # 第一梯队：高频体征
    vitals = ['heartrate', 'sao2', 'respiration']
    vitals_trend = hourly_missing[vitals].mean(axis=1)
    ax3.plot(vitals_trend.index, vitals_trend.values, label='High-Frequency Vitals (HR, SpO2, Resp)', color='green', linewidth=2.5, linestyle='--')

    # 第二梯队：中频无创血压
    bp = ['noninvasivesystolic', 'noninvasivediastolic', 'noninvasivemean']
    bp_trend = hourly_missing[bp].mean(axis=1)
    ax3.plot(bp_trend.index, bp_trend.values, label='Medium-Frequency (Cuff BP)', color='blue', linewidth=2.5, linestyle='-.')

    # 第三梯队：极低频化验单
    labs = ['lactate', 'glucose', 'potassium', 'creatinine', 'BUN', 'WBC x 1000', 'Hgb', 'platelets x 1000', 'bicarbonate', 'sodium']
    labs_trend = hourly_missing[labs].mean(axis=1)
    ax3.plot(labs_trend.index, labs_trend.values, label='Low-Frequency Labs (Lactate, Glucose, etc.)', color='red', linewidth=2.5, linestyle=':')

    ax3.set_title("3. Time Trend: Evolution of Missing Rates over 48 Hours", fontsize=18, fontweight='bold', pad=15)
    ax3.set_xlabel("Hour of ICU Stay", fontsize=14)
    ax3.set_ylabel("Average Missing Rate (%)", fontsize=14)
    ax3.set_ylim(0, 105)
    ax3.legend(loc='center right', fontsize=12)

    # ---------------------------------------------------------
    # 保存大图
    # ---------------------------------------------------------
    plt.tight_layout(pad=4.0)
    plt.savefig(output_image, dpi=300)
    print(f"✅ 看板已成功保存至: {output_image}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", type=str, default="./data/eicu_merged_48h.csv")
    parser.add_argument("--output_img", type=str, default="./missing_dashboard.png")
    args = parser.parse_args()
    
    plot_missing_dashboard(args.input_csv, args.output_img)
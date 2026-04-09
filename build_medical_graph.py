import torch
import pandas as pd

def build_medical_adjacency_matrix(csv_path, output_pt_path):
    print("🚀 开始构建基于重症医学先验的 GNN 邻接矩阵...")
    
    # 1. 获取你的 18 个特征的精确顺序 (必须和 X.pt 里的特征顺序严格一致)
    df = pd.read_csv(csv_path, nrows=1)
    # 排除非特征列
    features = [c for c in df.columns if c not in ['patientunitstayid', 'hour']]
    num_features = len(features)
    print(f"✅ 检测到 {num_features} 个特征。")

    # 2. 定义生理子图映射 (基于 SOFA / 败血症动力学)
    # 给你的特征打上"系统标签"
    medical_groups = {
        # 心血管与血液动力学
        'cardio': ['heartrate', 'noninvasivesystolic', 'noninvasivediastolic', 'noninvasivemean', 'lactate'],
        # 呼吸与氧合
        'resp': ['respiration', 'sao2'],
        # 肾脏与代谢
        'renal': ['creatinine', 'BUN'],
        # 血液与免疫
        'blood': ['WBC x 1000', 'platelets x 1000', 'Hgb'],
        # 内分泌与电解质
        'endo': ['glucose', 'potassium', 'sodium', 'bicarbonate']
    }
    
    # 补充未显式列出的可能存在的特征 (如 temperature 属于通用体征)
    # 如果你的 18 个特征中有上面没列出的，默认放入 'general'
    
    # 3. 初始化全 0 的邻接矩阵
    G = torch.zeros((num_features, num_features), dtype=torch.float32)

    # 4. 根据医学先验填入边权重 (Edge Weights)
    for i, feat_a in enumerate(features):
        for j, feat_b in enumerate(features):
            if i == j:
                # 自身到自身的权重，GNN内部有 eye，这里给 1.0 强化自连接
                G[i, j] = 1.0 
                continue
                
            # 找到特征所属的系统组别
            group_a = next((g for g, lst in medical_groups.items() if feat_a in lst), 'general')
            group_b = next((g for g, lst in medical_groups.items() if feat_b in lst), 'general')
            
            # 【规则 1】: 同一生理系统内的特征，强连接 (权重 1.0)
            if group_a == group_b and group_a != 'general':
                G[i, j] = 1.0
                
            # 【规则 2】: 跨系统的关键医学因果关联 (权重 0.5)
            # 例如: 心血管(休克/乳酸) <-> 肾脏(少尿/肌酐升高)
            elif set([group_a, group_b]) == set(['cardio', 'renal']):
                G[i, j] = 0.5
            # 例如: 心血管(心率) <-> 呼吸(血氧/呼吸频率)的代偿机制
            elif set([group_a, group_b]) == set(['cardio', 'resp']):
                G[i, j] = 0.5
            # 例如: 肾脏(排泄功能) <-> 电解质(钾钠失衡)
            elif set([group_a, group_b]) == set(['renal', 'endo']):
                G[i, j] = 0.5
            
            # 【规则 3】: 其他无明显直接关联的跨系统特征，弱连接 (权重 0.1) 
            # 留一点微小的权重给模型自己去探索隐式关联，而不是彻底写死为 0
            else:
                G[i, j] = 0.1

    # 5. 保存生成的 G.pt 矩阵
    torch.save(G, output_pt_path)
    print(f"🎉 医学图谱构建完成！已保存至 {output_pt_path}")
    
    # 打印一小块矩阵供检查
    print("矩阵示例 (前5x5):")
    print(G[:5, :5])

if __name__ == "__main__":
    # 请确保这是你生成 tensors 所用的同一个 CSV
    CSV_PATH = "D:\\Desktop\\data\\data\\eicu_merged_48h.csv" 
    # 保存到你的张量文件夹里，dataset.py 就会自动读取！
    OUTPUT_G_PT = "D:\\Desktop\\data\\data\\tensors\\G.pt"
    
    build_medical_adjacency_matrix(CSV_PATH, OUTPUT_G_PT)
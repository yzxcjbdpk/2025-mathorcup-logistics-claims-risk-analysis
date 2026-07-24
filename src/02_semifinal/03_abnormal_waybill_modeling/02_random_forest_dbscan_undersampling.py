# Project script: Random Forest with DBSCAN-based undersampling
# Input: processed semifinal data with coordinate features
# Output: abnormal waybill recommendation result table
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.ensemble import RandomForestClassifier
from scipy.spatial import distance
import warnings

warnings.filterwarnings('ignore')
np.random.seed(42)  # 固定随机种子


# -------------------------- 1. 数据加载与预处理 --------------------------
def load_and_preprocess_data(train_path, test_path):
    """加载并预处理训练集和测试集"""
    # 加载数据
    train_df = pd.read_excel(train_path)
    test_df = pd.read_excel(test_path)

    # 保存测试集的poi_id（用于结果输出）
    test_poi_ids = test_df['poi_id'].values

    # 定义特征列
    feature_cols = [
        'insured_value', 'product_type', 'transport_type', 'resend_flag',
        'private_waybill_flag', 'protect_flag', 'insurance_flag', 'damage_flag',
        'photo_flag', 'latitude', 'longitude', 'town_id', 'goods_type',
        'delivery_waybill_count', 'pickup_waybill_count'
    ]

    # 分离特征和标签
    X_train = train_df[feature_cols].copy()
    y_train = train_df['claim_flag'].copy()  # 1=异常，0=正常
    X_test = test_df[feature_cols].copy()

    # 处理缺失值
    for col in X_train.columns:
        if X_train[col].dtype == 'object':
            mode_val = X_train[col].mode()[0]
            X_train[col].fillna(mode_val, inplace=True)
            X_test[col].fillna(mode_val, inplace=True)
        else:
            X_train[col].fillna(0, inplace=True)
            X_test[col].fillna(0, inplace=True)

    # 分类特征编码
    cat_cols = ['product_type', 'transport_type', 'resend_flag', 'private_waybill_flag',
                'protect_flag', 'insurance_flag', 'damage_flag', 'photo_flag',
                'town_id', 'goods_type']
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        combined = pd.concat([X_train[col], X_test[col]], axis=0)
        le.fit(combined)
        X_train[col] = le.transform(X_train[col])
        X_test[col] = le.transform(X_test[col])
        le_dict[col] = le

    # 数值特征标准化（排除经纬度，聚类用原始空间坐标）
    num_cols = ['insured_value', 'delivery_waybill_count', 'pickup_waybill_count']
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    # 打印类别分布
    print("=" * 50)
    print("原始训练集类别分布")
    print("=" * 50)
    print(f"正常运单（0）数量：{len(y_train[y_train == 0])}，占比：{len(y_train[y_train == 0]) / len(y_train):.4f}")
    print(f"异常运单（1）数量：{len(y_train[y_train == 1])}，占比：{len(y_train[y_train == 1]) / len(y_train):.4f}")

    return X_train, y_train, X_test, test_poi_ids


# -------------------------- 2. 基于经纬度DBSCAN密度聚类的欠采样 --------------------------
def dbscan_geo_undersample(X_train, y_train, eps=0.1, min_samples=5, minority_multiple=2):
    """
    基于经纬度DBSCAN密度聚类的欠采样方法
    核心逻辑：
    1. 分离多数类（正常运单）和少数类（异常运单）
    2. 对多数类经纬度做DBSCAN密度聚类（识别空间聚集区）
    3. 从每个有效密度聚类中按比例采样，保留空间分布特征
    4. 合并采样后的多数类+少数类，返回平衡数据集

    参数：
    X_train: 训练特征（包含经纬度）
    y_train: 训练标签
    eps: DBSCAN邻域半径（经纬度距离，需根据数据调整）
    min_samples: DBSCAN聚类最小样本数（密度阈值）
    minority_multiple: 欠采样后多数类数量是少数类的倍数（默认2倍）
    """
    # 1. 分离多数类（正常运单0）和少数类（异常运单1）
    majority_mask = (y_train == 0)
    minority_mask = (y_train == 1)

    X_majority = X_train[majority_mask].copy().reset_index(drop=True)
    X_minority = X_train[minority_mask].copy().reset_index(drop=True)
    y_majority = y_train[majority_mask].copy().reset_index(drop=True)
    y_minority = y_train[minority_mask].copy().reset_index(drop=True)

    # 少数类样本数量（欠采样后多数类数量 = 少数类数量 * minority_multiple）
    n_minority = len(X_minority)
    n_majority_target = n_minority * minority_multiple  # 目标采样数量
    n_majority_origin = len(X_majority)

    print(f"\n" + "=" * 50)
    print("DBSCAN密度聚类欠采样配置")
    print("=" * 50)
    print(f"少数类（异常运单）数量：{n_minority}")
    print(f"多数类（正常运单）原始数量：{n_majority_origin}")
    print(f"欠采样后多数类目标数量：{n_majority_target}（少数类的{minority_multiple}倍）")
    print(f"DBSCAN参数：eps={eps}, min_samples={min_samples}")

    # 2. 对多数类经纬度做DBSCAN密度聚类
    geo_coords = X_majority[['latitude', 'longitude']].values  # 仅用经纬度聚类
    dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='haversine')  # 球面距离（适配经纬度）
    X_majority['cluster_label'] = dbscan.fit_predict(np.radians(geo_coords))  # 弧度转换适配haversine

    # 3. 处理聚类结果（-1为噪声点，单独处理）
    cluster_labels = X_majority['cluster_label'].unique()
    valid_clusters = [label for label in cluster_labels if label != -1]  # 有效密度聚类
    noise_mask = (X_majority['cluster_label'] == -1)
    n_noise = sum(noise_mask)

    print(f"\nDBSCAN聚类结果：")
    print(f"有效密度聚类数量：{len(valid_clusters)}")
    print(f"噪声点数量（孤立运单）：{n_noise}")

    # 4. 计算每个聚类的采样数量（按聚类大小比例分配）
    cluster_sizes = X_majority[X_majority['cluster_label'] != -1]['cluster_label'].value_counts()
    total_valid_majority = sum(cluster_sizes)
    sampled_majority = []

    # 4.1 对有效密度聚类采样
    if len(valid_clusters) > 0 and total_valid_majority > 0:
        # 分配采样配额（优先满足聚类采样，剩余配额分配给噪声点）
        cluster_sample_quota = int(n_majority_target * 0.9)  # 90%配额给有效聚类
        noise_sample_quota = n_majority_target - cluster_sample_quota

        # 按聚类大小比例分配采样数
        for cluster in valid_clusters:
            cluster_data = X_majority[X_majority['cluster_label'] == cluster]
            cluster_size = len(cluster_data)
            # 该聚类应采样数量（按比例）
            sample_num = int(cluster_sample_quota * (cluster_size / total_valid_majority))
            sample_num = max(1, sample_num)  # 至少采样1个
            # 采样（优先选聚类中心附近样本）
            cluster_center = np.mean(cluster_data[['latitude', 'longitude']].values, axis=0)
            # 计算样本到聚类中心的距离
            cluster_data['distance_to_center'] = cluster_data.apply(
                lambda row: distance.euclidean(
                    [row['latitude'], row['longitude']], cluster_center
                ), axis=1
            )
            # 优先采样中心附近样本（保留空间核心特征）
            sampled_cluster = cluster_data.sort_values('distance_to_center').head(sample_num)
            sampled_majority.append(sampled_cluster)

    # 4.2 对噪声点采样（补充剩余配额）
    if n_noise > 0 and noise_sample_quota > 0:
        noise_data = X_majority[noise_mask]
        noise_sample_num = min(noise_sample_quota, len(noise_data))
        sampled_noise = noise_data.sample(n=noise_sample_num, random_state=42)
        sampled_majority.append(sampled_noise)

    # 5. 合并采样结果并调整到目标数量
    if len(sampled_majority) > 0:
        X_majority_sampled = pd.concat(sampled_majority, ignore_index=True)
        # 若采样数不足，补充随机采样
        if len(X_majority_sampled) < n_majority_target:
            remaining = n_majority_target - len(X_majority_sampled)
            # 从未被采样的多数类样本中补充
            sampled_indices = X_majority_sampled.index.tolist()
            remaining_data = X_majority[~X_majority.index.isin(sampled_indices)]
            if len(remaining_data) < remaining:
                # 若剩余样本不足，从全部多数类中补充
                supplement = X_majority.sample(n=remaining, random_state=42)
            else:
                supplement = remaining_data.sample(n=remaining, random_state=42)
            X_majority_sampled = pd.concat([X_majority_sampled, supplement], ignore_index=True)
        # 截断到目标数量
        X_majority_sampled = X_majority_sampled.head(n_majority_target)
    else:
        # 无有效聚类时直接随机采样
        X_majority_sampled = X_majority.sample(n=n_majority_target, random_state=42)

    # 6. 整理采样后的数据集
    X_majority_sampled = X_majority_sampled.drop(['cluster_label', 'distance_to_center'], axis=1, errors='ignore')
    y_majority_sampled = pd.Series([0] * len(X_majority_sampled), index=X_majority_sampled.index)

    # 7. 合并多数类（采样后）+ 少数类
    X_resampled = pd.concat([X_majority_sampled, X_minority], ignore_index=True)
    y_resampled = pd.concat([y_majority_sampled, y_minority], ignore_index=True)

    # 打印采样结果
    print(f"\n" + "=" * 50)
    print("DBSCAN密度聚类欠采样后分布")
    print("=" * 50)
    print(f"采样后多数类（0）数量：{len(X_majority_sampled)}（目标：{n_majority_target}）")
    print(f"少数类（1）数量：{len(X_minority)}")
    print(f"总采样后样本数：{len(X_resampled)}")
    print(f"采样后正负样本比例：1 : {len(X_majority_sampled)/len(X_minority):.2f}")

    return X_resampled, y_resampled


# -------------------------- 3. 模型训练 --------------------------
def train_model(X_resampled, y_resampled):
    """训练随机森林模型"""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=3,
        random_state=42,
        class_weight='balanced'
    )
    model.fit(X_resampled, y_resampled)
    return model


# -------------------------- 4. 模型评价 --------------------------
def evaluate_model(model, X_train, y_train):
    """评估模型性能"""
    # 拆分验证集
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    # 训练模型
    model.fit(X_tr, y_tr)

    # 验证集预测
    y_val_pred = model.predict(X_val)
    y_val_prob = model.predict_proba(X_val)[:, 1]

    # 计算指标
    metrics = {
        'accuracy': accuracy_score(y_val, y_val_pred),
        'precision': precision_score(y_val, y_val_pred, zero_division=0),
        'recall': recall_score(y_val, y_val_pred, zero_division=0),
        'f1_score': f1_score(y_val, y_val_pred, zero_division=0),
        'auc': roc_auc_score(y_val, y_val_prob),
        'confusion_matrix': confusion_matrix(y_val, y_val_pred)
    }

    # 打印结果
    print("\n" + "=" * 50)
    print("模型评价指标（验证集）")
    print("=" * 50)
    for key, value in metrics.items():
        if key != 'confusion_matrix':
            print(f"{key}: {value:.4f}")
    print("\n混淆矩阵:")
    print(metrics['confusion_matrix'])
    print("\n分类报告:")
    print(classification_report(y_val, y_val_pred, zero_division=0))

    return metrics


# -------------------------- 5. 测试集预测 --------------------------
def predict_test_set(model, X_test, test_poi_ids, top_k=300):
    """预测测试集并输出高风险运单"""
    # 预测异常概率
    test_prob = model.predict_proba(X_test)[:, 1]

    # 构建结果
    result_df = pd.DataFrame({
        'poi_id': test_poi_ids,
        'abnormal_probability': test_prob
    })

    # 筛选前300个高风险运单
    result_df_sorted = result_df.sort_values('abnormal_probability', ascending=False).head(top_k)
    result_df_sorted['recommend_service'] = 1

    # 输出结果
    print(f"\n" + "=" * 50)
    print("高风险运单推荐结果")
    print("=" * 50)
    print(f"推荐保障服务的运单数量：{len(result_df_sorted)}")
    print("\n前10个高风险运单：")
    print(result_df_sorted.head(10))

    # 保存结果
    result_df_sorted.to_excel('结果表2_密度聚类欠采样_异常运单推荐.xlsx', index=False)
    print("\n结果已保存到：结果表2_密度聚类欠采样_异常运单推荐.xlsx")

    return result_df_sorted


# -------------------------- 主函数执行 --------------------------
if __name__ == "__main__":
    # 数据路径（替换为实际路径）
    TRAIN_PATH = "附件1_含region_id_数据填充后.xlsx"
    TEST_PATH = "附件2_数据填充后.xlsx"

    # 1. 数据预处理
    X_train, y_train, X_test, test_poi_ids = load_and_preprocess_data(TRAIN_PATH, TEST_PATH)

    # 2. DBSCAN密度聚类欠采样（设置多数类为少数类的2倍）
    X_resampled, y_resampled = dbscan_geo_undersample(
        X_train, y_train,
        eps=0.01,  # 经纬度邻域半径（可根据数据调整，比如0.05/0.2）
        min_samples=4,  # 最小密度样本数
        minority_multiple=2  # 多数类采样数量为少数类的2倍
    )

    # 3. 模型训练
    model = train_model(X_resampled, y_resampled)

    # 4. 模型评价
    model_metrics = evaluate_model(model, X_train, y_train)

    # 5. 测试集预测
    recommend_result = predict_test_set(model, X_test, test_poi_ids, top_k=300)
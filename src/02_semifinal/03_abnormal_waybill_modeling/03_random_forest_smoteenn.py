# Project script: Random Forest with SMOTEENN resampling
# Input: processed semifinal training and prediction datasets
# Output: abnormal waybill recommendation result table
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
# 强化SMOTEENN相关导入，补充SMOTE和ENN单独的说明
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import EditedNearestNeighbours
from imblearn.pipeline import Pipeline
import warnings

warnings.filterwarnings('ignore')


# -------------------------- 1. 数据加载与预处理 --------------------------
def load_and_preprocess_data(train_path, test_path):
    """加载并预处理训练集和测试集"""
    # 加载数据
    train_df = pd.read_excel(train_path)
    test_df = pd.read_excel(test_path)

    # 保存测试集的poi_id（用于结果输出）
    test_poi_ids = test_df['poi_id'].values

    # 定义特征列（排除标签列和无关列）
    feature_cols = [
        'insured_value', 'product_type', 'transport_type', 'resend_flag',
        'private_waybill_flag', 'protect_flag', 'insurance_flag', 'damage_flag',
        'photo_flag', 'latitude', 'longitude', 'town_id', 'goods_type',
        'delivery_waybill_count', 'pickup_waybill_count'
    ]

    # 训练集：分离特征和标签
    X_train = train_df[feature_cols].copy()
    y_train = train_df['claim_flag'].copy()  # 1=理赔（异常），0=未理赔（正常）

    # 测试集：仅特征（无标签）
    X_test = test_df[feature_cols].copy()

    # 处理缺失值（填充0或众数）
    for col in X_train.columns:
        if X_train[col].dtype == 'object':
            mode_val = X_train[col].mode()[0]
            X_train[col].fillna(mode_val, inplace=True)
            X_test[col].fillna(mode_val, inplace=True)
        else:
            X_train[col].fillna(0, inplace=True)
            X_test[col].fillna(0, inplace=True)

    # 分类特征编码（LabelEncoder）
    cat_cols = ['product_type', 'transport_type', 'resend_flag', 'private_waybill_flag',
                'protect_flag', 'insurance_flag', 'damage_flag', 'photo_flag',
                'town_id', 'goods_type']
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        # 合并训练集和测试集编码（避免数据泄露）
        combined = pd.concat([X_train[col], X_test[col]], axis=0)
        le.fit(combined)
        X_train[col] = le.transform(X_train[col])
        X_test[col] = le.transform(X_test[col])
        le_dict[col] = le

    # 数值特征标准化（StandardScaler）
    num_cols = ['insured_value', 'latitude', 'longitude', 'delivery_waybill_count', 'pickup_waybill_count']
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    # 打印类别分布（展示SMOTEENN的必要性）
    print("=" * 50)
    print("原始训练集类别分布")
    print("=" * 50)
    print(f"正常运单（0）数量：{len(y_train[y_train==0])}，占比：{len(y_train[y_train==0])/len(y_train):.4f}")
    print(f"异常运单（1）数量：{len(y_train[y_train==1])}，占比：{len(y_train[y_train==1])/len(y_train):.4f}")

    return X_train, y_train, X_test, test_poi_ids


# -------------------------- 2. 模型构建与训练（强化SMOTEENN配置） --------------------------
def train_smoteenn_model(X_train, y_train):
    """
    构建SMOTEENN过采样+随机森林模型
    SMOTEENN = SMOTE（过采样少数类） + ENN（欠采样多数类）
    解决类别不平衡问题，同时清理噪声样本
    """
    # 自定义SMOTE和ENN参数，构建SMOTEENN
    smote = SMOTE(
        sampling_strategy='auto',  # 自动调整采样比例，使少数类数量=多数类数量
        k_neighbors=3,             # SMOTE近邻数
        random_state=42
    )
    enn = EditedNearestNeighbours(
        sampling_strategy='auto',  # 自动欠采样
        n_neighbors=50,             # ENN近邻数
        kind_sel='mode'
    )
    smoteenn = SMOTEENN(
        smote=smote,
        enn=enn,
        random_state=42
    )

    # 构建管道：过采样+欠采样 -> 模型训练
    pipeline = Pipeline([
        ('smoteenn', smoteenn),  # 先做SMOTEENN平衡数据
        ('classifier', RandomForestClassifier(
            n_estimators=500,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            class_weight='balanced'  # 进一步平衡类别权重
        ))
    ])

    # 训练模型
    pipeline.fit(X_train, y_train)

    # 打印SMOTEENN处理后的样本分布（需先fit再查看）
    X_resampled, y_resampled = smoteenn.fit_resample(X_train, y_train)
    print("\n" + "=" * 50)
    print("SMOTEENN处理后训练集类别分布")
    print("=" * 50)
    print(f"正常运单（0）数量：{len(y_resampled[y_resampled==0])}，占比：{len(y_resampled[y_resampled==0])/len(y_resampled):.4f}")
    print(f"异常运单（1）数量：{len(y_resampled[y_resampled==1])}，占比：{len(y_resampled[y_resampled==1])/len(y_resampled):.4f}")

    return pipeline


# -------------------------- 3. 模型评价 --------------------------
def evaluate_model(model, X_train, y_train):
    """评估模型性能（使用训练集交叉验证思路，实际应拆分验证集）"""
    # 拆分训练集为训练集和验证集（8:2），分层抽样保持类别分布
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    # 用拆分后的训练集训练模型
    model.fit(X_tr, y_tr)

    # 验证集预测
    y_val_pred = model.predict(X_val)
    y_val_prob = model.predict_proba(X_val)[:, 1]  # 异常类概率

    # 计算评价指标
    metrics = {
        'accuracy': accuracy_score(y_val, y_val_pred),
        'precision': precision_score(y_val, y_val_pred, zero_division=0),
        'recall': recall_score(y_val, y_val_pred, zero_division=0),
        'f1_score': f1_score(y_val, y_val_pred, zero_division=0),
        'auc': roc_auc_score(y_val, y_val_prob),
        'confusion_matrix': confusion_matrix(y_val, y_val_pred)
    }

    # 打印详细报告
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


# -------------------------- 4. 测试集预测与结果输出 --------------------------
def predict_test_set(model, X_test, test_poi_ids, top_k=300):
    """预测测试集风险概率，选取前300个高风险运单"""
    # 预测异常概率
    test_prob = model.predict_proba(X_test)[:, 1]

    # 构建结果DataFrame
    result_df = pd.DataFrame({
        'poi_id': test_poi_ids,
        'abnormal_probability': test_prob
    })

    # 按异常概率降序排序，选取前300个
    result_df_sorted = result_df.sort_values('abnormal_probability', ascending=False).head(top_k)

    # 输出结果（结果表2）
    result_df_sorted['recommend_service'] = 1  # 1=推荐保障服务
    print(f"\n推荐保障服务的运单数量：{len(result_df_sorted)}")
    print("\n前10个高风险运单：")
    print(result_df_sorted.head(10))

    # 保存结果到Excel
    result_df_sorted.to_excel('结果表2_异常运单推荐.xlsx', index=False)
    print("\n结果已保存到：结果表2_异常运单推荐.xlsx")

    return result_df_sorted


# -------------------------- 主函数执行 --------------------------
if __name__ == "__main__":
    # 数据路径（请替换为实际文件路径）
    TRAIN_PATH = "附件1_含region_id_数据填充后.xlsx"
    TEST_PATH = "附件2_数据填充后.xlsx"

    # 1. 数据预处理
    X_train, y_train, X_test, test_poi_ids = load_and_preprocess_data(TRAIN_PATH, TEST_PATH)

    # 2. 模型训练（强化SMOTEENN）
    model = train_smoteenn_model(X_train, y_train)

    # 3. 模型评价
    model_metrics = evaluate_model(model, X_train, y_train)

    # 4. 测试集预测与推荐
    recommend_result = predict_test_set(model, X_test, test_poi_ids, top_k=300)
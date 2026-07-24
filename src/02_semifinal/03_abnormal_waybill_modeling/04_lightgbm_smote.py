# Project script: LightGBM classifier with SMOTE resampling
# Input: processed semifinal training and prediction datasets
# Output: LightGBM abnormal waybill recommendation result table
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE  # 替换BorderlineSMOTE为基础SMOTE
import warnings

warnings.filterwarnings('ignore')

# 超参数集中管理（更新为SMOTE参数）
PARAMS = {
    'smote': {  # 替换borderline_smote为smote
        'k_neighbors': 5,       # 近邻数
        'random_state': 42,
        'n_jobs': -1,
        'sampling_strategy': 0.3
    },
    'lgb': {  # 轻量化参数，适配所有LightGBM版本
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'max_depth': 7,
        'learning_rate': 0.05,
        'n_estimators': 400,  # 固定迭代次数，避免早停参数问题
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'min_child_samples': 5,
        'class_weight': 'balanced',
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1
    },
    'train_test_split': {
        'test_size': 0.2,
        'random_state': 42
    },
    'top_k': 300
}


# -------------------------- 1. 数据加载与预处理 --------------------------
def load_and_preprocess_data(train_path, test_path):
    """加载并预处理训练集和测试集（增加异常处理）"""
    # 加载数据（增加异常处理）
    try:
        train_df = pd.read_excel(train_path)
        test_df = pd.read_excel(test_path)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"文件路径错误：{e}")
    except Exception as e:
        raise RuntimeError(f"文件加载失败：{e}")

    # 保存测试集的poi_id
    test_poi_ids = test_df['poi_id'].values

    # 定义特征列
    feature_cols = [
        'insured_value', 'product_type', 'transport_type', 'resend_flag',
        'private_waybill_flag', 'protect_flag', 'insurance_flag', 'damage_flag',
        'photo_flag', 'latitude', 'longitude', 'town_id', 'goods_type',
        'delivery_waybill_count'
    ]

    # 检查必要列
    required_train_cols = feature_cols + ['claim_flag', 'poi_id']
    required_test_cols = feature_cols + ['poi_id']
    for col in required_train_cols:
        if col not in train_df.columns:
            raise ValueError(f"训练集缺少列：{col}")
    for col in required_test_cols:
        if col not in test_df.columns:
            raise ValueError(f"测试集缺少列：{col}")

    # 分离特征和标签
    X_train = train_df[feature_cols].copy()
    y_train = train_df['claim_flag'].copy()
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

    # 分类特征编码（仅用训练集拟合，避免数据泄露）
    cat_cols = ['product_type', 'transport_type', 'resend_flag', 'private_waybill_flag',
                'protect_flag', 'insurance_flag', 'damage_flag', 'photo_flag',
                'town_id', 'goods_type']
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        # 仅拟合训练集
        le.fit(X_train[col])
        X_train[col] = le.transform(X_train[col])
        # 测试集处理未见过的类别
        X_test[col] = X_test[col].apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
        le_dict[col] = le

    # 数值特征标准化（仅用训练集拟合）
    num_cols = ['insured_value', 'latitude', 'longitude', 'delivery_waybill_count']
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    # 打印类别分布
    print("=" * 50)
    print("原始训练集类别分布")
    print("=" * 50)
    print(f"正常运单（0）数量：{len(y_train[y_train == 0])}，占比：{len(y_train[y_train == 0]) / len(y_train):.4f}")
    print(f"异常运单（1）数量：{len(y_train[y_train == 1])}，占比：{len(y_train[y_train == 1]) / len(y_train):.4f}")

    # 空值检查
    print(f"\n训练集空值总数：{X_train.isnull().sum().sum()}")
    print(f"测试集空值总数：{X_test.isnull().sum().sum()}")

    return X_train, y_train, X_test, test_poi_ids, le_dict, scaler


# -------------------------- 2. 模型构建与训练 --------------------------
def train_smote_model(X_train, y_train):
    """构建SMOTE过采样+LightGBM模型（兼容所有版本）"""
    # 配置SMOTE
    smote = SMOTE(**PARAMS['smote'])

    # 仅对训练集做过采样
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    # 训练LightGBM（纯sklearn接口，无版本敏感参数）
    classifier = lgb.LGBMClassifier(**PARAMS['lgb'])
    classifier.fit(X_resampled, y_resampled)

    # 打印处理后分布
    print("\n" + "=" * 50)
    print("SMOTE处理后训练集类别分布")
    print("=" * 50)
    print(
        f"正常运单（0）数量：{len(y_resampled[y_resampled == 0])}，占比：{len(y_resampled[y_resampled == 0]) / len(y_resampled):.4f}")
    print(
        f"异常运单（1）数量：{len(y_resampled[y_resampled == 1])}，占比：{len(y_resampled[y_resampled == 1]) / len(y_resampled):.4f}")
    print(f"SMOTE合成样本总数：{len(X_resampled) - len(X_train)}")

    return classifier, smote


# -------------------------- 3. 模型评价 --------------------------
def evaluate_model(X_train, y_train):
    """正确的模型评估流程：拆分验证集→仅训练集过采样→训练→评估"""
    # 拆分训练集和验证集（过采样前）
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=PARAMS['train_test_split']['test_size'],
        random_state=PARAMS['train_test_split']['random_state'],
        stratify=y_train
    )

    # 仅训练集过采样（使用SMOTE）
    smote = SMOTE(**PARAMS['smote'])
    X_tr_resampled, y_tr_resampled = smote.fit_resample(X_tr, y_tr)

    # 训练LightGBM（移除所有版本敏感参数）
    classifier = lgb.LGBMClassifier(**PARAMS['lgb'])
    classifier.fit(X_tr_resampled, y_tr_resampled)

    # 验证集预测
    y_val_prob = classifier.predict_proba(X_val)[:, 1]

    # 调整阈值（关键：从0.5提高到0.7/0.8，需网格搜索最优值）
    threshold = 0.7  # 先尝试0.7~0.9
    y_val_pred = (y_val_prob >= threshold).astype(int)

    # 计算指标
    metrics = {
        'accuracy': accuracy_score(y_val, y_val_pred),
        'precision': precision_score(y_val, y_val_pred, zero_division=0),
        'recall': recall_score(y_val, y_val_pred, zero_division=0),
        'f1_score': f1_score(y_val, y_val_pred, zero_division=0),
        'auc': roc_auc_score(y_val, y_val_prob) if len(np.unique(y_val)) > 1 else 0.5,
        'confusion_matrix': confusion_matrix(y_val, y_val_pred)
    }

    # 打印报告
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

    return metrics, classifier


# -------------------------- 4. 测试集预测 --------------------------
def predict_test_set(model, X_test, test_poi_ids, top_k=300):
    """预测测试集风险概率（增加合理性校验）"""
    # 预测异常概率（标准sklearn接口）
    test_prob = model.predict_proba(X_test)[:, 1]

    # 概率分布校验
    print(f"\n" + "=" * 50)
    print("测试集异常概率统计")
    print("=" * 50)
    print(f"均值：{test_prob.mean():.4f}，中位数：{np.median(test_prob):.4f}")
    print(f"最大值：{test_prob.max():.4f}，最小值：{test_prob.min():.4f}")
    print(f"前{top_k}个高风险运单的最低概率：{np.sort(test_prob)[-top_k]:.4f}")

    # 构建结果
    result_df = pd.DataFrame({
        'poi_id': test_poi_ids,
        'abnormal_probability': test_prob
    })

    # 排序并取前top_k
    result_df_sorted = result_df.sort_values('abnormal_probability', ascending=False).head(top_k)
    result_df_sorted['recommend_service'] = 1

    # 结果校验
    if len(result_df_sorted) < top_k:
        print(f"\n警告：测试集样本数不足{top_k}，实际返回{len(result_df_sorted)}条")

    # 打印结果
    print(f"\n推荐保障服务的运单数量：{len(result_df_sorted)}")
    print("\n前10个高风险运单：")
    print(result_df_sorted.head(10))

    # 保存结果（文件名标注SMOTE）
    result_df_sorted.to_excel('结果表2_异常运单推荐_SMOTE_LightGBM.xlsx', index=False)
    print("\n结果已保存到：结果表2_异常运单推荐_SMOTE_LightGBM.xlsx")

    return result_df_sorted


# -------------------------- 主函数 --------------------------
if __name__ == "__main__":
    # 数据路径（建议改为命令行参数或配置文件）
    TRAIN_PATH = "附件1_含region_id_数据填充后.xlsx"
    TEST_PATH = "附件2_数据填充后.xlsx"

    try:
        # 1. 数据预处理
        X_train, y_train, X_test, test_poi_ids, le_dict, scaler = load_and_preprocess_data(TRAIN_PATH, TEST_PATH)

        # 2. 模型评估（获取最优模型）
        model_metrics, best_model = evaluate_model(X_train, y_train)

        # 3. 用全量训练集训练最终模型
        final_model, smote = train_smote_model(X_train, y_train)

        # 4. 测试集预测
        recommend_result = predict_test_set(final_model, X_test, test_poi_ids, top_k=PARAMS['top_k'])

    except Exception as e:
        print(f"\n程序执行失败：{e}")
        raise
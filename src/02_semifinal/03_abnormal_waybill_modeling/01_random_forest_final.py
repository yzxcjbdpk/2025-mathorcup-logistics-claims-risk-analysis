# Project script: Semifinal Q2 final Random Forest classifier
# Input: processed training and prediction datasets
# Output: abnormal waybill recommendation result table
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
import warnings

warnings.filterwarnings('ignore')


# ===================== 1. 数据加载与预处理（内存优化+特征工程） =====================
def load_and_preprocess_data():
    """
    加载训练/测试数据，优化内存占用，完成特征编码与标准化
    - 分类特征用int8存储，数值特征用float32压缩
    - 严格避免数据泄露（仅用训练集拟合编码器/标准化器）
    """
    # 加载数据（替换为实际文件路径）
    train_df = pd.read_excel(
        "附件1_含region_id_数据填充后.xlsx",
        dtype={'town_id': str, 'goods_type': str, 'poi_id': str}  # 分类特征先按字符串读取
    )
    test_df = pd.read_excel(
        "附件2_数据填充后.xlsx",
        dtype={'town_id': str, 'goods_type': str, 'poi_id': str}
    )

    # 定义有效特征（排除单号、填充标记等无关字段）
    feature_cols = [
        'insured_value', 'product_type', 'transport_type', 'resend_flag',
        'private_waybill_flag', 'protect_flag', 'insurance_flag', 'damage_flag',
        'photo_flag', 'latitude', 'longitude', 'town_id', 'goods_type',
        'delivery_waybill_count', 'pickup_waybill_count', 'poi_id'
    ]
    target_col = 'claim_flag'  # 目标变量：1=异常（理赔），0=正常（未理赔）

    # 1.1 训练数据预处理
    # 删除缺失值（目标变量+特征均不可缺失）
    train_df = train_df.dropna(subset=[target_col] + feature_cols).reset_index(drop=True)
    # 数据类型压缩（减少内存占用）
    num_features = ['insured_value', 'latitude', 'longitude', 'delivery_waybill_count', 'pickup_waybill_count']
    bool_features = ['resend_flag', 'private_waybill_flag', 'protect_flag', 'insurance_flag', 'damage_flag',
                     'photo_flag', 'transport_type']
    cat_features = ['product_type', 'town_id', 'goods_type', 'poi_id']

    train_df[num_features] = train_df[num_features].astype(np.float32)
    train_df[bool_features] = train_df[bool_features].astype(np.int8)

    # 1.2 测试数据预处理（补充缺失特征）
    missing_features = set(feature_cols) - set(test_df.columns)
    for feat in missing_features:
        if feat in bool_features:
            test_df[feat] = np.int8(0)
        elif feat == 'insured_value':
            test_df[feat] = np.float32(0)
        elif feat == 'product_type':
            test_df[feat] = str(1)  # 默认产品类型（参考训练集分布）

    test_df[num_features] = test_df[num_features].astype(np.float32)
    test_df[bool_features] = test_df[bool_features].astype(np.int8)

    # 1.3 分类特征编码（LabelEncoder，处理未见过的类别）
    le_dict = {}
    for feat in cat_features:
        le = LabelEncoder()
        # 用训练集拟合编码器
        train_df[feat] = le.fit_transform(train_df[feat])
        # 处理测试集未知类别
        test_df[feat] = test_df[feat].map(lambda x: x if x in le.classes_ else 'unknown')
        le.classes_ = np.append(le.classes_, 'unknown')  # 新增未知类别
        test_df[feat] = le.transform(test_df[feat]).astype(np.int8)
        le_dict[feat] = le

    # 1.4 数值特征标准化
    scaler = StandardScaler()
    train_df[num_features] = scaler.fit_transform(train_df[num_features])
    test_df[num_features] = scaler.transform(test_df[num_features])

    return train_df[feature_cols], train_df[target_col], test_df[feature_cols], test_df


# ===================== 2. 分层随机降采样（多数类）实现 =====================
def stratified_downsample(X, y, stratify_cols, target_ratio=2):
    """
    对多数类（y=0）进行分层随机降采样，保留分层特征的分布
    :param X: 特征矩阵
    :param y: 目标变量
    :param stratify_cols: 分层特征列表（如['poi_id', 'transport_type']）
    :param target_ratio: 降采样后多数类:少数类比例（默认2:1）
    :return: 降采样后的X_down, y_down
    """
    # 合并特征和目标变量，便于分层操作
    df_combined = pd.concat([X, y.reset_index(drop=True)], axis=1)
    df_majority = df_combined[df_combined[target_col] == 0]  # 多数类（正常运单）
    df_minority = df_combined[df_combined[target_col] == 1]  # 少数类（异常运单）

    N_min = len(df_minority)
    target_N_major = target_ratio * N_min  # 降采样后多数类目标数量

    # 按分层特征分组，计算每组应采样数量（维持原始分布）
    group_counts = df_majority.groupby(stratify_cols).size()  # 每组多数类样本数
    group_ratio = group_counts / group_counts.sum()  # 每组占多数类的比例
    group_sample_nums = (group_ratio * target_N_major).astype(int)  # 每组采样数量
    group_sample_nums = group_sample_nums.clip(lower=1)  # 确保每组至少保留1个样本（避免关键组丢失）

    # 分层采样
    df_majority_downsampled = []
    for group_keys, sample_num in group_sample_nums.items():
        # 构建分组筛选条件
        filter_mask = True
        for i, col in enumerate(stratify_cols):
            filter_mask &= (df_majority[col] == group_keys[i])

        group_df = df_majority[filter_mask]
        # 若组内样本数不足，全部保留；否则按目标数量采样
        if len(group_df) <= sample_num:
            sampled_group = group_df
        else:
            sampled_group = group_df.sample(n=sample_num, random_state=42, replace=False)

        df_majority_downsampled.append(sampled_group)

    # 合并降采样后的多数类和全部少数类
    df_majority_downsampled = pd.concat(df_majority_downsampled, ignore_index=True)
    df_downsampled = pd.concat([df_majority_downsampled, df_minority], ignore_index=True)

    # 分离特征和目标变量
    X_down = df_downsampled.drop(columns=[target_col])
    y_down = df_downsampled[target_col]

    return X_down, y_down


# ===================== 3. 混合采样（分层降采样+SMOTE）+ 模型训练 =====================
def train_hybrid_sampling_rf(X_train, y_train):
    """
    步骤：1. 划分训练/验证集 → 2. 训练集多数类分层降采样 → 3. SMOTE过采样少数类 → 4. 随机森林训练
    """
    # 3.1 划分训练集和验证集（8:2，按目标变量分层，避免分布偏移）
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )

    # 3.2 训练集多数类分层降采样（分层特征：POI+运输类型，目标比例2:1）
    stratify_cols = ['poi_id', 'transport_type']  # 物流场景核心分层特征
    X_tr_down, y_tr_down = stratified_downsample(X_tr, y_tr, stratify_cols, target_ratio=2)
    print(f"分层降采样后 - 训练集：正常运单{sum(y_tr_down == 0)}，异常运单{sum(y_tr_down == 1)}")

    # 3.3 SMOTE过采样（平衡少数类，目标比例1:1）
    smote = SMOTE(
        sampling_strategy=1.0,  # 过采样后少数类=多数类数量
        random_state=42,
        k_neighbors=5  # 近邻数（数据量大时可调整为3）
    )
    X_tr_hybrid, y_tr_hybrid = smote.fit_resample(X_tr_down, y_tr_down)
    print(f"混合采样后 - 训练集：正常运单{sum(y_tr_hybrid == 0)}，异常运单{sum(y_tr_hybrid == 1)}")

    # 3.4 初始化随机森林模型（平衡精度与内存）
    rf_model = RandomForestClassifier(
        n_estimators=180,  # 决策树数量
        max_depth=9,  # 限制树深度，避免过拟合
        min_samples_split=6,  # 分裂最小样本数
        min_samples_leaf=3,  # 叶节点最小样本数
        random_state=42,
        class_weight=None,  # 已通过混合采样平衡，无需额外加权
        n_jobs=-1,  # 并行计算
        verbose=0
    )

    # 3.5 训练模型
    rf_model.fit(X_tr_hybrid, y_tr_hybrid)

    # 3.6 验证集评价
    y_val_pred = rf_model.predict(X_val)
    y_val_proba = rf_model.predict_proba(X_val)[:, 1]
    val_metrics = {
        '验证集准确率': accuracy_score(y_val, y_val_pred),
        '验证集精确率': precision_score(y_val, y_val_pred),
        '验证集召回率': recall_score(y_val, y_val_pred),
        '验证集F1': f1_score(y_val, y_val_pred),
        '验证集AUC': roc_auc_score(y_val, y_val_proba)
    }

    # 3.7 5折交叉验证（用混合采样管道避免数据泄露）
    hybrid_pipeline = Pipeline([
        ('stratified_downsample', lambda data: stratified_downsample(data[0], data[1], stratify_cols)[0]),
        ('smote', SMOTE(sampling_strategy=1.0, random_state=42)),
        ('rf', rf_model)
    ])

    cv_scores = {
        'CV准确率': cross_val_score(hybrid_pipeline, X_train, y_train, cv=5, scoring='accuracy').mean(),
        'CV精确率': cross_val_score(hybrid_pipeline, X_train, y_train, cv=5, scoring='precision').mean(),
        'CV召回率': cross_val_score(hybrid_pipeline, X_train, y_train, cv=5, scoring='recall').mean(),
        'CV_F1': cross_val_score(hybrid_pipeline, X_train, y_train, cv=5, scoring='f1').mean(),
        'CV_AUC': cross_val_score(hybrid_pipeline, X_train, y_train, cv=5, scoring='roc_auc').mean()
    }

    # 特征重要性
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)

    return rf_model, val_metrics, cv_scores, feature_importance, X_val, y_val


# ===================== 4. 模型详细评价 =====================
def evaluate_model(model, X_val, y_val):
    """用验证集全面评价模型性能（重点关注异常运单识别能力）"""
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)[:, 1]

    print("\n" + "=" * 60)
    print("模型详细评价报告（验证集）")
    print("=" * 60)
    print(f"混淆矩阵:\n{confusion_matrix(y_val, y_pred)}")
    print(f"\n准确率: {accuracy_score(y_val, y_pred):.4f}")
    print(f"精确率: {precision_score(y_val, y_pred):.4f} （推荐运单中真实异常占比）")
    print(f"召回率: {recall_score(y_val, y_pred):.4f} （真实异常运单被识别比例）")
    print(f"F1分数: {f1_score(y_val, y_pred):.4f} （精确率+召回率平衡指标）")
    print(f"AUC分数: {roc_auc_score(y_val, y_pred_proba):.4f} （分类区分能力）")
    print("\n分类报告:\n", classification_report(y_val, y_pred))


# ===================== 5. 待识别运单预测与筛选 =====================
def predict_and_select(test_df, X_test, model, top_k=300):
    """
    预测待识别运单的异常概率，按概率降序筛选Top300推荐保障服务
    输出符合题目要求的结果表2
    """
    # 预测异常概率和标签（压缩数据类型减少内存）
    test_df['异常概率'] = model.predict_proba(X_test)[:, 1].astype(np.float32)
    test_df['预测标签'] = model.predict(X_test).astype(np.int8)

    # 按异常概率降序排序，取Top300高风险运单
    high_risk_df = test_df.sort_values('异常概率', ascending=False).head(top_k).copy()

    # 生成结果表2（严格遵循题目要求格式）
    result_table2 = high_risk_df[['poi_id', 'latitude', 'longitude', 'town_id', 'goods_type',
                                  '异常概率', '预测标签']].copy()
    result_table2.columns = [
        'POI_ID', '纬度', '经度', '四级地址ID', '托寄物品类',
        '异常概率', '是否异常（1=是）'
    ]
    result_table2['是否推荐保障服务'] = '是'  # 选中的300个运单均推荐

    # 生成全部运单预测结果（可选，用于后续分析）
    all_result = test_df[['poi_id', 'latitude', 'longitude', 'town_id', 'goods_type',
                          '异常概率', '预测标签']].copy()
    all_result.columns = result_table2.columns[:-1]
    all_result['是否推荐保障服务'] = all_result.index.isin(high_risk_df.index).map({True: '是', False: '否'})

    return result_table2, all_result


# ===================== 主函数执行 =====================
if __name__ == "__main__":
    # 全局变量定义（目标变量列名）
    global target_col
    target_col = 'claim_flag'

    # 1. 数据加载与预处理
    X_train, y_train, X_test, test_df = load_and_preprocess_data()
    print(f"原始训练数据：总量{len(X_train)}，异常运单{y_train.sum()}，异常率{y_train.mean():.2%}")
    print(f"待预测数据量：{len(X_test)}")

    # 2. 混合采样+模型训练
    rf_model, val_metrics, cv_scores, feature_importance, X_val, y_val = train_hybrid_sampling_rf(X_train, y_train)

    # 3. 输出评价结果
    print("\n" + "=" * 60)
    print("验证集核心指标")
    print("=" * 60)
    for k, v in val_metrics.items():
        print(f"{k}: {v:.4f}")

    print("\n" + "=" * 60)
    print("5折交叉验证结果（避免过拟合）")
    print("=" * 60)
    for k, v in cv_scores.items():
        print(f"{k}: {v:.4f}")

    # 详细评价报告
    evaluate_model(rf_model, X_val, y_val)

    # 4. 特征重要性分析（物流场景关键影响因素）
    print("\n" + "=" * 60)
    print("特征重要性Top10（异常运单关键识别因子）")
    print("=" * 60)
    print(feature_importance.head(10))

    # 5. 预测与筛选Top300高风险运单
    result_table2, all_result = predict_and_select(test_df, X_test, rf_model, top_k=300)

    # 6. 保存结果（符合题目提交要求）
    result_table2.to_excel("结果表2_高风险运单推荐（混合采样）.xlsx", index=False)
    all_result.to_excel("所有运单预测结果（混合采样）.xlsx", index=False)

    print(f"\n结果保存完成！")
    print(f"推荐保障服务运单数量：{len(result_table2)}")
    print(f"推荐运单平均异常概率：{result_table2['异常概率'].mean():.4f}")
    print(f"推荐运单中预测异常标签占比：{result_table2['是否异常（1=是）'].mean():.2%}")
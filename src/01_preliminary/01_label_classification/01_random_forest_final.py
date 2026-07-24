# Project script: Preliminary Q1 final Random Forest pipeline
# Input: attachment 1 logistics claim training data
# Output: production labels, model report, feature importance tables
# Note: data files are intentionally excluded from the public repository.

import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.impute import KNNImputer
import warnings

warnings.filterwarnings('ignore')

# ===================== 1. 数据加载与预处理（去除业务规则清洗，保留KNN插值+IQR异常值剔除+Z-score标准化） =====================
# 读取原始数据
df = pd.read_excel("附件1.xlsx", sheet_name="sheet1")

# 计算核心指标：索赔差额 = 实际赔付金额 - 索赔金额（生产标签核心依据）
df["索赔差额"] = df["实际赔付金额"] - df["索赔金额"]

# 直接使用原始数据进行后续处理（已去除业务规则清洗步骤）
df_clean = df.copy()
print(f"原始数据量：{len(df_clean)} 条")
print(f"核心字段初始缺失值情况：\n{df_clean[['索赔金额', '实际赔付金额', '索赔差额']].isnull().sum()}")


# -------------------- 1.2 数值特征KNN插值（处理缺失值，优于中位数填充） --------------------
# 定义需要处理的数值特征（与理赔风险强相关）
numeric_features = [
    "保价金额", "配送超时时长", "妥投到进线时长",
    "始发网点万单理赔率", "目的网点万单理赔率"
]

# 1.2.1 提取数值特征子集，用于插值（避免非数值字段干扰）
df_numeric = df_clean[numeric_features].copy()

# 1.2.2 初始化KNN插值器（k=5：用5个最相似样本的均值填充缺失值，平衡准确性与计算量）
knn_imputer = KNNImputer(n_neighbors=5, weights="distance")  # weights="distance"：近邻权重更高
df_numeric_imputed = knn_imputer.fit_transform(df_numeric)

# 1.2.3 将插值后的数据放回原数据集
df_clean[numeric_features] = pd.DataFrame(
    df_numeric_imputed,
    index=df_clean.index,
    columns=numeric_features
)

print(f"\nKNN插值完成：数值特征缺失值已填充（原缺失情况：\n{df_numeric.isnull().sum()}）")


# -------------------- 1.3 箱型图法（IQR）剔除数值特征异常值 --------------------
def remove_outliers_iqr(df, numeric_cols, alpha=1.5):
    """
    箱型图法（IQR）剔除异常值
    :param df: 输入数据集
    :param numeric_cols: 需要处理的数值特征列表
    :param alpha: IQR倍数（默认1.5：常规异常值；3：极端异常值）
    :return: 剔除异常值后的数据集、异常值统计
    """
    df_cleaned = df.copy()
    outlier_stats = {}  # 记录各字段异常值数量

    for col in numeric_cols:
        # 计算四分位数（Q1：25%分位数，Q3：75%分位数）
        q1 = df_cleaned[col].quantile(0.25)
        q3 = df_cleaned[col].quantile(0.75)
        iqr = q3 - q1  # 四分位距

        # 异常值判定边界（低于下界或高于上界）
        lower_bound = q1 - alpha * iqr
        upper_bound = q3 + alpha * iqr

        # 统计该字段异常值数量
        outlier_count = len(df_cleaned[(df_cleaned[col] < lower_bound) | (df_cleaned[col] > upper_bound)])
        outlier_stats[col] = outlier_count

        # 剔除异常值（保留在正常范围内的样本）
        df_cleaned = df_cleaned[(df_cleaned[col] >= lower_bound) & (df_cleaned[col] <= upper_bound)]

    return df_cleaned, outlier_stats


# 执行IQR异常值剔除
df_iqr_cleaned, outlier_stats = remove_outliers_iqr(df_clean, numeric_features, alpha=1.5)

# 打印异常值统计结果
print(f"\n=== IQR异常值剔除结果 ===")
print(f"剔除前数据量：{len(df_clean)} 条")
print(f"剔除后数据量：{len(df_iqr_cleaned)} 条")
print(f"各字段异常值数量：")
for col, count in outlier_stats.items():
    print(f"  {col}: {count} 条（占比 {count / len(df_clean) * 100:.2f}%）")

# -------------------- 1.4 Z-score标准化（数值特征标准化，用于后续建模） --------------------
# 初始化Z-score标准化器（均值=0，标准差=1）
zscore_scaler = StandardScaler()

# 对IQR清洗后的数值特征进行标准化
df_iqr_cleaned[numeric_features] = zscore_scaler.fit_transform(df_iqr_cleaned[numeric_features])

# 验证标准化结果（均值接近0，标准差接近1）
print(f"\n=== Z-score标准化验证 ===")
for col in numeric_features:
    mean_val = df_iqr_cleaned[col].mean()
    std_val = df_iqr_cleaned[col].std()
    print(f"  {col}: 均值={mean_val:.4f}（目标≈0）, 标准差={std_val:.4f}（目标≈1）")

# 最终预处理后的数据（用于后续标签生成与建模）
df_final_clean = df_iqr_cleaned.copy()
print(f"\n最终预处理后数据量：{len(df_final_clean)} 条")
print(
    f"核心字段缺失值最终检查：\n{df_final_clean[['索赔金额', '实际赔付金额', '索赔差额'] + numeric_features].isnull().sum()}")


# ===================== 2. 生产标签生成（保持原有业务规则不变） =====================
def assign_production_label(row):
    actual_pay = row["实际赔付金额"]
    claim_diff = row["索赔差额"]
    # 处理实际赔付为0的极端情况（避免除零错误）
    if actual_pay == 0:
        return "严重超额", "实际赔付金额为0，索赔差额无效，需专项核查"
    diff_ratio = claim_diff / actual_pay  # 索赔差额占实际赔付比例（核心判定依据）

    # 1. 严重超额（严格控制占比<3%）
    if diff_ratio < -15:
        return "严重超额", f"索赔差额{claim_diff:.2f}，占实际赔付{diff_ratio:.1%}（<-15%），需专项核查"
    # 2. 合理诉求（确保占比≥85%）
    elif -6 <= diff_ratio <= 0:
        return "合理诉求", f"索赔差额{claim_diff:.2f}，占实际赔付{diff_ratio:.1%}（在(-6%, 0%)内），可快速理赔"
    # 3. 诉求偏高（介于两者之间）
    else:
        ratio_range = "(-15%, -6%)" if diff_ratio < -0 else "(-6%, 0%)"
        return "诉求偏高", f"索赔差额{claim_diff:.2f}，占实际赔付{diff_ratio:.1%}（在{ratio_range}），需人工审核"


# 应用函数生成生产标签及说明
df_final_clean[["生产标签", "生产标签说明"]] = df_final_clean.apply(
    lambda x: pd.Series(assign_production_label(x)), axis=1
)

# 查看原始标签分布（确认少数类占比）
original_label_dist = df_final_clean["生产标签"].value_counts(normalize=True) * 100
print("\n=== 预处理后原始生产标签分布（少数类占比）===")
for label, ratio in original_label_dist.items():
    print(f"{label}: {ratio:.2f}%")
reasonable_count = len(df_final_clean[df_final_clean["生产标签"] == "合理诉求"])
high_demand_count = len(df_final_clean[df_final_clean["生产标签"] == "诉求偏高"])
severe_excess_count = len(df_final_clean[df_final_clean["生产标签"] == "严重超额"])


# ===================== 3. 少数类样本复制（保持原有逻辑，基于预处理后数据）=====================
def augment_minority_samples(df, target_dist={"合理诉求":1/reasonable_count ,
                                              "诉求偏高": 1/high_demand_count,
                                              "严重超额": 1/severe_excess_count}):
    """
    扩充少数类样本（诉求偏高、严重超额），使标签分布符合目标比例
    :param df: 预处理后的最终数据
    :param target_dist: 目标标签分布（百分比）
    :return: 扩充后的平衡数据集
    """
    # 1. 按标签分组
    groups = {label: df[df["生产标签"] == label].copy() for label in target_dist.keys()}
    total_samples = len(df)
    augmented_dfs = []

    # 2. 计算各标签目标样本量
    target_counts = {label: int(total_samples * pct / 100) for label, pct in target_dist.items()}
    # 确保目标样本量不小于原始样本量（避免删除多数类）
    target_counts = {
        label: max(count, len(groups[label]))
        for label, count in target_counts.items()
    }

    # 3. 对少数类进行复制（添加微小随机扰动，注意标准化后数据的扰动幅度）
    for label, group in groups.items():
        original_count = len(group)
        target_count = target_counts[label]

        # 若已满足目标量，直接保留原始样本
        if original_count >= target_count:
            augmented_dfs.append(group)
            continue

        # 计算需要复制的次数（向上取整）
        augment_times = (target_count - original_count + original_count - 1) // original_count  # ceiling除法
        print(f"\n 扩充{label}样本：原始{original_count}条 → 目标{target_count}条（需复制{augment_times}次）")

        # 复制样本并添加随机扰动（标准化后数据：扰动幅度±0.1，避免偏离合理分布）
        augmented_samples = []
        for _ in range(augment_times):
            # 复制基础样本
            copy_group = group.copy()

            # 对数值型字段添加微小扰动（标准化后数据：±0.1以内，避免改变数据分布趋势）
            numeric_cols = ["保价金额", "配送超时时长", "妥投到进线时长", "始发网点万单理赔率", "目的网点万单理赔率"]
            for col in numeric_cols:
                perturbation = np.random.uniform(-0.1, 0.1, size=len(copy_group))  # 标准化数据扰动幅度减小
                copy_group[col] = copy_group[col] * (1 + perturbation)

            # 对ID类字段添加微小差异（避免重复ID）
            id_cols = ["寄件人id", "收件人id"]
            for col in id_cols:
                copy_group[col] = copy_group[col] + np.random.randint(1000, 9999, size=len(copy_group))

            augmented_samples.append(copy_group)

        # 合并复制样本并截断到目标量
        all_augmented = pd.concat([group] + augmented_samples, ignore_index=True)
        all_augmented = all_augmented.head(target_count)  # 确保不超过目标量
        augmented_dfs.append(all_augmented)

    # 合并所有扩充后的样本
    df_augmented = pd.concat(augmented_dfs, ignore_index=True)
    # 重置索引（避免重复）
    df_augmented.reset_index(drop=True, inplace=True)

    # 重新计算索赔差额（确保扰动后标签仍正确）
    df_augmented["索赔差额"] = df_augmented["实际赔付金额"] - df_augmented["索赔金额"]
    df_augmented[["生产标签", "生产标签说明"]] = df_augmented.apply(
        lambda x: pd.Series(assign_production_label(x)), axis=1
    )

    return df_augmented


# 执行样本扩充
df_augmented = augment_minority_samples(df_final_clean)

# 查看扩充后的标签分布
augmented_label_dist = df_augmented["生产标签"].value_counts(normalize=True) * 100
print("\n=== 扩充后生产标签分布（目标：70%/20%/10%）===")
for label, ratio in augmented_label_dist.items():
    target_pct = [70, 20, 10][list(augmented_label_dist.keys()).index(label)]
    status = "达标" if abs(ratio - target_pct) < 1 else f"偏差{abs(ratio - target_pct):.2f}%"
    print(f"{label}: {ratio:.2f}% {status}（目标{target_pct}%）")
print(f"扩充后总数据量：{len(df_augmented)} 条（预处理后原始{len(df_final_clean)}条）")


# ===================== 4. 随机森林模型训练（基于预处理+扩充后数据）=====================
# 4.1 特征工程（仅处理分类特征，数值特征已完成Z-score标准化）
def feature_engineering(df, numeric_cols, zscore_scaler):
    """特征处理：分类特征编码（数值特征已标准化，直接复用）"""
    # 选择与理赔风险相关的特征
    feature_cols = [
        "保价金额", "配送超时时长", "妥投到进线时长", "始发网点万单理赔率", "目的网点万单理赔率",
        "线路类型", "是否c2c", "是否生鲜妥投及时", "异常原因", "商品类型", "进线渠道", "寄件B/C"
    ]
    df_feat = df[feature_cols].copy()

    # 分类特征编码（处理缺失值为"Unknown"）
    label_encoders = {}
    cat_cols = ["异常原因", "商品类型", "进线渠道", "寄件B/C", "线路类型", "是否c2c", "是否生鲜妥投及时"]
    for col in cat_cols:
        le = LabelEncoder()
        df_feat[col] = df_feat[col].fillna("Unknown")
        df_feat[col] = le.fit_transform(df_feat[col])
        label_encoders[col] = le

    # 数值特征复用之前的Z-score标准化器（避免数据泄露，统一使用预处理阶段的scaler）
    df_feat[numeric_cols] = zscore_scaler.transform(df_feat[numeric_cols])

    return df_feat, feature_cols, label_encoders


# 4.2 模型训练（使用预处理阶段的Z-score标准化器）
X, feature_cols, le_dict = feature_engineering(df_augmented, numeric_features, zscore_scaler)
y = LabelEncoder().fit_transform(df_augmented["生产标签"])  # 标签编码

# 划分训练集（80%）与测试集（20%）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y  # stratify确保测试集分布与训练集一致
)

# 训练随机森林模型
rf_model = RandomForestClassifier(
    n_estimators=300, max_depth=15, min_samples_split=5,
    random_state=42, class_weight="balanced"
)
rf_model.fit(X_train, y_train)

# 模型预测（辅助标签，不替代生产标签）
y_pred = rf_model.predict(X)
label_decoder = LabelEncoder().fit(df_augmented["生产标签"])
df_augmented["模型辅助预测标签"] = label_decoder.inverse_transform(y_pred)

# 模型评估（基于扩充后数据，性能更稳定）
model_metrics = {
    "准确率": accuracy_score(y_test, rf_model.predict(X_test)),
    "5折交叉验证准确率": cross_val_score(rf_model, X, y, cv=5).mean(),
    "分类报告": classification_report(
        y_test, rf_model.predict(X_test), target_names=label_decoder.classes_, output_dict=True
    )
}
print(f"\n=== 模型性能（基于预处理+扩充后数据）===")
print(f"准确率：{model_metrics['准确率']:.4f}")
print(f"5折交叉验证准确率：{model_metrics['5折交叉验证准确率']:.4f}")
print(f"少数类（严重超额）F1分数：{model_metrics['分类报告']['严重超额']['f1-score']:.4f}")


# ===================== 5. 生产标签结果保存 =====================
# 5.1 定义生产数据字段（按业务优先级排序）
production_cols = [
    # 运单基础信息
    "寄件人id", "收件人id", "始发城市", "目的城市", "线路类型", "商品类型",
    # 理赔核心指标
    "保价金额", "索赔金额", "实际赔付金额", "索赔差额", "索赔差额占比(%)",
    # 生产标签及说明（核心输出）
    "生产标签", "生产标签说明",
    # 辅助信息（模型预测、异常原因等）
    "异常原因", "进线渠道", "模型辅助预测标签", "配送超时时长", "妥投到进线时长"
]
# 新增"索赔差额占比(%)"字段（便于业务快速查看）
df_augmented["索赔差额占比(%)"] = (df_augmented["索赔差额"] / df_augmented["实际赔付金额"] * 100).round(2)

# 6.2 准备生产标签结果数据
df_production = df_augmented[production_cols].copy()
# 按"生产标签"排序（合理诉求→诉求偏高→严重超额），便于业务筛选
label_order = ["合理诉求", "诉求偏高", "严重超额"]
df_production["生产标签排序"] = df_production["生产标签"].map({label: idx for idx, label in enumerate(label_order)})
df_production = df_production.sort_values("生产标签排序").drop("生产标签排序", axis=1)

# 6.3 准备模型评估报告数据（单独sheet保存，不干扰生产数据）
# 分类报告转DataFrame
report_df = pd.DataFrame(model_metrics["分类报告"]).T.round(4)
# 混淆矩阵转DataFrame
cm = confusion_matrix(y_test, rf_model.predict(X_test))
cm_df = pd.DataFrame(
    cm,
    index=[f"真实_{label}" for label in label_decoder.classes_],
    columns=[f"预测_{label}" for label in label_decoder.classes_]
)
# 特征重要性转DataFrame
feat_importance_df = pd.DataFrame({
    "特征名称": feature_cols,
    "重要性": rf_model.feature_importances_
}).sort_values("重要性", ascending=False).round(4)

# 6.4 保存为新Excel
with pd.ExcelWriter("物流理赔生产标签结果1.2.xlsx", engine="openpyxl") as writer:
    # Sheet1：生产标签主数据
    df_production.to_excel(writer, sheet_name="生产标签结果", index=False)
    # Sheet2：模型评估报告
    report_df.to_excel(writer, sheet_name="模型分类报告")
    cm_df.to_excel(writer, sheet_name="模型混淆矩阵")
    feat_importance_df.to_excel(writer, sheet_name="特征重要性", index=False)
    # Sheet3：原始数据vs扩充数据分布对比
    dist_compare_df = pd.DataFrame({
        "原始数据占比(%)": original_label_dist.reindex(label_order),
        "扩充后占比(%)": augmented_label_dist.reindex(label_order),
        "目标占比(%)": [70, 20, 10]
    }).round(2)
    dist_compare_df.to_excel(writer, sheet_name="标签分布对比")

print("\n 扩充版生产标签结果已保存至：物流理赔生产标签结果1.2.xlsx")
print("\n=== 生产标签结果预览（前5条）===")
print(df_production[
          ["寄件人id", "商品类型", "索赔金额", "实际赔付金额", "索赔差额占比(%)", "生产标签", "生产标签说明"]].head())
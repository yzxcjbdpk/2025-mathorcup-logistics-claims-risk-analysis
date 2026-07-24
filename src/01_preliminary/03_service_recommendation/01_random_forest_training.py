# Project script: Preliminary Q3 service recommendation training
# Input: attachment 1 labeled logistics claim data
# Output: saved model artifacts and recommendation labels
# Note: data files are intentionally excluded from the public repository.

# ===================== 新增：模型保存 =====================
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings

warnings.filterwarnings('ignore')

# ===================== 1. 数据加载与预处理 =====================
# 读取原始数据
df = pd.read_excel("附件1.xlsx", sheet_name="sheet1")

# 计算核心指标：索赔差额 = 实际赔付金额 - 索赔金额（生产标签核心依据）
df["索赔差额"] = df["实际赔付金额"] - df["索赔金额"]

# 数据清洗：保留关键字段非空、无异常值的运单（生产数据质量要求）
df_clean = df.dropna(subset=["索赔金额", "实际赔付金额", "索赔差额", "异常原因", "商品类型"]).copy()
# 过滤无效金额（实际赔付≥0、保价金额≥0，避免生产数据逻辑错误）
df_clean = df_clean[(df_clean["实际赔付金额"] >= 0) & (df_clean["保价金额"] >= 0)]
# 过滤异常时间（妥投到进线时长绝对值过大可能为数据错误，生产中需剔除）
df_clean = df_clean[df_clean["妥投到进线时长"].abs() < 1e9]

print(f"清洗后原始数据量：{len(df_clean)} 条")
print(f"核心字段缺失值检查：\n{df_clean[['索赔金额', '实际赔付金额', '索赔差额']].isnull().sum()}")


# ===================== 2. 生产标签生成（人工规则+说明，不变） =====================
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
df_clean[["生产标签", "生产标签说明"]] = df_clean.apply(
    lambda x: pd.Series(assign_production_label(x)), axis=1
)

# 查看原始标签分布（确认少数类占比）
original_label_dist = df_clean["生产标签"].value_counts(normalize=True) * 100
print("\n=== 原始生产标签分布（少数类占比）===")
for label, ratio in original_label_dist.items():
    print(f"{label}: {ratio:.2f}%")


# ===================== 3. 少数类样本复制=====================
def augment_minority_samples(df, target_dist={"合理诉求": 10, "诉求偏高": 90, "严重超额": 90}):
    """
    扩充少数类样本（诉求偏高、严重超额），使标签分布符合目标比例
    :param df: 清洗后的原始数据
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

    # 3. 对少数类进行复制（添加微小随机扰动）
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

        # 复制样本并添加随机扰动（模拟真实数据差异）
        augmented_samples = []
        for _ in range(augment_times):
            # 复制基础样本
            copy_group = group.copy()

            # 对数值型字段添加微小扰动（±5%以内）
            numeric_cols = ["保价金额", "配送超时时长", "妥投到进线时长", "始发网点万单理赔率", "目的网点万单理赔率"]
            for col in numeric_cols:
                # 扰动幅度：±5%（避免改变数据分布趋势）
                perturbation = np.random.uniform(-0.05, 0.05, size=len(copy_group))
                copy_group[col] = copy_group[col] * (1 + perturbation)
                # 确保金额类字段非负
                if col in ["保价金额"]:
                    copy_group[col] = copy_group[col].clip(lower=0)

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
df_augmented = augment_minority_samples(df_clean)

# 查看扩充后的标签分布
augmented_label_dist = df_augmented["生产标签"].value_counts(normalize=True) * 100
print("\n=== 扩充后生产标签分布（目标：33%/33%/33%）===")
for label, ratio in augmented_label_dist.items():
    status = "达标" if abs(ratio - [33, 33, 33][list(augmented_label_dist.keys()).index(label)]) < 1 else ""
    print(f"{label}: {ratio:.2f}% {status}")
print(f"扩充后总数据量：{len(df_augmented)} 条（原始{len(df_clean)}条）")


# ===================== 4. 随机森林模型训练=====================
# 4.1 特征工程（与原逻辑一致，基于扩充后数据）
def feature_engineering(df):
    """特征处理：分类特征编码、数值特征标准化"""
    # 选择与理赔风险相关的特征
    feature_cols = [
        "保价金额", "配送超时时长", "妥投到进线时长", "始发网点万单理赔率", "目的网点万单理赔率",
        "线路类型", "是否c2c", "是否生鲜妥投及时", "异常原因", "商品类型", "进线渠道", "寄件B/C"
    ]
    df_feat = df[feature_cols].copy()

    # 分类特征编码（处理缺失值为"Unknown"）
    label_encoders = {}
    cat_cols = ["异常原因", "商品类型", "进线渠道", "寄件B/C"]
    for col in cat_cols:
        le = LabelEncoder()
        df_feat[col] = df_feat[col].fillna("Unknown")
        df_feat[col] = le.fit_transform(df_feat[col])
        label_encoders[col] = le

    # 数值特征标准化（填充缺失值为中位数）
    num_cols = ["保价金额", "配送超时时长", "妥投到进线时长", "始发网点万单理赔率", "目的网点万单理赔率"]
    scaler = StandardScaler()
    for col in num_cols:
        df_feat[col] = df_feat[col].fillna(df_feat[col].median())
    df_feat[num_cols] = scaler.fit_transform(df_feat[num_cols])

    return df_feat, feature_cols, label_encoders, scaler


# 4.2 模型训练
X, feature_cols, le_dict, scaler = feature_engineering(df_augmented)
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
print(f"\n=== 模型性能（基于扩充后数据）===")
print(f"准确率：{model_metrics['准确率']:.4f}")
print(f"5折交叉验证准确率：{model_metrics['5折交叉验证准确率']:.4f}")



# ===================== 5. 生产标签结果保存 =====================
# 6.1 定义生产数据字段（按业务优先级排序）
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
with pd.ExcelWriter("物流理赔生产标签结果.xlsx", engine="openpyxl") as writer:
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
        "目标占比(%)": [33, 33, 33]
    }).round(2)
    dist_compare_df.to_excel(writer, sheet_name="标签分布对比")

print("\n 扩充版生产标签结果已保存至：物流理赔生产标签结果.xlsx")
print("\n=== 生产标签结果预览（前5条）===")
print(df_production[
          ["寄件人id", "商品类型", "索赔金额", "实际赔付金额", "索赔差额占比(%)", "生产标签", "生产标签说明"]].head())
# 在模型训练完成后添加
import os

# 创建模型保存目录
if not os.path.exists('models'):
    os.makedirs('models')

# 保存模型和预处理工具
joblib.dump(rf_model, 'models/rf_claim_model.pkl')
joblib.dump(le_dict, 'models/label_encoders.pkl')
joblib.dump(scaler, 'models/standard_scaler.pkl')
joblib.dump(label_decoder, 'models/label_decoder.pkl')

print("\n模型及预处理工具已保存至models目录")


# ===================== 新增：标注附件2的函数 =====================
def process_attachment2(attachment2_path, output_path):
    """使用训练好的模型标注附件2数据"""
    # 1. 加载模型和预处理工具
    rf_model = joblib.load('models/rf_claim_model.pkl')
    le_dict = joblib.load('models/label_encoders.pkl')
    scaler = joblib.load('models/standard_scaler.pkl')
    label_decoder = joblib.load('models/label_decoder.pkl')

    # 2. 加载附件2数据
    df2 = pd.read_excel(attachment2_path, sheet_name="Sheet1")
    print(f"\n加载附件2数据：{len(df2)} 条")

    # 3. 数据预处理（与训练数据保持一致）
    # 计算索赔差额
    df2["索赔差额"] = df2["实际赔付金额"] - df2["索赔金额"]

    # 数据清洗
    df2_clean = df2.dropna(subset=["索赔金额", "实际赔付金额", "索赔差额"]).copy()


    # 4. 特征工程（与训练过程保持一致）
    feature_cols = [
        "保价金额", "配送超时时长", "妥投到进线时长", "始发网点万单理赔率", "目的网点万单理赔率",
        "线路类型", "是否c2c", "是否生鲜妥投及时", "异常原因", "商品类型", "进线渠道", "寄件B/C"
    ]

    # 确保所有特征列存在
    missing_cols = [col for col in feature_cols if col not in df2_clean.columns]
    if missing_cols:
        print(f"警告：附件2缺少以下特征列，将使用默认值填充：{missing_cols}")
        for col in missing_cols:
            df2_clean[col] = 0 if col in ["保价金额", "配送超时时长"] else "Unknown"

    df2_feat = df2_clean[feature_cols].copy()

    # 分类特征编码
    cat_cols = ["异常原因", "商品类型", "进线渠道", "寄件B/C"]
    for col in cat_cols:
        if col in df2_feat.columns:
            df2_feat[col] = df2_feat[col].fillna("Unknown")
            # 使用训练好的编码器
            le = le_dict[col]
            # 处理训练集中未出现的类别
            unknown_mask = ~df2_feat[col].isin(le.classes_)
            if unknown_mask.any():
                df2_feat.loc[unknown_mask, col] = le.classes_[0]  # 用第一个类别代替未知类别
            df2_feat[col] = le.transform(df2_feat[col])

    # 数值特征标准化
    num_cols = ["保价金额", "配送超时时长", "妥投到进线时长", "始发网点万单理赔率", "目的网点万单理赔率"]
    for col in num_cols:
        if col in df2_feat.columns:
            df2_feat[col] = df2_feat[col].fillna(df2_feat[col].median())
    df2_feat[num_cols] = scaler.transform(df2_feat[num_cols])

    # 5. 生成生产标签和模型预测
    # 生成生产标签
    df2_clean[["生产标签", "生产标签说明"]] = df2_clean.apply(
        lambda x: pd.Series(assign_production_label(x)), axis=1
    )

    # 模型预测
    y_pred = rf_model.predict(df2_feat)
    df2_clean["模型辅助预测标签"] = label_decoder.inverse_transform(y_pred)

    # 计算索赔差额占比
    df2_clean["索赔差额占比(%)"] = (df2_clean["索赔差额"] / df2_clean["实际赔付金额"] * 100).round(2)

    # 6. 保存结果
    production_cols = [
        "寄件人id", "收件人id", "始发城市", "目的城市", "线路类型", "商品类型",
        "保价金额", "索赔金额", "实际赔付金额", "索赔差额", "索赔差额占比(%)",
        "生产标签", "生产标签说明",
        "异常原因", "进线渠道", "模型辅助预测标签", "配送超时时长", "妥投到进线时长"
    ]

    # 确保只选择存在的列
    available_cols = [col for col in production_cols if col in df2_clean.columns]
    df2_production = df2_clean[available_cols].copy()

    # 按生产标签排序

    # 保存到Excel
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df2_production.to_excel(writer, sheet_name="附件2标注结果", index=False)

    print(f"附件2标注完成，结果已保存至：{output_path}")
    return df2_production


# ===================== 新增：执行附件2标注 =====================
if __name__ == "__main__":
    # 标注附件2并保存结果
    attachment2_result = process_attachment2(
        attachment2_path="附件2.1.xlsx",  # 附件2的路径
        output_path="附件2_理赔标签结果.xlsx"  # 输出结果路径
    )

    # 预览标注结果
    print("\n=== 附件2标注结果预览（前5条）===")
    preview_cols = ["寄件人id", "商品类型", "索赔金额", "实际赔付金额", "索赔差额占比(%)", "生产标签", "生产标签说明"]
    preview_cols = [col for col in preview_cols if col in attachment2_result.columns]
    print(attachment2_result[preview_cols].head())

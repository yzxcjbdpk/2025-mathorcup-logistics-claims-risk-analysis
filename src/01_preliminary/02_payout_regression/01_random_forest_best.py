# Project script: Preliminary Q2 Random Forest payout regression
# Input: attachment 1 for training and attachment 2 for prediction
# Output: predicted actual payout amount table
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

# ===================== 1. 数据加载与脚本1一致的清洗逻辑 =====================
# 加载训练数据（附件1）和测试数据（附件2）
df_train = pd.read_excel("附件1.xlsx", sheet_name="sheet1")
df_test = pd.read_excel("附件2.xlsx", sheet_name="Sheet1")

# 计算核心指标：索赔差额 = 实际赔付金额 - 索赔金额（与脚本1一致）
df_train["索赔差额"] = df_train["实际赔付金额"] - df_train["索赔金额"]

# 【关键修改】复用脚本1的数据清洗逻辑
# 1. 保留关键字段非空的运单
df_train_clean = df_train.dropna(subset=["索赔金额", "实际赔付金额", "索赔差额"]).copy()
# 2. 过滤无效金额（实际赔付≥0、保价金额≥0）
df_train_clean = df_train_clean[(df_train_clean["实际赔付金额"] >= 0) & (df_train_clean["保价金额"] >= 0)]
# 3. 过滤异常时间（妥投到进线时长绝对值过大的数据）
df_train_clean = df_train_clean[df_train_clean["妥投到进线时长"].abs() < 1e9]

print(f"清洗后训练数据量：{len(df_train_clean)} 条（原始{len(df_train)}条）")
print(f"核心字段缺失值检查：\n{df_train_clean[['索赔金额', '实际赔付金额', '索赔差额']].isnull().sum()}")

# ===================== 2. 生成生产标签 =====================
def assign_production_label(row):
    actual_pay = row["实际赔付金额"]
    claim_diff = row["索赔差额"]
    if actual_pay == 0:
        return "严重超额"
    diff_ratio = claim_diff / actual_pay  # 索赔差额占实际赔付比例
    if diff_ratio < -13.1:
        return "严重超额"
    elif -5 <= diff_ratio <= 0:
        return "合理诉求"
    else:
        return "诉求偏高"

# 为清洗后的训练数据添加生产标签
df_train_clean["生产标签"] = df_train_clean.apply(assign_production_label, axis=1)

# ===================== 3. 按生产标签分布（33%/33%/33%）扩充样本 =====================
def augment_by_label_distribution(df, target_dist={"合理诉求": 10, "诉求偏高": 90, "严重超额": 90}):
    """按目标标签分布扩充样本，逻辑保持不变"""
    df = df.copy()
    groups = {label: df[df["生产标签"] == label].copy() for label in target_dist.keys()}
    total_original = len(df)

    # 计算各标签目标样本量（确保不小于原始样本量）
    target_counts = {
        label: max(int(total_original * pct / 100), len(group))
        for label, pct, group in zip(target_dist.keys(), target_dist.values(), groups.values())
    }

    # 输出原始分布
    original_dist = {label: len(group) / total_original * 100 for label, group in groups.items()}
    print("\n清洗后原始生产标签分布：")
    for label, ratio in original_dist.items():
        print(f"  {label}: {ratio:.2f}%")

    # 扩充少数类样本
    augmented_groups = []
    for label, group in groups.items():
        original_count = len(group)
        target_count = target_counts[label]

        if original_count >= target_count:
            augmented_groups.append(group.head(target_count))
            continue

        augment_times = (target_count - original_count + original_count - 1) // original_count
        print(f"\n扩充{label}样本：原始{original_count}条 → 目标{target_count}条（复制{augment_times}次）")

        # 复制样本并添加微小扰动
        augmented_samples = [group.copy()]
        for _ in range(augment_times):
            copy = group.copy()
            # 数值特征添加±5%扰动
            numeric_cols = ["保价金额", "索赔金额", "配送超时时长", "妥投到进线时长",
                            "始发网点万单理赔率", "目的网点万单理赔率"]
            for col in numeric_cols:
                perturbation = np.random.uniform(-0.05, 0.05, size=len(copy))
                copy[col] = copy[col] * (1 + perturbation)
                if col in ["保价金额", "索赔金额"]:
                    copy[col] = copy[col].clip(lower=0)

            # ID类字段避免重复
            id_cols = ["寄件人id", "收件人id"]
            for col in id_cols:
                copy[col] = copy[col] + np.random.randint(1000, 9999, size=len(copy))

            augmented_samples.append(copy)

        # 合并并截断到目标量
        all_samples = pd.concat(augmented_samples, ignore_index=True)
        augmented_groups.append(all_samples.head(target_count))

    # 合并所有样本
    df_augmented = pd.concat(augmented_groups, ignore_index=True)

    # 输出扩充后分布
    final_dist = df_augmented["生产标签"].value_counts(normalize=True) * 100
    print("\n扩充后生产标签分布：")
    for label, ratio in final_dist.items():
        print(f"  {label}: {ratio:.2f}%")

    return df_augmented

# 执行样本扩充（基于清洗后的数据）
df_train_aug = augment_by_label_distribution(df_train_clean)

# ===================== 4. 特征工程（保持原逻辑） =====================
feature_cols = [
    "保价金额", "索赔金额", "配送超时时长", "妥投到进线时长",
    "始发网点万单理赔率", "目的网点万单理赔率",
    "线路类型", "是否c2c", "是否生鲜妥投及时",
    "异常原因", "商品类型", "进线渠道", "寄件B/C"
]

def feature_engineering(train_df, test_df, feature_cols):
    train_df_feat = train_df[feature_cols].copy()
    test_df_feat = test_df[feature_cols].copy()

    # 分类特征编码
    cat_cols = ["异常原因", "商品类型", "进线渠道", "寄件B/C"]
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        train_df_feat[col] = train_df_feat[col].fillna("Unknown")
        test_df_feat[col] = test_df_feat[col].fillna("Unknown")
        le.fit(list(train_df_feat[col]) + list(test_df_feat[col]))
        train_df_feat[col] = le.transform(train_df_feat[col])
        test_df_feat[col] = le.transform(test_df_feat[col])
        le_dict[col] = le

    # 数值特征标准化
    num_cols = ["保价金额", "索赔金额", "配送超时时长", "妥投到进线时长",
                "始发网点万单理赔率", "目的网点万单理赔率"]
    scaler = StandardScaler()
    for col in num_cols:
        train_median = train_df_feat[col].median()
        train_df_feat[col] = train_df_feat[col].fillna(train_median)
        test_df_feat[col] = test_df_feat[col].fillna(train_median)
    train_df_feat[num_cols] = scaler.fit_transform(train_df_feat[num_cols])
    test_df_feat[num_cols] = scaler.transform(test_df_feat[num_cols])

    return train_df_feat, test_df_feat, le_dict, scaler

# 执行特征工程
X_train, X_test, le_dict, scaler = feature_engineering(df_train_aug, df_test, feature_cols)
y_train = df_train_aug["实际赔付金额"]  # 回归目标：实际赔付金额

# ===================== 5. 模型训练与预测 =====================
rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=15,
    min_samples_split=50,
    random_state=42
)
rf_model.fit(X_train, y_train)

# 预测测试集
y_pred_test = rf_model.predict(X_test)
df_test["预测实际赔付金额"] = y_pred_test

# 测试集评估（若有真实值）
if "实际赔付金额" in df_test.columns:
    y_true_test = df_test["实际赔付金额"]
    mae = mean_absolute_error(y_true_test, y_pred_test)
    rmse = mean_squared_error(y_true_test, y_pred_test, squared=False)
    r2 = r2_score(y_true_test, y_pred_test)
    print(f"\n测试集评估指标：MAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.4f}")

# ===================== 6. 结果保存 =====================
# 读取结果模板并填充预测值
df_result_template = pd.read_excel("Result.xlsx", sheet_name="Sheet1")
pred_map = dict(zip(df_test["运单号"], df_test["预测实际赔付金额"]))
df_result_template["实际赔付金额"] = df_result_template["运单号"].map(pred_map)

# 特征重要性
feat_importance_df = pd.DataFrame({
    "特征名称": feature_cols,
    "重要性": rf_model.feature_importances_
}).sort_values("重要性", ascending=False)

# 训练集评估指标
y_train_pred = rf_model.predict(X_train)
train_metrics = pd.DataFrame({
    "MAE": [mean_absolute_error(y_train, y_train_pred)],
    "RMSE": [mean_squared_error(y_train, y_train_pred, squared=False)],
    "R²": [r2_score(y_train, y_train_pred)]
})

# 保存到Excel
with pd.ExcelWriter("Result_随机森林_脚本1清洗逻辑.xlsx", engine="openpyxl", mode="w") as writer:
    df_result_template.to_excel(writer, sheet_name="Sheet1", index=False)
    train_metrics.to_excel(writer, sheet_name="训练集评估指标", index=False)
    feat_importance_df.to_excel(writer, sheet_name="特征重要性", index=False)

print("\n预测结果已保存到 Result_随机森林_脚本1清洗逻辑.xlsx！")


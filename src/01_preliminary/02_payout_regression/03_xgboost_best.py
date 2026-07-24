# Project script: Preliminary Q2 XGBoost payout regression
# Input: attachment 1 for training and attachment 2 for prediction
# Output: regularized XGBoost prediction workbook
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore')

# ===================== 1. 数据加载与清洗 =====================
df_train = pd.read_excel("附件1.xlsx", sheet_name="sheet1")
df_test = pd.read_excel("附件2.xlsx", sheet_name="Sheet1")

# 计算索赔差额
df_train["索赔差额"] = df_train["实际赔付金额"] - df_train["索赔金额"]

# 数据清洗
df_train_clean = df_train.dropna(subset=["索赔金额", "实际赔付金额", "索赔差额"]).copy()
df_train_clean = df_train_clean[(df_train_clean["实际赔付金额"] >= 0) & (df_train_clean["保价金额"] >= 0)]
df_train_clean = df_train_clean[df_train_clean["妥投到进线时长"].abs() < 1e9]

print(f"清洗后训练数据量：{len(df_train_clean)} 条（原始{len(df_train)}条）")
print(f"核心字段缺失值检查：\n{df_train_clean[['索赔金额', '实际赔付金额', '索赔差额']].isnull().sum()}")


# ===================== 2. 生成生产标签 =====================
def assign_production_label(row):
    actual_pay = row["实际赔付金额"]
    claim_diff = row["索赔差额"]
    if actual_pay == 0:
        return "严重超额"
    diff_ratio = claim_diff / actual_pay
    if diff_ratio < -13.1:
        return "严重超额"
    elif -5 <= diff_ratio <= 0:
        return "合理诉求"
    else:
        return "诉求偏高"


df_train_clean["生产标签"] = df_train_clean.apply(assign_production_label, axis=1)


# ===================== 3. 样本扩充 =====================
def augment_by_label_distribution(df, target_dist={"合理诉求": 10, "诉求偏高": 90, "严重超额": 90}):
    df = df.copy()
    groups = {label: df[df["生产标签"] == label].copy() for label in target_dist.keys()}
    total_original = len(df)

    target_counts = {
        label: max(int(total_original * pct / 100), len(group))
        for label, pct, group in zip(target_dist.keys(), target_dist.values(), groups.values())
    }

    original_dist = {label: len(group) / total_original * 100 for label, group in groups.items()}
    print("\n清洗后原始生产标签分布：")
    for label, ratio in original_dist.items():
        print(f"  {label}: {ratio:.2f}%")

    augmented_groups = []
    for label, group in groups.items():
        original_count = len(group)
        target_count = target_counts[label]

        if original_count >= target_count:
            augmented_groups.append(group.head(target_count))
            continue

        augment_times = (target_count - original_count + original_count - 1) // original_count
        print(f"\n扩充{label}样本：原始{original_count}条 → 目标{target_count}条（复制{augment_times}次）")

        augmented_samples = [group.copy()]
        for _ in range(augment_times):
            copy = group.copy()
            numeric_cols = ["保价金额", "索赔金额", "配送超时时长", "妥投到进线时长",
                            "始发网点万单理赔率", "目的网点万单理赔率"]
            for col in numeric_cols:
                perturbation = np.random.uniform(-0.05, 0.05, size=len(copy))
                copy[col] = copy[col] * (1 + perturbation)
                if col in ["保价金额", "索赔金额"]:
                    copy[col] = copy[col].clip(lower=0)

            id_cols = ["寄件人id", "收件人id"]
            for col in id_cols:
                copy[col] = copy[col] + np.random.randint(1000, 9999, size=len(copy))

            augmented_samples.append(copy)

        all_samples = pd.concat(augmented_samples, ignore_index=True)
        augmented_groups.append(all_samples.head(target_count))

    df_augmented = pd.concat(augmented_groups, ignore_index=True)

    final_dist = df_augmented["生产标签"].value_counts(normalize=True) * 100
    print("\n扩充后生产标签分布：")
    for label, ratio in final_dist.items():
        print(f"  {label}: {ratio:.2f}%")

    return df_augmented


df_train_aug = augment_by_label_distribution(df_train_clean)

# ===================== 4. 特征工程 =====================
feature_cols = [
    "保价金额", "索赔金额", "配送超时时长", "妥投到进线时长",
    "始发网点万单理赔率", "目的网点万单理赔率",
    "线路类型", "是否c2c", "是否生鲜妥投及时",
    "异常原因", "商品类型", "进线渠道", "寄件B/C"
]


def feature_engineering(train_df, test_df, feature_cols):
    train_df_feat = train_df[feature_cols].copy()
    test_df_feat = test_df[feature_cols].copy()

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


# 生成特征矩阵
X_all, X_test, le_dict, scaler = feature_engineering(df_train_aug, df_test, feature_cols)
y_all = df_train_aug["实际赔付金额"]

# 划分训练集和验证集（用于评估正则化效果）
X_train, X_val, y_train, y_val = train_test_split(
    X_all, y_all,
    test_size=0.2,
    random_state=42,
    stratify=df_train_aug["生产标签"]
)

# ===================== 5. XGBoost模型训练（正则化版本） =====================
# 构建带正则化的XGBoost回归模型
# 核心：通过reg_alpha（L1）、reg_lambda（L2）、gamma控制过拟合
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=300,  # 树数量
    max_depth=9,  # 减小树深度（正则化）
    learning_rate=0.05,
    subsample=0.8,  # 样本采样（正则化）可以了
    colsample_bytree=0.8,  # 特征采样（正则化）

    # 正则化参数（核心修改）
    reg_alpha=0.1,  # L1正则化（惩罚绝对值，可让部分特征权重为0）
    reg_lambda=5,  # L2正则化（惩罚平方值，普遍用于防止过拟合）
    gamma=0.1,  # 分裂所需的最小损失减少量（越大越难分裂）

    random_state=42,
    n_jobs=-1
)

# 训练模型（兼容旧版本XGBoost，不依赖early_stopping_rounds）
xgb_model.fit(X_train, y_train)

# 预测与评估
y_train_pred = xgb_model.predict(X_train)
y_val_pred = xgb_model.predict(X_val)
y_pred_test = xgb_model.predict(X_test)

# 评估指标
train_mae = mean_absolute_error(y_train, y_train_pred)
train_rmse = mean_squared_error(y_train, y_train_pred, squared=False)
train_r2 = r2_score(y_train, y_train_pred)

val_mae = mean_absolute_error(y_val, y_val_pred)
val_rmse = mean_squared_error(y_val, y_val_pred, squared=False)
val_r2 = r2_score(y_val, y_val_pred)

print("\n训练集评估指标：")
print(f"  MAE: {train_mae:.2f}, RMSE: {train_rmse:.2f}, R²: {train_r2:.4f}")
print("验证集评估指标：")
print(f"  MAE: {val_mae:.2f}, RMSE: {val_rmse:.2f}, R²: {val_r2:.4f}")

# 测试集评估（若有真实值）
if "实际赔付金额" in df_test.columns:
    y_true_test = df_test["实际赔付金额"]
    test_mae = mean_absolute_error(y_true_test, y_pred_test)
    test_rmse = mean_squared_error(y_true_test, y_pred_test, squared=False)
    test_r2 = r2_score(y_true_test, y_pred_test)
    print("\n测试集评估指标：")
    print(f"  MAE: {test_mae:.2f}, RMSE: {test_rmse:.2f}, R²: {test_r2:.4f}")

df_test["预测实际赔付金额"] = y_pred_test

# ===================== 6. 结果保存 =====================
df_result_template = pd.read_excel("Result.xlsx", sheet_name="Sheet1")
pred_map = dict(zip(df_test["运单号"], df_test["预测实际赔付金额"]))
df_result_template["实际赔付金额"] = df_result_template["运单号"].map(pred_map)

# 特征重要性
feat_importance_df = pd.DataFrame({
    "特征名称": feature_cols,
    "重要性": xgb_model.feature_importances_
}).sort_values("重要性", ascending=False)

# 保存评估指标
metrics_df = pd.DataFrame({
    "指标": ["MAE", "RMSE", "R²"],
    "训练集": [train_mae, train_rmse, train_r2],
    "验证集": [val_mae, val_rmse, val_r2]
})

with pd.ExcelWriter("Result_XGBoost_正则化.xlsx", engine="openpyxl", mode="w") as writer:
    df_result_template.to_excel(writer, sheet_name="Sheet1", index=False)
    metrics_df.to_excel(writer, sheet_name="评估指标", index=False)
    feat_importance_df.to_excel(writer, sheet_name="特征重要性", index=False)

print("\n预测结果已保存到 Result_XGBoost_正则化.xlsx！")
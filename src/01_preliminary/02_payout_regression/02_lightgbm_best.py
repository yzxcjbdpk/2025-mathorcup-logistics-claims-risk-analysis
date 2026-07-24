# Project script: Preliminary Q2 LightGBM payout regression
# Input: attachment 1 for training and attachment 2 for prediction
# Output: LightGBM prediction workbook with metrics
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore')

# ===================== 1. 数据加载与基础预处理 =====================
# 加载数据（保持代码2的sheet指定）
df_train = pd.read_excel("附件1.xlsx", sheet_name="sheet1")
df_test = pd.read_excel("附件2.xlsx", sheet_name="Sheet1")

# 备份运单号（代码1逻辑）
test_waybill_numbers = df_test['运单号']

# 定义代码1的全量特征列（保留所有原始特征，不做筛选）
feature_columns = [
    '线路类型', '是否c2c', '是否生鲜妥投及时', '保价金额', '始发城市', '目的城市',
    '寄件是否内部', '配送超时时长', '异常原因', '进线渠道', '妥投到进线时长', '索赔金额',
    '商品类型', '新旧程度', '寄件B/C', '进线人身份', '始发网点发单量', '始发网点万单理赔率',
    '始发网点赔付比例', '目的网点发单量', '目的网点万单理赔率', '目的网点赔付比例'
]
target_column = '实际赔付金额'

# 识别数值型和类别型特征
numeric_cols = df_train[feature_columns].select_dtypes(include=np.number).columns.tolist()
categorical_cols = df_train[feature_columns].select_dtypes(include=['object', 'category']).columns.tolist()

# 数据类型转换+缺失值填充
# 处理训练集
for col in numeric_cols:
    df_train[col] = pd.to_numeric(df_train[col], errors='coerce')
df_train[target_column] = pd.to_numeric(df_train[target_column], errors='coerce')

# 处理测试集
for col in numeric_cols:
    df_test[col] = pd.to_numeric(df_test[col], errors='coerce')

# 填充缺失值（代码1逻辑：训练集中位数/众数，同步应用到测试集）
for col in numeric_cols:
    median_val = df_train[col].median()
    df_train[col].fillna(median_val, inplace=True)
    df_test[col].fillna(median_val, inplace=True)
df_train[target_column].fillna(df_train[target_column].median(), inplace=True)

for col in categorical_cols:
    mode_val = df_train[col].mode()[0] if not df_train[col].mode().empty else "Unknown"
    df_train[col].fillna(mode_val, inplace=True)
    df_test[col].fillna(mode_val, inplace=True)

# ===================== 2. 代码2的业务级清洗与衍生特征 =====================
df_train["索赔差额"] = df_train["实际赔付金额"] - df_train["索赔金额"]

# 保留代码2的核心业务清洗（剔除异常值）
df_train_clean = df_train.dropna(subset=["索赔金额", "实际赔付金额", "索赔差额"]).copy()
df_train_clean = df_train_clean[(df_train_clean["实际赔付金额"] >= 0) & (df_train_clean["保价金额"] >= 0)]
df_train_clean = df_train_clean[df_train_clean["妥投到进线时长"].abs() < 1e9]

print(f"清洗后训练数据量：{len(df_train_clean)} 条（原始{len(df_train)}条）")
print(f"核心字段缺失值检查：\n{df_train_clean[['索赔金额', '实际赔付金额', '索赔差额']].isnull().sum()}")

# ===================== 3. 代码2的生产标签生成与样本扩充 =====================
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
            numeric_cols_aug = ["保价金额", "索赔金额", "配送超时时长", "妥投到进线时长",
                                "始发网点万单理赔率", "目的网点万单理赔率"]
            for col in numeric_cols_aug:
                if col in numeric_cols:  # 确保仅对数值型特征扰动
                    perturbation = np.random.uniform(-0.05, 0.05, size=len(copy))
                    copy[col] = copy[col] * (1 + perturbation)
                    if col in ["保价金额", "索赔金额"]:
                        copy[col] = copy[col].clip(lower=0)

            id_cols = ["寄件人id", "收件人id"]
            for col in id_cols:
                if col in df.columns:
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

# ===================== 4. 特征工程=====================
def feature_engineering(train_df, test_df, feature_cols):
    train_df_feat = train_df[feature_cols].copy()
    test_df_feat = test_df[feature_cols].copy()

    # 类别特征编码
    for col in categorical_cols:
        if col in feature_cols:  # 仅对选中的类别特征编码
            train_df_feat[col] = train_df_feat[col].astype(str)
            test_df_feat[col] = test_df_feat[col].astype(str)
            le = LabelEncoder()
            all_labels = pd.concat([train_df_feat[col], test_df_feat[col]]).unique()
            le.fit(all_labels)
            train_df_feat[col] = le.transform(train_df_feat[col])
            test_df_feat[col] = le.transform(test_df_feat[col])

    # 数值特征标准化
    scaler = StandardScaler()
    train_df_feat[numeric_cols] = scaler.fit_transform(train_df_feat[numeric_cols])
    test_df_feat[numeric_cols] = scaler.transform(test_df_feat[numeric_cols])

    return train_df_feat, test_df_feat, scaler

# 执行特征工程
X_all, X_test, scaler = feature_engineering(df_train_aug, df_test, feature_columns)
y_all = df_train_aug[target_column]

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(
    X_all, y_all,
    test_size=0.2,
    random_state=42,
    stratify=df_train_aug["生产标签"]
)

print(f"\n训练集样本量：{len(X_train)} 条，验证集样本量：{len(X_val)} 条")

# ===================== 5. 模型训练与预测=====================
lgb_params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'n_estimators': 300,
    'max_depth': 15,
    'learning_rate': 0.1,
    'num_leaves': 31,
    'min_child_samples': 50,
    'random_state': 42,
    'verbosity': -1
}

lgb_model = lgb.LGBMRegressor(**lgb_params)
lgb_model.fit(X_train, y_train)

# 预测与评估
y_train_pred = lgb_model.predict(X_train)
y_val_pred = lgb_model.predict(X_val)
y_pred_test = lgb_model.predict(X_test)

# 评估指标计算
train_mae = mean_absolute_error(y_train, y_train_pred)
train_rmse = mean_squared_error(y_train, y_train_pred, squared=False)
train_r2 = r2_score(y_train, y_train_pred)

val_mae = mean_absolute_error(y_val, y_val_pred)
val_rmse = mean_squared_error(y_val, y_val_pred, squared=False)
val_r2 = r2_score(y_val, y_val_pred)

print("\n===== 训练集评估指标 =====")
print(f"MAE: {train_mae:.2f}")
print(f"RMSE: {train_rmse:.2f}")
print(f"R²: {train_r2:.4f}")

print("\n===== 验证集评估指标 =====")
print(f"MAE: {val_mae:.2f}")
print(f"RMSE: {val_rmse:.2f}")
print(f"R²: {val_r2:.4f}")

if "实际赔付金额" in df_test.columns:
    y_true_test = df_test["实际赔付金额"]
    test_mae = mean_absolute_error(y_true_test, y_pred_test)
    test_rmse = mean_squared_error(y_true_test, y_pred_test, squared=False)
    test_r2 = r2_score(y_true_test, y_pred_test)
    print("\n===== 测试集评估指标 =====")
    print(f"MAE: {test_mae:.2f}, RMSE: {test_rmse:.2f}, R²: {test_r2:.4f}")

# ===================== 6. 结果保存 =====================
df_test["预测实际赔付金额"] = y_pred_test

# 适配模板输出
if "Result.xlsx" in pd.ExcelFile("Result.xlsx").sheet_names:
    df_result_template = pd.read_excel("Result.xlsx", sheet_name="Sheet1")
else:
    df_result_template = pd.DataFrame({"运单号": test_waybill_numbers})
pred_map = dict(zip(df_test["运单号"], df_test["预测实际赔付金额"]))
df_result_template["实际赔付金额"] = df_result_template["运单号"].map(pred_map)

# 特征重要性
feat_importance_df = pd.DataFrame({
    "特征名称": feature_columns,
    "重要性": lgb_model.feature_importances_
}).sort_values("重要性", ascending=False)

# 评估指标汇总
train_val_metrics = pd.DataFrame({
    "指标": ["MAE", "RMSE", "R²"],
    "训练集": [train_mae, train_rmse, train_r2],
    "验证集": [val_mae, val_rmse, val_r2]
})

# 保存结果
with pd.ExcelWriter("Result_LightGBM_整合版.xlsx", engine="openpyxl", mode="w") as writer:
    df_result_template.to_excel(writer, sheet_name="预测结果", index=False)
    train_val_metrics.to_excel(writer, sheet_name="训练集_验证集指标", index=False)
    feat_importance_df.to_excel(writer, sheet_name="特征重要性", index=False)

print("\n预测结果已保存到 Result_LightGBM_整合版.xlsx！")
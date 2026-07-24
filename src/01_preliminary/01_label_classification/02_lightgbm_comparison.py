# Project script: Preliminary Q1 LightGBM comparison model
# Input: attachment 1 logistics claim training data
# Output: LightGBM label predictions and evaluation workbook
# Note: data files are intentionally excluded from the public repository.

import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import lightgbm as lgb
import warnings

warnings.filterwarnings('ignore')

# ===================== 1. 数据加载与预处理 =====================
df = pd.read_excel("附件1.xlsx", sheet_name="sheet1")
df["索赔差额"] = df["实际赔付金额"] - df["索赔金额"]

# 数据清洗
df_clean = df.dropna(subset=["索赔金额", "实际赔付金额", "索赔差额", "异常原因", "商品类型"]).copy()
df_clean = df_clean[(df_clean["实际赔付金额"] >= 0) & (df_clean["保价金额"] >= 0)]
df_clean = df_clean[df_clean["妥投到进线时长"].abs() < 1e9]

print(f"清洗后原始数据量：{len(df_clean)} 条")
print(f"核心字段缺失值检查：\n{df_clean[['索赔金额', '实际赔付金额', '索赔差额']].isnull().sum()}")

# ===================== 2. 生产标签生成（不变） =====================
def assign_production_label(row):
    actual_pay = row["实际赔付金额"]
    claim_diff = row["索赔差额"]
    if actual_pay == 0:
        return "严重超额", "实际赔付金额为0，索赔差额无效，需专项核查"
    diff_ratio = claim_diff / actual_pay

    if diff_ratio < -15:
        return "严重超额", f"索赔差额{claim_diff:.2f}，占实际赔付{diff_ratio:.1%}（<-15%），需专项核查"
    elif -6 <= diff_ratio <= 0:
        return "合理诉求", f"索赔差额{claim_diff:.2f}，占实际赔付{diff_ratio:.1%}（在(-6%, 0%)内），可快速理赔"
    else:
        ratio_range = "(-15%, -6%)" if diff_ratio < -6 else "(-6%, 0%)"
        return "诉求偏高", f"索赔差额{claim_diff:.2f}，占实际赔付{diff_ratio:.1%}（在{ratio_range}），需人工审核"

df_clean[["生产标签", "生产标签说明"]] = df_clean.apply(
    lambda x: pd.Series(assign_production_label(x)), axis=1
)

# 查看原始标签分布
original_label_dist = df_clean["生产标签"].value_counts(normalize=True) * 100
print("\n=== 原始生产标签分布（少数类占比）===")
for label, ratio in original_label_dist.items():
    print(f"{label}: {ratio:.2f}%")

# ===================== 3. 少数类样本复制（不变） =====================
def augment_minority_samples(df, target_dist={"合理诉求": 10, "诉求偏高": 90, "严重超额":90}):
    groups = {label: df[df["生产标签"] == label].copy() for label in target_dist.keys()}
    total_samples = len(df)
    augmented_dfs = []

    target_counts = {label: int(total_samples * pct / 100) for label, pct in target_dist.items()}
    target_counts = {label: max(count, len(groups[label])) for label, count in target_counts.items()}

    for label, group in groups.items():
        original_count = len(group)
        target_count = target_counts[label]

        if original_count >= target_count:
            augmented_dfs.append(group)
            continue

        augment_times = (target_count - original_count + original_count - 1) // original_count
        print(f"\n 扩充{label}样本：原始{original_count}条 → 目标{target_count}条（需复制{augment_times}次）")

        augmented_samples = []
        for _ in range(augment_times):
            copy_group = group.copy()

            # 数值型字段添加扰动
            numeric_cols = ["保价金额", "配送超时时长", "妥投到进线时长", "始发网点万单理赔率", "目的网点万单理赔率"]
            for col in numeric_cols:
                perturbation = np.random.uniform(-0.05, 0.05, size=len(copy_group))
                copy_group[col] = copy_group[col] * (1 + perturbation)
                if col in ["保价金额"]:
                    copy_group[col] = copy_group[col].clip(lower=0)

            # ID类字段添加差异
            id_cols = ["寄件人id", "收件人id"]
            for col in id_cols:
                copy_group[col] = copy_group[col] + np.random.randint(1000, 9999, size=len(copy_group))

            augmented_samples.append(copy_group)

        all_augmented = pd.concat([group] + augmented_samples, ignore_index=True)
        all_augmented = all_augmented.head(target_count)
        augmented_dfs.append(all_augmented)

    df_augmented = pd.concat(augmented_dfs, ignore_index=True)
    df_augmented.reset_index(drop=True, inplace=True)

    # 重新计算标签确保准确性
    df_augmented["索赔差额"] = df_augmented["实际赔付金额"] - df_augmented["索赔金额"]
    df_augmented[["生产标签", "生产标签说明"]] = df_augmented.apply(
        lambda x: pd.Series(assign_production_label(x)), axis=1
    )

    return df_augmented

df_augmented = augment_minority_samples(df_clean)

# 查看扩充后标签分布
augmented_label_dist = df_augmented["生产标签"].value_counts(normalize=True) * 100
print("\n=== 扩充后生产标签分布（目标：33%/33%/33%）===")
label_order = ["合理诉求", "诉求偏高", "严重超额"]
for label in label_order:
    ratio = augmented_label_dist.get(label, 0.0)
    status = "达标" if abs(ratio - 33) < 1 else ""
    print(f"{label}: {ratio:.2f}% {status}")
print(f"扩充后总数据量：{len(df_augmented)} 条（原始{len(df_clean)}条）")

# ===================== 4. LightGBM模型训练（修复早停参数问题） =====================
def feature_engineering(df):
    feature_cols = [
        "保价金额", "配送超时时长", "妥投到进线时长", "始发网点万单理赔率", "目的网点万单理赔率",
        "线路类型", "是否c2c", "是否生鲜妥投及时", "异常原因", "商品类型", "进线渠道", "寄件B/C"
    ]
    df_feat = df[feature_cols].copy()

    # 分类特征编码
    label_encoders = {}
    cat_cols = ["异常原因", "商品类型", "进线渠道", "寄件B/C", "线路类型", "是否c2c", "是否生鲜妥投及时"]
    for col in cat_cols:
        le = LabelEncoder()
        df_feat[col] = df_feat[col].fillna("Unknown")
        df_feat[col] = le.fit_transform(df_feat[col])
        label_encoders[col] = le

    # 数值特征标准化
    num_cols = ["保价金额", "配送超时时长", "妥投到进线时长", "始发网点万单理赔率", "目的网点万单理赔率"]
    scaler = StandardScaler()
    for col in num_cols:
        df_feat[col] = df_feat[col].fillna(df_feat[col].median())
    df_feat[num_cols] = scaler.fit_transform(df_feat[num_cols])

    return df_feat, feature_cols, label_encoders, scaler, cat_cols

# 特征工程与数据划分
X, feature_cols, le_dict, scaler, cat_cols = feature_engineering(df_augmented)
y = LabelEncoder().fit_transform(df_augmented["生产标签"])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 准备LightGBM数据集
lgb_train = lgb.Dataset(X_train, label=y_train, categorical_feature=cat_cols)
lgb_test = lgb.Dataset(X_test, label=y_test, reference=lgb_train, categorical_feature=cat_cols)

# LightGBM参数设置（多分类任务）
params = {
    'objective': 'multiclass',
    'num_class': 3,
    'metric': 'multi_logloss',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'n_estimators': 300,
    'max_depth': 8,
    'num_leaves': 31,
    'min_child_samples': 10,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'random_state': 42,
    'verbose': -1  # 减少冗余输出
}

# 关键修复：使用callbacks传入早停回调（兼容所有LightGBM版本）
early_stopping_callback = lgb.early_stopping(stopping_rounds=50, verbose=True)

# 训练模型（移除early_stopping_rounds，改用callbacks）
lgb_model = lgb.train(
    params,
    lgb_train,

    valid_names=['train', 'test'],
    num_boost_round=300,
    callbacks=[early_stopping_callback],  # 早停回调

)

# 模型预测
y_pred = lgb_model.predict(X, num_iteration=lgb_model.best_iteration).argmax(axis=1)
label_decoder = LabelEncoder().fit(df_augmented["生产标签"])
df_augmented["模型辅助预测标签"] = label_decoder.inverse_transform(y_pred)

# 模型评估
y_test_pred = lgb_model.predict(X_test, num_iteration=lgb_model.best_iteration).argmax(axis=1)
model_metrics = {
    "准确率": accuracy_score(y_test, y_test_pred),
    "5折交叉验证准确率": cross_val_score(
        lgb.LGBMClassifier(**params, n_estimators=lgb_model.best_iteration),
        X, y, cv=5
    ).mean(),
    "分类报告": classification_report(
        y_test, y_test_pred, target_names=label_decoder.classes_, output_dict=True
    )
}

print(f"\n=== 模型性能（基于扩充后数据）===")
print(f"准确率：{model_metrics['准确率']:.4f}")
print(f"5折交叉验证准确率：{model_metrics['5折交叉验证准确率']:.4f}")

# ===================== 5. 生产标签结果保存（不变） =====================
production_cols = [
    "寄件人id", "收件人id", "始发城市", "目的城市", "线路类型", "商品类型",
    "保价金额", "索赔金额", "实际赔付金额", "索赔差额", "索赔差额占比(%)",
    "生产标签", "生产标签说明",
    "异常原因", "进线渠道", "模型辅助预测标签", "配送超时时长", "妥投到进线时长"
]

df_augmented["索赔差额占比(%)"] = (df_augmented["索赔差额"] / df_augmented["实际赔付金额"] * 100).round(2)
df_production = df_augmented[production_cols].copy()

# 按生产标签排序
df_production["生产标签排序"] = df_production["生产标签"].map({label: idx for idx, label in enumerate(label_order)})
df_production = df_production.sort_values("生产标签排序").drop("生产标签排序", axis=1)

# 准备评估报告数据
report_df = pd.DataFrame(model_metrics["分类报告"]).T.round(4)
cm = confusion_matrix(y_test, y_test_pred)
cm_df = pd.DataFrame(
    cm,
    index=[f"真实_{label}" for label in label_decoder.classes_],
    columns=[f"预测_{label}" for label in label_decoder.classes_]
)
feat_importance_df = pd.DataFrame({
    "特征名称": feature_cols,
    "重要性": lgb_model.feature_importance(importance_type='gain')
}).sort_values("重要性", ascending=False).round(4)

# 保存Excel
with pd.ExcelWriter("物流理赔生产标签结果.xlsx", engine="openpyxl") as writer:
    df_production.to_excel(writer, sheet_name="生产标签结果", index=False)
    report_df.to_excel(writer, sheet_name="模型分类报告")
    cm_df.to_excel(writer, sheet_name="模型混淆矩阵")
    feat_importance_df.to_excel(writer, sheet_name="特征重要性", index=False)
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
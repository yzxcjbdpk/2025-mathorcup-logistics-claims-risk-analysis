# Project script: Preliminary Q2 prediction export utility
# Input: trained preprocessing artifacts and test data
# Output: formatted payout prediction result table
# Note: data files are intentionally excluded from the public repository.

import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ===================== 1. 加载保存的模型及预处理对象 =====================
# 模型保存目录（需与训练代码中一致）
model_dir = "saved_models"

# 加载核心组件（顺序无关，确保路径正确）
rf_model = joblib.load(f"{model_dir}/random_forest_claims_model.pkl")  # 随机森林模型
label_encoder = joblib.load(f"{model_dir}/label_encoder.pkl")  # 标签编码器（解码预测结果）
scaler = joblib.load(f"{model_dir}/standard_scaler.pkl")  # 数值特征标准化器
le_dict = joblib.load(f"{model_dir}/category_label_encoders.pkl")  # 分类特征编码器字典
feature_cols = joblib.load(f"{model_dir}/feature_columns.pkl")  # 模型使用的特征列名

print("模型及预处理对象加载完成！")
print(f"模型使用的特征列：{feature_cols}")
print(f"支持的生产标签：{label_encoder.classes_}")


# ===================== 2. 定义数据预处理函数（与训练逻辑一致） =====================
def preprocess_new_data(df_new):
    """
    新数据预处理：与训练时的特征工程逻辑完全一致
    :param df_new: 待预测的新数据（DataFrame格式，需包含所有特征列）
    :return: 预处理后的特征矩阵（可直接输入模型预测）
    """
    # 复制数据避免修改原始数据
    df_feat = df_new[feature_cols].copy()

    # 1. 分类特征编码（使用训练时保存的编码器，避免数据泄露）
    cat_cols = ["异常原因", "商品类型", "进线渠道", "寄件B/C"]
    for col in cat_cols:
        # 处理训练集中未出现的新类别（标记为"Unknown"）
        df_feat[col] = df_feat[col].fillna("Unknown")
        unknown_mask = ~df_feat[col].isin(le_dict[col].classes_)
        df_feat.loc[unknown_mask, col] = "Unknown"

        # 使用训练时的编码器编码
        df_feat[col] = le_dict[col].transform(df_feat[col])

    # 2. 数值特征标准化（使用训练时的标准化器，保持均值/方差一致）
    num_cols = ["保价金额", "配送超时时长", "妥投到进线时长", "始发网点万单理赔率", "目的网点万单理赔率"]
    for col in num_cols:
        # 缺失值填充（与训练时一致：中位数）
        df_feat[col] = df_feat[col].fillna(df_feat[col].median())
    # 标准化（使用训练集的均值和方差，不重新计算）
    df_feat[num_cols] = scaler.transform(df_feat[num_cols])

    return df_feat


# ===================== 3. 读取新数据并预测 =====================
# 读取待预测的新数据（需替换为你的新数据路径，格式与训练数据一致）
# 新数据需包含：所有特征列 + 运单基础信息（用于结果输出）
df_new = pd.read_excel("待预测新数据.xlsx", sheet_name="sheet1")

# （可选）计算核心指标（若新数据未包含索赔差额）
if "索赔差额" not in df_new.columns:
    df_new["索赔差额"] = df_new["实际赔付金额"] - df_new["索赔金额"]

# 数据预处理
df_new_processed = preprocess_new_data(df_new)

# 模型预测（辅助标签）
y_pred = rf_model.predict(df_new_processed)
# 解码预测结果（将数字标签转为文字标签）
df_new["模型辅助预测标签"] = label_encoder.inverse_transform(y_pred)

# （可选）添加预测概率（便于评估置信度）
y_pred_proba = rf_model.predict_proba(df_new_processed)
prob_cols = [f"预测_{label}_概率" for label in label_encoder.classes_]
df_new[prob_cols] = y_pred_proba.round(4) * 100  # 转为百分比格式，保留4位小数

# ===================== 4. 保存预测结果 =====================
# 定义输出字段（运单信息 + 核心指标 + 预测结果）
output_cols = [
    # 运单基础信息
    "寄件人id", "收件人id", "始发城市", "目的城市", "线路类型", "商品类型",
    # 理赔核心指标
    "保价金额", "索赔金额", "实际赔付金额", "索赔差额",
    # 预测结果
    "模型辅助预测标签", *prob_cols,
    # 其他辅助信息
    "异常原因", "进线渠道", "配送超时时长", "妥投到进线时长"
]

# 筛选输出字段并保存
df_output = df_new[output_cols].copy()
df_output.to_excel("新数据理赔标签预测结果.xlsx", index=False, engine="openpyxl")

print(f"\n预测完成！共处理 {len(df_new)} 条数据")
print("\n预测结果预览（前5条）：")
print(df_output[["寄件人id", "商品类型", "索赔金额", "实际赔付金额", "模型辅助预测标签", *prob_cols]].head())
print("\n预测结果已保存至：新数据理赔标签预测结果.xlsx")


# ===================== 5. （可选）使用训练代码的生产标签规则生成最终标签 =====================
# 直接复用训练代码中的 assign_production_label 函数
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


# 生成生产标签及说明
df_new[["生产标签", "生产标签说明"]] = df_new.apply(
    lambda x: pd.Series(assign_production_label(x)), axis=1
)

# 保存包含生产标签的完整结果
df_full_output = df_new[output_cols + ["生产标签", "生产标签说明"]].copy()
df_full_output.to_excel("新数据完整理赔标签结果.xlsx", index=False, engine="openpyxl")
print("包含生产标签的完整结果已保存至：新数据完整理赔标签结果.xlsx")
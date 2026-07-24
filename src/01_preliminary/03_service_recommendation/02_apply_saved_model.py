# Project script: Preliminary Q3 saved model inference
# Input: saved model artifacts and attachment 2
# Output: formatted service recommendation labels
# Note: data files are intentionally excluded from the public repository.

import joblib
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder

# 设置中文显示
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
import warnings

warnings.filterwarnings('ignore')


def load_model_tools(model_dir="logistics_claim_models"):
    """加载保存的模型和预处理工具"""
    # 检查模型目录是否存在
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"模型目录不存在: {model_dir}")

    # 定义模型文件路径
    model_files = {
        "classifier": os.path.join(model_dir, "rf_claim_classifier.pkl"),
        "label_encoders": os.path.join(model_dir, "category_label_encoders.pkl"),
        "scaler": os.path.join(model_dir, "numeric_standard_scaler.pkl"),
        "label_decoder": os.path.join(model_dir, "label_decoder.pkl")
    }

    # 检查文件是否齐全
    for name, path in model_files.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"缺少模型文件: {path}")

    # 加载模型和工具
    print(f"从 {model_dir} 加载模型和预处理工具...")
    model = joblib.load(model_files["classifier"])
    label_encoders = joblib.load(model_files["label_encoders"])
    scaler = joblib.load(model_files["scaler"])
    label_decoder = joblib.load(model_files["label_decoder"])

    return model, label_encoders, scaler, label_decoder


def assign_production_label(row):
    """生产标签生成函数（与训练时保持一致）"""
    actual_pay = row["实际赔付金额"]
    claim_diff = row["索赔差额"]

    # 处理实际赔付为0的极端情况
    if actual_pay == 0:
        return "严重超额", "实际赔付金额为0，索赔差额无效，需专项核查"

    diff_ratio = claim_diff / actual_pay  # 索赔差额占实际赔付比例

    # 1. 严重超额（严格控制占比<3%）
    if diff_ratio < -13.1:
        return "严重超额", f"索赔差额{claim_diff:.2f}，占实际赔付{diff_ratio:.1%}（<-13.1%），需专项核查"
    # 2. 合理诉求（确保占比≥85%）
    elif -5 <= diff_ratio <= 0:
        return "合理诉求", f"索赔差额{claim_diff:.2f}，占实际赔付{diff_ratio:.1%}（在(-5%, 0%)内），可快速理赔"
    # 3. 诉求偏高（介于两者之间）
    else:
        ratio_range = "(-13.1%, -5%)" if diff_ratio < -0 else "(-5%, 0%)"
        return "诉求偏高", f"索赔差额{claim_diff:.2f}，占实际赔付{diff_ratio:.1%}（在{ratio_range}），需人工审核"



def annotate_attachment2(attachment2_path, output_path, model_dir="logistics_claim_models"):
    """标注附件2数据"""
    try:
        # 1. 加载模型和预处理工具（保留模型加载，但不进行预处理）
        model, label_encoders, scaler, label_decoder = load_model_tools(model_dir)

        # 2. 加载附件2数据
        print(f"加载附件2数据: {attachment2_path}")
        df = pd.read_excel(attachment2_path, sheet_name="Sheet1")
        print(f"附件2原始数据量: {len(df)} 条")


        df_clean = df.copy()

        # 确保必要列存在
        required_cols = ["实际赔付金额", "索赔金额"]
        missing_required = [col for col in required_cols if col not in df_clean.columns]
        if missing_required:
            raise ValueError(f"数据缺少必要列: {missing_required}")

        # 计算核心指标
        df_clean["索赔差额"] = df_clean["实际赔付金额"] - df_clean["索赔金额"]

        # 4. 生成标签
        # 生成生产标签（基于人工规则）
        df_clean[["生产标签", "生产标签说明"]] = df_clean.apply(
            lambda x: pd.Series(assign_production_label(x)), axis=1
        )

        # 计算索赔差额占比
        df_clean["索赔差额占比(%)"] = (df_clean["索赔差额"] / df_clean["实际赔付金额"] * 100).round(2)

        # 5. 整理输出结果
        output_cols = [
            # 运单基础信息
            "寄件人id", "收件人id", "始发城市", "目的城市", "线路类型", "商品类型",
            # 理赔核心指标
            "保价金额", "索赔金额", "实际赔付金额", "索赔差额", "索赔差额占比(%)",
            # 生产标签及说明
            "生产标签", "生产标签说明",
            # 辅助信息
            "异常原因", "进线渠道", "配送超时时长", "妥投到进线时长"
        ]

        # 只保留存在的列
        available_cols = [col for col in output_cols if col in df_clean.columns]
        result_df = df_clean[available_cols].copy()

        # 6. 保存结果
        result_df.to_excel(output_path, sheet_name="附件2标注结果", index=False)
        print(f"标注结果已保存至: {output_path}")

        # 7. 输出标签分布统计
        print("\n=== 附件2标注结果标签分布 ===")
        label_dist = result_df["生产标签"].value_counts(normalize=True) * 100
        for label, ratio in label_dist.items():
            print(f"{label}: {ratio:.2f}%")

        return result_df

    except Exception as e:
        print(f"标注过程出错: {str(e)}")
        raise


if __name__ == "__main__":
    # 配置文件路径
    attachment2_path = "附件2.1.xlsx"  # 附件2的路径
    output_path = "附件2.1_标注结果.xlsx"  # 标注结果输出路径
    model_dir = "models"  # 模型保存目录

    # 执行标注
    result = annotate_attachment2(attachment2_path, output_path, model_dir)

    # 预览前5条结果
    print("\n=== 标注结果预览（前5条） ===")
    preview_cols = ["寄件人id", "商品类型", "索赔金额", "实际赔付金额",
                    "索赔差额占比(%)", "生产标签"]
    preview_cols = [col for col in preview_cols if col in result.columns]
    print(result[preview_cols].head())
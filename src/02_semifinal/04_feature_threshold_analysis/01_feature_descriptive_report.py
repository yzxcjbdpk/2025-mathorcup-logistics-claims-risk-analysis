# Project script: Feature descriptive statistics report
# Input: semifinal processed data
# Output: Excel report with numeric and categorical summaries
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')


def load_data(file_path):
    """读取Excel文件"""
    try:
        df = pd.read_excel(file_path)
        print(f"✅ 成功读取文件：{file_path}")
        print(f"📊 数据规模：{df.shape[0]} 行 × {df.shape[1]} 列\n")
        return df
    except Exception as e:
        print(f"❌ 数据读取失败：{str(e)}")
        raise


def basic_data_overview(df):
    """基础数据概览"""
    print("=" * 60)
    print("1. 数据基础信息")
    print("=" * 60)

    # 数据类型统计
    dtype_count = df.dtypes.value_counts()
    print("📋 数据类型分布：")
    for dtype, count in dtype_count.items():
        print(f"   - {dtype}: {count} 列")

    # 缺失值统计
    missing_stats = pd.DataFrame({
        '缺失数量': df.isnull().sum(),
        '缺失比例(%)': (df.isnull().sum() / len(df) * 100).round(2)
    }).sort_values('缺失数量', ascending=False)

    print(f"\n⚠️  缺失值统计（仅显示有缺失的列）：")
    missing_cols = missing_stats[missing_stats['缺失数量'] > 0]
    if len(missing_cols) > 0:
        print(missing_cols)
    else:
        print("   无缺失值")

    # 前5行数据预览
    print(f"\n📄 前5行数据预览：")
    print(df.head())


def numeric_descriptive_stats(df):
    """数值型特征描述性统计"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        print(f"\n📊 无数值型特征")
        return

    print("\n" + "=" * 60)
    print("2. 数值型特征描述性统计")
    print("=" * 60)

    # 基础统计（均值、标准差、分位数等）
    basic_stats = df[numeric_cols].describe().round(2)
    print("📈 基础统计指标（均值/标准差/分位数等）：")
    print(basic_stats)

    # 额外统计（唯一值、零值占比）
    extra_stats = []
    for col in numeric_cols:
        data = df[col]
        extra_stats.append({
            '特征名称': col,
            '唯一值数量': data.nunique(),
            '零值数量': (data == 0).sum(),
            '零值占比(%)': round((data == 0).sum() / len(data) * 100, 2),
            '最大值位置': data.idxmax(),
            '最小值位置': data.idxmin()
        })

    extra_df = pd.DataFrame(extra_stats)
    print(f"\n📋 额外统计信息：")
    print(extra_df)


def categorical_descriptive_stats(df):
    """分类型特征描述性统计"""
    # 识别分类型特征（object类型 + 唯一值少的数值型）
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].nunique() <= 20:  # 唯一值≤20视为分类特征
            categorical_cols.append(col)

    categorical_cols = list(set(categorical_cols))
    if not categorical_cols:
        print(f"\n📊 无分类型特征")
        return

    print("\n" + "=" * 60)
    print("3. 分类型特征描述性统计")
    print("=" * 60)

    for col in categorical_cols:
        print(f"\n🔍 特征：{col}")
        print(f"   数据类型：{df[col].dtype}")
        print(f"   唯一值数量：{df[col].nunique()}")

        # 取值分布（前10个）
        value_counts = df[col].value_counts().head(10)
        print(f"   取值分布（前10）：")
        for val, count in value_counts.items():
            ratio = round(count / len(df) * 100, 2)
            print(f"      {val}: {count} 次（{ratio}%）")


def export_stats_to_excel(df, output_path='数据描述性统计报告.xlsx'):
    """将统计结果导出到Excel（简化版）"""
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # 工作表1：基础概览
        overview_data = pd.DataFrame({
            '项目': ['数据来源', '总行数', '总列数', '数值型列数', '分类型列数', '缺失值总数', '缺失率(%)'],
            '数值': [
                '输入Excel文件',
                len(df),
                len(df.columns),
                len(df.select_dtypes(include=[np.number]).columns),
                len([col for col in df.columns if df[col].dtype == 'object' or df[col].nunique() <= 20]),
                df.isnull().sum().sum(),
                round(df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100, 2)
            ]
        })
        overview_data.to_excel(writer, sheet_name='基础概览', index=False)

        # 工作表2：数值型统计
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            numeric_stats = df[numeric_cols].describe().round(2)
            numeric_stats.to_excel(writer, sheet_name='数值型统计')

        # 工作表3：分类型统计
        categorical_cols = [col for col in df.columns if df[col].dtype == 'object' or df[col].nunique() <= 20]
        if categorical_cols:
            cat_stats = pd.DataFrame()
            for col in categorical_cols:
                counts = df[col].value_counts().head(10)
                cat_stats[col] = counts
            cat_stats.to_excel(writer, sheet_name='分类型统计')

        # 工作表4：原始数据预览
        df.head(50).to_excel(writer, sheet_name='原始数据预览', index=False)

    print(f"\n✅ 统计报告已导出至：{output_path}")


# 主函数：执行描述性统计流程
def main(file_path):
    try:
        # 1. 读取数据
        df = load_data(file_path)

        # 2. 基础数据概览
        basic_data_overview(df)

        # 3. 数值型特征统计
        numeric_descriptive_stats(df)

        # 4. 分类型特征统计
        categorical_descriptive_stats(df)

        # 5. 导出Excel报告
        export_stats_to_excel(df)

        print(f"\n" + "=" * 60)
        print("🎉 描述性统计分析完成！")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 分析失败：{str(e)}")


# 执行入口（修改为你的Excel文件路径）
if __name__ == "__main__":
    EXCEL_FILE_PATH = "D:/桌面/2025年MathorCup大数据挑战赛—赛道B复赛/复赛/特征分析/附件1_含region_id_数据填充后.xlsx"
    main(EXCEL_FILE_PATH)
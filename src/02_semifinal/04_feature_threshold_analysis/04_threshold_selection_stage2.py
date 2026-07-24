# Project script: Threshold selection analysis stage 2
# Input: stage 1 outputs or region statistics workbook
# Output: refined threshold diagnostic plots and tables
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')  # 忽略无关警告

# 设置中文字体，避免中文显示乱码
plt.rcParams['font.sans-serif'] = ['SimHei']  # 黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def load_outlier_rate_data(excel_path, sheet_name=0):
    """
    读取Excel文件并预处理异常率数据（复用函数，避免重复代码）
    """
    try:
        # 读取Excel数据
        df = pd.read_excel(excel_path, sheet_name=sheet_name)

        # 检查是否存在"异常率"列
        if '异常率' not in df.columns:
            raise ValueError("Excel文件中未找到'异常率'列，请检查列名是否正确")

        # 数据预处理：去除缺失值，确保数据为数值类型
        outlier_rate_data = df['异常率'].dropna()  # 删除缺失值
        outlier_rate_data = pd.to_numeric(outlier_rate_data, errors='coerce').dropna()  # 转为数值型

        if len(outlier_rate_data) == 0:
            raise ValueError("'异常率'列中没有有效数值数据")

        return outlier_rate_data, df  # 返回处理后的数据和原始DataFrame

    except FileNotFoundError:
        print(f"错误：未找到文件 {excel_path}，请检查文件路径是否正确")
        return None, None
    except Exception as e:
        print(f"发生错误：{str(e)}")
        return None, None


def plot_outlier_rate_line_chart(data):
    """
    绘制异常率折线图（展示数据趋势）
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # 绘制折线图（带标记点）
    ax.plot(
        data.index, data.values,
        marker='o', markersize=4, linewidth=1.5,
        color='#2E86AB', markerfacecolor='#A23B72',
        label='异常率'
    )

    # 添加均值线
    mean_val = data.mean()
    ax.axhline(y=mean_val, color='red', linestyle='--', linewidth=1.5, label=f'均值 ({mean_val:.4f})')

    # 设置图表样式
    ax.set_title('异常率趋势折线图', fontsize=16, pad=20)
    ax.set_xlabel('数据序号', fontsize=12)
    ax.set_ylabel('异常率', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper right')

    plt.tight_layout()
    plt.show()


def plot_outlier_rate_bar_chart(data):
    """
    绘制异常率条形图（按区间统计数量）
    """
    # 定义异常率区间
    bins = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 1.0]
    labels = ['0-5%', '5-10%', '10-15%', '15-20%', '20-25%', '25%以上']

    # 统计各区间数量
    bin_counts = pd.cut(data, bins=bins, labels=labels, include_lowest=True).value_counts()

    fig, ax = plt.subplots(figsize=(10, 6))

    # 绘制条形图
    bars = ax.bar(
        bin_counts.index, bin_counts.values,
        color=['#F18F01', '#C73E1D', '#2E86AB', '#A23B72', '#F24236', '#6A994E'],
        alpha=0.8, edgecolor='black', linewidth=0.5
    )

    # 在条形上方显示数值
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2., height + 0.5,
            f'{int(height)}', ha='center', va='bottom', fontsize=10
        )

    # 设置图表样式
    ax.set_title('异常率分布条形图', fontsize=16, pad=20)
    ax.set_xlabel('异常率区间', fontsize=12)
    ax.set_ylabel('数据数量', fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()


def plot_all_charts(excel_path, sheet_name=0):
    """
    一键绘制箱线图、折线图、条形图
    """
    # 加载数据
    data, _ = load_outlier_rate_data(excel_path, sheet_name)
    if data is None:
        return

    # 1. 绘制箱线图（复用之前的逻辑，简化版）
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    ax1.boxplot(data, patch_artist=True, labels=['异常率'], boxprops=dict(facecolor='lightblue'))
    ax1.set_title('异常率分布箱线图', fontsize=16)
    ax1.set_ylabel('异常率')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

    # 2. 绘制折线图
    plot_outlier_rate_line_chart(data)

    # 3. 绘制条形图
    plot_outlier_rate_bar_chart(data)


# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 请将下面的路径替换为你的Excel文件实际路径
    excel_file_path = "区域异常统计结果.xlsx"  # 例如："D:/data/异常数据.xlsx"

    # 方式1：单独绘制某一种图表
    # data, df = load_outlier_rate_data(excel_file_path)
    # if data is not None:
    #     plot_outlier_rate_line_chart(data)  # 折线图
    #     plot_outlier_rate_bar_chart(data)   # 条形图

    # 方式2：一键绘制所有三种图表
    plot_all_charts(excel_file_path)
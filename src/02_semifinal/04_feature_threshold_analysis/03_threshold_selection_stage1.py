# Project script: Threshold selection analysis stage 1
# Input: region risk statistics workbook
# Output: threshold diagnostic plots and tables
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
    读取Excel文件并预处理异常率数据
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
    绘制异常率折线图（保留90、95、99分位数参考线）
    """
    # 计算90、95、99分位数
    q90 = data.quantile(0.90)  # 90分位数（P90）
    q95 = data.quantile(0.95)  # 95分位数（P95）
    q99 = data.quantile(0.99)  # 99分位数（P99）

    fig, ax = plt.subplots(figsize=(12, 7))  # 适当放大图表，适配新增的参考线

    # 绘制异常率折线（带标记点）
    ax.plot(
        data.index, data.values,
        marker='o', markersize=4, linewidth=1.5,
        color='#2E86AB', markerfacecolor='#A23B72',
        label='异常率'
    )

    # 添加90分位数参考线（次重点）
    ax.axhline(
        y=q90, color='darkorange', linestyle='-.', linewidth=2.5,
        label=f'90分位数 (P90): {q90:.4f}'
    )

    # 添加95分位数参考线（重点）
    ax.axhline(
        y=q95, color='red', linestyle='--', linewidth=2.5,
        label=f'95分位数 (P95): {q95:.4f}'
    )

    # 添加99分位数参考线（极重点/警戒线）
    ax.axhline(
        y=q99, color='darkred', linestyle='-', linewidth=3,
        label=f'99分位数 (P99): {q99:.4f}'
    )

    # 高亮90-95分位数之间的区域
    ax.fill_between(
        data.index, q90, q95,
        where=(data.values >= q90) & (data.values <= q95),
        color='orange', alpha=0.2, label='90-95分位数区间'
    )

    # 高亮95-99分位数之间的区域（高危区间）
    ax.fill_between(
        data.index, q95, q99,
        where=(data.values >= q95) & (data.values <= q99),
        color='red', alpha=0.2, label='95-99分位数区间'
    )

    # 高亮超过99分位数的区域（极度警示）
    ax.fill_between(
        data.index, q99, data.values,
        where=(data.values >= q99),
        color='darkred', alpha=0.4, label='超过99分位数区域'
    )

    # 设置图表样式
    ax.set_title('异常率趋势折线图（90/95/99分位数）', fontsize=16, pad=20)
    ax.set_xlabel('数据序号', fontsize=12)
    ax.set_ylabel('异常率', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper right', fontsize=9)  # 微调图例字体大小，避免拥挤

    # 可选：设置y轴范围，让重点区域更突出
    # ax.set_ylim(bottom=0, top=max(data.max() * 1.1, q99 * 1.2))

    plt.tight_layout()
    plt.show()


# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 请将下面的路径替换为你的Excel文件实际路径
    excel_file_path = "区域异常统计结果.xlsx"  # 例如："D:/data/异常数据.xlsx"

    # 加载数据并绘制带90/95/99分位数的折线图
    data, df = load_outlier_rate_data(excel_file_path)
    if data is not None:
        plot_outlier_rate_line_chart(data)
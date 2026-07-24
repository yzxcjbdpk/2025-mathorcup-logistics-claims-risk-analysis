# Project script: Exploratory boxplot for claim-related features
# Input: local workbook containing claim feature columns
# Output: matplotlib boxplot
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import matplotlib.pyplot as plt


def plot_boxplot_from_excel(file_path, column_index=23, start_row=2):
    """
    从Excel文件中指定行开始读取数据，绘制指定列的箱线图

    参数:
        file_path: Excel文件路径
        column_index: 列索引，第25列对应索引24（Python从0开始计数）
        start_row: 数据起始行索引（第三行对应索引2）
    """
    try:
        # 读取Excel文件，不使用表头，从指定行开始读取数据
        df = pd.read_excel(file_path, header=None, skiprows=start_row)

        # 检查列索引是否有效
        if column_index >= df.shape[1]:
            raise ValueError(f"指定的列索引超出范围，文件从第{start_row + 1}行开始有{df.shape[1]}列")

        # 获取第25列数据（索引24）并去除空值
        column_data = df.iloc[:, column_index].dropna()

        if column_data.empty:
            print(f"所选列从第{start_row + 1}行开始没有有效数据")
            return

        # 设置中文字体，确保中文正常显示
        plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
        plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

        # 创建箱线图
        plt.figure(figsize=(10, 6))
        plt.boxplot(column_data)

        # 添加标题和标签
        plt.title(f"Excel第{column_index + 1}列（从第{start_row + 1}行开始）数据箱线图")
        plt.ylabel("数据值")

        # 显示网格线
        plt.grid(axis='y', linestyle='--', alpha=0.7)

        # 调整布局并显示图形
        plt.tight_layout()
        plt.show()

    except FileNotFoundError:
        print(f"错误：找不到文件 {file_path}")
    except Exception as e:
        print(f"发生错误：{str(e)}")


# 使用示例

# 使用示例
if __name__ == "__main__":
    # 请将此处替换为你的Excel文件路径
    excel_file_path = "D:/桌面/mathorcup/2025年第六届MathorCup数学应用挑战赛—大数据竞赛初赛赛题/2025年MathorCup大数据挑战赛-赛道B初赛/附件1.xlsx"
    plot_boxplot_from_excel(excel_file_path)
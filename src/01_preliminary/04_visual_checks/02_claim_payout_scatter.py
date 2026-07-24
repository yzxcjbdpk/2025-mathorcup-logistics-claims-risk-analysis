# Project script: Exploratory scatter plot for claim amount and payout
# Input: local workbook containing claim and payout columns
# Output: matplotlib scatter plot
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import matplotlib.pyplot as plt


def plot_columns_scatter(file_path):
    try:
        # 读取Excel文件，不使用表头，直接按位置读取
        df = pd.read_excel(file_path, header=None)

        # 定义列索引（第14列对应索引13，第25列对应索引24）
        x_col = 13  # 第14列
        y_col = 24  # 第25列

        # 检查列索引是否存在
        if x_col >= df.shape[1] or y_col >= df.shape[1]:
            raise ValueError(f"列索引超出范围，文件最大列索引为{df.shape[1] - 1}")

        # 提取第三行（索引2）到最后一行的数据
        x_data = df.iloc[2:, x_col].values
        y_data = df.iloc[2:, y_col].values

        # 创建散点图
        plt.figure(figsize=(16,9))
        plt.scatter(x_data, y_data, alpha=0.4, edgecolors='w', s=10, c='black')

        # 添加标题和标签（可根据实际列名修改）
        plt.title('索赔金额与实际赔付金额散点图', fontproperties='SimHei', fontsize=15)
        plt.xlabel('索赔金额', fontproperties='SimHei', fontsize=12)
        plt.ylabel('实际赔付金额', fontproperties='SimHei', fontsize=12)
        # 计算数据的最大最小值，确定参考线的范围
        min_val = min(min(x_data), min(y_data))
        max_val = max(max(x_data), max(y_data))
        plt.text(
            max_val * 0.8,  # x坐标：设置在参考线末端的90%位置（避免超出图边界）
            max_val * 0.7,  # y坐标：与x坐标相同，确保落在y=x线上
            "y = x",  # 要显示的标注文本
            color='red',  # 文本颜色与参考线一致（红色）
            fontsize=18  # 文本大小
        )

        # 绘制y=x线：起点(min_val, min_val)，终点(max_val, max_val)
        # 'r--' 表示红色(red)虚线，linewidth=2设置线的粗细
        plt.plot([min_val, max_val], [min_val, max_val], 'r--',linestyle='solid', linewidth=2)
        # 添加网格线
        plt.grid(True, linestyle='-', alpha=0.5)

        # 显示图形
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"发生错误: {str(e)}")


# 示例用法
if __name__ == "__main__":
    # 替换为你的Excel文件路径
    excel_file_path = "D:/桌面/mathorcup/2025年第六届MathorCup数学应用挑战赛—大数据竞赛初赛赛题/2025年MathorCup大数据挑战赛-赛道B初赛/附件1.xlsx"
    plot_columns_scatter(excel_file_path)


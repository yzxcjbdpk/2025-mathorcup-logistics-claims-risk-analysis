# Project script: Utility for sorting submission result sheets
# Input: workbook with result sheets
# Output: reordered workbook for review or submission
# Note: data files are intentionally excluded from the public repository.

import pandas as pd


def sort_sheet3_by_last_column(input_file, output_file=None):
    """
    读取Excel文件的Sheet3，按最后一列（数字类型）从小到大排序，并保存结果

    参数:
    input_file: 输入Excel文件路径
    output_file: 输出Excel文件路径，若为None则覆盖原文件
    """
    try:
        # 如果未指定输出文件，则覆盖输入文件
        if output_file is None:
            output_file = input_file

        # 读取所有工作表
        excel_file = pd.ExcelFile(input_file)

        # 检查是否存在Sheet3（区分大小写）
        if 'Sheet3' not in excel_file.sheet_names:
            print("错误：文件中不存在Sheet3")
            return

        # 读取Sheet3数据
        df = pd.read_excel(input_file, sheet_name='Sheet3')

        if df.empty:
            print("Sheet3为空，无需排序")
            return

        # 获取最后一列的列名
        last_column = df.columns[-1]

        # 尝试将最后一列转换为数值类型
        try:
            df[last_column] = pd.to_numeric(df[last_column])
        except ValueError:
            print(f"错误：最后一列'{last_column}'包含非数字值，无法按数字排序")
            return

        # 按最后一列从小到大（升序）排序
        df_sorted = df.sort_values(by=last_column, ascending=True)

        # 创建ExcelWriter对象，用于保存所有工作表
        with pd.ExcelWriter(output_file, engine='openpyxl', mode='w') as writer:
            # 遍历所有工作表，将它们写回文件
            for sheet_name in excel_file.sheet_names:
                if sheet_name == 'Sheet3':
                    # 写入排序后的Sheet3
                    df_sorted.to_excel(writer, sheet_name=sheet_name, index=False)
                else:
                    # 写入其他工作表（保持原样）
                    pd.read_excel(input_file, sheet_name=sheet_name).to_excel(
                        writer, sheet_name=sheet_name, index=False
                    )

        print(f"成功将Sheet3按最后一列'{last_column}'从小到大排序，并保存至 {output_file}")

    except Exception as e:
        print(f"处理过程中出错：{str(e)}")


# 使用示例
if __name__ == "__main__":
    # 输入Excel文件路径
    input_excel = "D:/桌面/mathorcup/2025年第六届MathorCup数学应用挑战赛—大数据竞赛初赛赛题/2025年MathorCup大数据挑战赛-赛道B初赛/新建文件夹/副本附件1.xlsx"
    # 输出Excel文件路径，若为None则覆盖原文件
    output_excel = "D:/桌面/mathorcup/2025年第六届MathorCup数学应用挑战赛—大数据竞赛初赛赛题/2025年MathorCup大数据挑战赛-赛道B初赛/新建文件夹/副本附件2.xlsx"

    # 调用函数进行排序
    sort_sheet3_by_last_column(input_excel, output_excel)

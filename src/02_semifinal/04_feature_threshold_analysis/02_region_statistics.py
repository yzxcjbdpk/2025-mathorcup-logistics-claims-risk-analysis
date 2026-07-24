# Project script: Risk region statistics utility
# Input: region-level result workbook
# Output: aggregated region statistics workbook
# Note: data files are intentionally excluded from the public repository.

import pandas as pd

# 1. 读取Excel文件（核心修改点）
# 请将下面的文件路径替换为你实际的Excel文件路径
excel_file_path = "POI聚类明细.xlsx"  # 例如："运单数据.xlsx"
try:
    # read_excel默认读取第一个工作表，若需指定工作表可加sheet_name参数，如sheet_name="Sheet2"
    df = pd.read_excel(excel_file_path)
    print(f"成功读取Excel文件，共{len(df)}行数据")
except FileNotFoundError:
    print(f"错误：未找到文件 {excel_file_path}，请检查文件路径是否正确")
    exit()
except Exception as e:
    print(f"读取文件时出错：{e}")
    exit()

# 2. 按region_id分组计算核心指标
result = df.groupby('region_id').agg(
    样本总数=('waybill_code', 'count'),  # 按运单号计数，确保样本数准确
    异常样本数=('claim_flag', 'sum'),    # claim_flag=1为异常，求和即异常样本数
).reset_index()

# 3. 计算异常率（保留4位小数，处理可能的除零错误）
result['异常率'] = (result['异常样本数'] / result['样本总数']).round(4).fillna(0)

# 4. 展示结果
print("\n按region_id汇总的统计结果：")
print(result)

# 5. （可选）将结果保存为新的Excel文件
output_excel_path = "区域异常统计结果.xlsx"
result.to_excel(output_excel_path, index=False, engine='openpyxl')
print(f"\n统计结果已保存至：{output_excel_path}")
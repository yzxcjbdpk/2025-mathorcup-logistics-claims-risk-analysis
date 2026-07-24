# Project script: Semifinal processed file merge utility
# Input: cleaned semifinal attachment files
# Output: merged processed dataset for later modeling
# Note: data files are intentionally excluded from the public repository.

import os
import pandas as pd

# -------------------------- 配置参数 --------------------------
# 源文件夹路径（存放待处理的Excel文件）
SOURCE_FOLDER = r"填充后数据"
# 目标文件夹路径（存放处理后的Excel文件）
TARGET_FOLDER = r"填充后数据_2"
# 需要检查非空的列名（仅这些列空值会触发行删除）
CHECK_COLUMNS = [
    "delivery_waybill_count",
    "pickup_waybill_count",
    "town_id",
    "goods_type"
]
# 目标工作表名称
TARGET_SHEET = "填充后数据"

# -------------------------- 核心处理逻辑 --------------------------
def process_excel_files():
    # 确保目标文件夹存在，不存在则创建
    if not os.path.exists(TARGET_FOLDER):
        os.makedirs(TARGET_FOLDER)
        print(f"已创建目标文件夹：{TARGET_FOLDER}")

    # 遍历源文件夹中的所有文件
    for filename in os.listdir(SOURCE_FOLDER):
        # 只处理Excel文件（.xlsx/.xls）
        if filename.endswith((".xlsx", ".xls")):
            file_path = os.path.join(SOURCE_FOLDER, filename)
            try:
                # 读取指定工作表
                df = pd.read_excel(file_path, sheet_name=TARGET_SHEET)
                print(f"正在处理文件：{filename}，原始数据行数：{len(df)}")

                # 检查指定列是否都存在
                missing_cols = [col for col in CHECK_COLUMNS if col not in df.columns]
                if missing_cols:
                    print(f"文件 {filename} 的工作表 {TARGET_SHEET} 缺少列：{missing_cols}，跳过处理")
                    continue

                # 检查region_id列是否存在，不存在则提示（但不中断处理）
                if "region_id" not in df.columns:
                    print(f"警告：文件 {filename} 中未找到region_id列，将按原逻辑处理")
                else:
                    print(f"region_id列存在，处理后将保留该列所有数据")

                # 删除指定列中存在空值的行（仅删除CHECK_COLUMNS中空值的行，保留region_id列）
                df_cleaned = df.dropna(subset=CHECK_COLUMNS)
                deleted_rows = len(df) - len(df_cleaned)
                print(f"处理后数据行数：{len(df_cleaned)}，删除了 {deleted_rows} 行无效数据")

                # 验证region_id列是否保留（如果存在）
                if "region_id" in df_cleaned.columns:
                    print(f"验证：处理后数据中保留了region_id列，该列非空值数量：{df_cleaned['region_id'].notna().sum()}")

                # 保存处理后的数据到目标文件夹
                target_file_path = os.path.join(TARGET_FOLDER, filename)
                # 使用ExcelWriter确保只写入目标工作表（避免覆盖其他工作表）
                with pd.ExcelWriter(target_file_path, engine="openpyxl") as writer:
                    df_cleaned.to_excel(writer, sheet_name=TARGET_SHEET, index=False)

                print(f"处理完成，文件已保存至：{target_file_path}\n")

            except Exception as e:
                print(f"处理文件 {filename} 时出错：{str(e)}\n")

# -------------------------- 执行脚本 --------------------------
if __name__ == "__main__":
    print("开始处理Excel文件...\n")
    process_excel_files()
    print("所有文件处理完成！")
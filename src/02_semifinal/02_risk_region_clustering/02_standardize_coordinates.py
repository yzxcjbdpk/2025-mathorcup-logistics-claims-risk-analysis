# Project script: Coordinate standardization utility
# Input: raw longitude and latitude columns
# Output: normalized coordinates for clustering
# Note: data files are intentionally excluded from the public repository.

# 导入必要库
import pandas as pd
import numpy as np


def standardize_coordinates(df, lat_col='latitude', lon_col='longitude'):
    """
    经纬度标准化核心函数（Z-score标准化）

    参数说明：
    df: DataFrame - 输入的原始数据框（需包含经纬度列）
    lat_col: str - 纬度列名（默认：'latitude'，可根据实际列名修改）
    lon_col: str - 经度列名（默认：'longitude'，可根据实际列名修改）

    返回值：
    df_standardized: DataFrame - 新增标准化经纬度列的数据框
    lat_mean: float - 纬度均值（标准化参数）
    lat_std: float - 纬度标准差（标准化参数）
    lon_mean: float - 经度均值（标准化参数）
    lon_std: float - 经度标准差（标准化参数）
    """
    # 1. 复制原始数据，避免修改源数据
    df_standardized = df.copy()

    # 2. 检查经纬度列是否存在
    required_cols = [lat_col, lon_col]
    missing_cols = [col for col in required_cols if col not in df_standardized.columns]
    if missing_cols:
        raise ValueError(f"数据中缺少必要的经纬度列：{', '.join(missing_cols)}")

    # 3. 检查经纬度数据完整性（处理缺失值）
    lat_missing = df_standardized[lat_col].isnull().sum()
    lon_missing = df_standardized[lon_col].isnull().sum()
    if lat_missing > 0 or lon_missing > 0:
        print(f"警告：检测到缺失值 - 纬度缺失{lat_missing}个，经度缺失{lon_missing}个，已用均值填充")
        # 用均值填充缺失值（避免影响标准化结果）
        df_standardized[lat_col].fillna(df_standardized[lat_col].mean(), inplace=True)
        df_standardized[lon_col].fillna(df_standardized[lon_col].mean(), inplace=True)

    # 4. 计算标准化所需的统计参数
    lat_mean = df_standardized[lat_col].mean()
    lat_std = df_standardized[lat_col].std()
    lon_mean = df_standardized[lon_col].mean()
    lon_std = df_standardized[lon_col].std()

    # 5. 执行Z-score标准化（公式：(原始值 - 均值) / 标准差）
    # 处理极端情况：若所有值相同（标准差为0），标准化后设为0
    if lat_std != 0:
        df_standardized['standardized_latitude'] = (df_standardized[lat_col] - lat_mean) / lat_std
    else:
        df_standardized['standardized_latitude'] = 0.0

    if lon_std != 0:
        df_standardized['standardized_longitude'] = (df_standardized[lon_col] - lon_mean) / lon_std
    else:
        df_standardized['standardized_longitude'] = 0.0

    # 6. 保留6位小数，提升数据可读性
    df_standardized['standardized_latitude'] = df_standardized['standardized_latitude'].round(6)
    df_standardized['standardized_longitude'] = df_standardized['standardized_longitude'].round(6)

    return df_standardized, lat_mean, lat_std, lon_mean, lon_std


def main(input_file_path, output_file_path):
    """
    主程序：完整处理流程

    参数说明：
    input_file_path: str - 输入Excel文件路径（如：'C:/data/附件1_示例.xlsx'）
    output_file_path: str - 输出Excel文件路径（如：'C:/data/附件1_示例_含标准化经纬度.xlsx'）
    """
    try:
        # 1. 读取Excel文件
        print(f"1/3：正在读取输入文件 - {input_file_path}")
        df = pd.read_csv(input_file_path)
        print(f"成功读取：数据共{df.shape[0]}行，{df.shape[1]}列")

        # 2. 执行经纬度标准化
        print("\n2/3：正在执行经纬度标准化...")
        df_result, lat_mean, lat_std, lon_mean, lon_std = standardize_coordinates(df)

        # 3. 保存结果到新Excel文件
        print(f"\n3/3：正在保存结果到 - {output_file_path}")
        # index=False：不保存行索引；encoding='utf-8'：避免中文乱码
        df_result.to_csv(output_file_path, index=False, encoding='utf-8')

        # 4. 输出处理报告
        print("\n" + "=" * 50)
        print("处理完成！报告如下：")
        print(f"原始数据列数：{df.shape[1]}列")
        print(f"结果数据列数：{df_result.shape[1]}列（新增2列标准化经纬度）")
        print(f"新增列名：'standardized_latitude'（标准化纬度）、'standardized_longitude'（标准化经度）")
        print("\n标准化参数：")
        print(f"纬度 - 均值：{lat_mean:.6f}，标准差：{lat_std:.6f}")
        print(f"经度 - 均值：{lon_mean:.6f}，标准差：{lon_std:.6f}")
        print("=" * 50)

    except Exception as e:
        # 异常处理：捕获并提示错误信息
        print(f"\n处理失败！错误原因：{str(e)}")


# ------------------- 执行入口 -------------------
if __name__ == "__main__":
    # 请根据实际文件路径修改以下两行（Windows路径用反斜杠\\，Linux/Mac用正斜杠/）
    INPUT_FILE = "附件1.1.csv"  # 输入文件路径
    OUTPUT_FILE = "附件1_标准化后数据.csv"  # 输出文件路径

    # 调用主程序
    main(INPUT_FILE, OUTPUT_FILE)
# Project script: Abnormal rate descriptive statistics
# Input: clustered or POI-level claim flag data
# Output: descriptive summary for abnormal rates
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import warnings

warnings.filterwarnings('ignore')  # 忽略无关警告


def describe_region_risk_ratio(excel_path, sheet_name=0, output_path="统计结果.xlsx"):
    """
    对Excel中的region_risk_ratio列进行描述性统计

    参数:
    excel_path: str - Excel文件路径（如：data.xlsx）
    sheet_name: int/str - 工作表名称或索引，默认第一个工作表
    output_path: str - 统计结果保存路径，默认"统计结果.xlsx"
    """
    try:
        # 1. 读取Excel文件
        df = pd.read_excel(excel_path, sheet_name=sheet_name)

        # 检查目标列是否存在
        if 'region_risk_ratio' not in df.columns:
            raise ValueError(f"Excel中未找到'region_risk_ratio'列，现有列名：{df.columns.tolist()}")

        # 2. 数据清洗：提取目标列并处理空值
        risk_ratio = df['region_risk_ratio'].dropna()
        null_count = df['region_risk_ratio'].isnull().sum()

        # 3. 生成描述性统计
        stats = risk_ratio.describe()

        # 补充更多统计指标
        stats['偏度'] = risk_ratio.skew()  # 分布偏斜程度
        stats['峰度'] = risk_ratio.kurt()  # 分布陡峭程度
        stats['总和'] = risk_ratio.sum()  # 总和
        stats['空值数量'] = null_count  # 空值数量
        stats['有效数据量'] = len(risk_ratio)  # 有效数据量

        # 4. 打印结果
        print("=== region_risk_ratio 列描述性统计结果 ===")
        print(stats.round(4))  # 保留4位小数，更易读

        # 5. 保存结果到新Excel
        stats_df = pd.DataFrame(stats, columns=['统计值'])
        stats_df.to_excel(output_path, sheet_name='风险比率统计')
        print(f"\n统计结果已保存至：{output_path}")

        return stats

    except FileNotFoundError:
        print(f"错误：未找到文件 {excel_path}，请检查文件路径是否正确")
    except Exception as e:
        print(f"程序出错：{str(e)}")


# ===================== 主程序执行 =====================
if __name__ == "__main__":
    # 请修改这里的Excel文件路径！！！
    EXCEL_FILE_PATH = "结果表1.xlsx"  # 例如："data/风险数据.xlsx"

    # 调用函数执行统计
    describe_region_risk_ratio(EXCEL_FILE_PATH)

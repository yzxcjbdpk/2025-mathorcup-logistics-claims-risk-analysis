# Project script: POI distribution visualization
# Input: POI-level waybill statistics
# Output: scatter plot for POI distribution and risk review
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
import warnings

warnings.filterwarnings('ignore')


# -------------------------- 1. 数据读取与POI统计计算 --------------------------
def load_and_aggregate_poi(file_path):
    """读取运单数据，按POI_ID聚合统计总运单量、异常运单量"""
    # 读取Excel文件
    df = pd.read_excel(file_path, sheet_name='Sheet1')

    # 提取核心字段（若字段名不同，需在此处修改）
    required_cols = ['waybill_code', 'poi_id', 'claim_flag', 'latitude', 'longitude']
    df_core = df[required_cols].copy()

    # 数据清洗：过滤无效记录
    df_core = df_core.dropna(subset=['poi_id', 'claim_flag'])
    df_core['claim_flag'] = df_core['claim_flag'].astype(int)
    df_core = df_core[df_core['claim_flag'].isin([0, 1])]

    # 按POI_ID聚合统计
    poi_stats = df_core.groupby('poi_id').agg({
        'waybill_code': 'count',  # 总运单数量
        'claim_flag': 'sum',  # 异常运单数量
        'latitude': 'mean',  # POI平均纬度
        'longitude': 'mean'  # POI平均经度
    }).reset_index()

    # 重命名列名
    poi_stats.columns = ['POI编号', '总运单数量', '异常运单数量', 'POI平均纬度', 'POI平均经度']
    # 计算异常率
    poi_stats['异常率'] = (poi_stats['异常运单数量'] / poi_stats['总运单数量']).round(4)
    # 按总运单量降序排序
    poi_stats = poi_stats.sort_values('总运单数量', ascending=False).reset_index(drop=True)

    # 输出数据概览
    print(f"有效POI总数：{len(poi_stats)}")
    print(f"总运单数量：{poi_stats['总运单数量'].sum()}")
    print(f"总异常运单数量：{poi_stats['异常运单数量'].sum()}")
    print(f"整体异常率：{(poi_stats['异常运单数量'].sum() / poi_stats['总运单数量'].sum()):.4f}")

    return poi_stats


# -------------------------- 2. POI散点图绘制（黑体优化） --------------------------
def plot_poi_scatter(poi_stats, save_path='POI运单统计散点图_黑体版.png'):
    """绘制散点图，所有文字统一为黑体"""
    # 关键设置：全局字体改为黑体（覆盖默认字体）
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # SimHei为黑体，兼容不同环境
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

    # 创建画布
    fig, ax = plt.subplots(figsize=(12, 8))

    # 定义颜色映射（按异常率着色）
    max_rate = poi_stats['异常率'].max() if poi_stats['异常率'].max() > 0 else 0.1
    norm = colors.Normalize(vmin=0, vmax=max_rate)
    scatter = ax.scatter(
        x=poi_stats['总运单数量'],
        y=poi_stats['异常运单数量'],
        c=poi_stats['异常率'],
        cmap='RdYlBu_r',  # 红→黄→蓝反向配色（高异常率为红）
        s=80,
        alpha=0.7,
        edgecolors='black',
        linewidths=0.5
    )

    # 设置标题与坐标轴（明确指定字体为黑体，确保生效）
    ax.set_title(
        'POI运单统计散点图（横轴：总运单数量 | 纵轴：异常运单数量）',
        fontsize=14,
        fontweight='bold',
        fontfamily='SimHei',  # 强制黑体
        pad=20
    )
    ax.set_xlabel(
        '总运单数量',
        fontsize=12,
        fontweight='bold',
        fontfamily='SimHei'  # 强制黑体
    )
    ax.set_ylabel(
        '异常运单数量',
        fontsize=12,
        fontweight='bold',
        fontfamily='SimHei'  # 强制黑体
    )

    # 设置坐标轴刻度字体（确保刻度文字也是黑体）
    ax.tick_params(
        axis='both',
        labelsize=10,
        labelfontfamily='SimHei'  # 刻度文字黑体
    )

    # 添加网格线
    ax.grid(True, alpha=0.3, linestyle='--')

    # 设置颜色条（文字同样改为黑体）
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(
        'POI异常率',
        fontsize=11,
        fontweight='bold',
        fontfamily='SimHei'  # 颜色条标签黑体
    )
    cbar.ax.tick_params(
        labelsize=10,
        labelfontfamily='SimHei'  # 颜色条刻度黑体
    )

    # 调整布局并保存（高分辨率）
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n黑体版散点图已保存到：{save_path}")


# -------------------------- 3. POI统计Excel保存 --------------------------
def save_poi_excel(poi_stats, save_path='POI运单统计汇总表.xlsx'):
    """保存POI统计结果到Excel，包含高异常POI标记"""
    # 调整列顺序
    excel_cols = ['POI编号', '总运单数量', '异常运单数量', '异常率', 'POI平均纬度', 'POI平均经度']
    poi_excel = poi_stats[excel_cols].copy()

    # 标记高异常POI（可调整阈值）
    poi_excel['高异常POI标记'] = (poi_excel['异常率'] >= 0.05) | (poi_excel['异常运单数量'] >= 3)
    poi_excel['高异常POI标记'] = poi_excel['高异常POI标记'].map({True: '是', False: '否'})

    # 保存Excel并设置列宽
    with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
        poi_excel.to_excel(writer, sheet_name='POI运单统计', index=False)
        worksheet = writer.sheets['POI运单统计']
        # 设置列宽（适配中文内容）
        column_widths = [12, 12, 12, 10, 15, 15, 12]
        for i, width in enumerate(column_widths, 1):
            worksheet.column_dimensions[chr(64 + i)].width = width

    print(f"Excel统计表格已保存到：{save_path}")


# -------------------------- 主函数执行 --------------------------
if __name__ == "__main__":
    # 配置文件路径
    FILE_PATH = "附件1.xlsx"

    # 1. 数据处理与POI统计
    poi_stats = load_and_aggregate_poi(FILE_PATH)

    # 2. 绘制黑体版散点图
    plot_poi_scatter(poi_stats, save_path='POI运单统计散点图.png')

    # 3. 保存Excel
    save_poi_excel(poi_stats, save_path='POI运单统计汇总表.xlsx')
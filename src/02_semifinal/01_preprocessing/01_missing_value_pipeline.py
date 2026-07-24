# Project script: Semifinal missing value processing pipeline
# Input: semifinals attachment data with geographic and site fields
# Output: imputed intermediate data table
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from typing import Dict, List, Optional
import os
import glob


def mode_func(x):
    """众数计算工具函数（处理多众数/空值场景）"""
    mode_val = x.mode()
    return mode_val.iloc[0] if not mode_val.empty else np.nan


def get_fill_strategy(fill_col: str) -> List[str]:
    """根据字段类型返回默认填充策略优先级（移除global兜底）"""
    strategy_map = {
        # 站点统计字段：聚类区域→POI→站点ID（无全局兜底）
        'delivery_waybill_count': ['region', 'poi', 'site'],
        'pickup_waybill_count': ['region', 'poi', 'site'],
        # 地址字段：POI→聚类区域（无全局兜底）
        'town_id': ['poi', 'region'],
        # 商品类型字段：POI→town_id→产品+运输类型（无全局兜底）
        'goods_type': ['poi', 'town', 'product_transport']
    }
    return strategy_map.get(fill_col, [])  # 无默认策略，避免全局填充


def fill_missing_by_strategy(
        df: pd.DataFrame,
        fill_col: str,
        strategies: List[str],
        region_col: str = 'region_id'
) -> pd.DataFrame:
    """
    按优先级策略填充单个字段缺失值（无全局兜底）
    :param df: 原始数据（含region_id）
    :param fill_col: 待填充字段
    :param strategies: 填充策略列表（按优先级排序）
    :param region_col: 聚类区域字段名
    :return: 填充后的数据（保留region_id）
    """
    # 复制数据避免修改原表
    df_filled = df.copy()
    # 记录原始缺失位置（用于后续验证）
    missing_mask = df_filled[fill_col].isna()
    total_missing = missing_mask.sum()
    if total_missing == 0:
        print(f"{fill_col} 无缺失值，无需填充")
        return df_filled

    print(f"\n开始填充 {fill_col}（共{total_missing}个缺失值）")
    filled_count = 0

    with tqdm(total=len(strategies), desc="策略执行") as pbar:
        for strategy in strategies:
            # 筛选当前仍缺失的数据
            current_missing = df_filled[fill_col].isna()
            if not current_missing.any():
                pbar.update(len(strategies) - pbar.n)
                break

            try:
                # 策略1：按聚类区域（region_id）填充（局部最优）
                if strategy == 'region':
                    if region_col in df_filled.columns:
                        fill_val = df_filled.groupby(region_col)[fill_col].transform(
                            'median' if fill_col.endswith('_count') else mode_func
                        )
                        df_filled.loc[current_missing, fill_col] = fill_val[current_missing]

                # 策略2：按POI（地理兴趣点）填充（业务强关联）
                elif strategy == 'poi':
                    fill_val = df_filled.groupby('poi_id')[fill_col].transform(
                        'median' if fill_col.endswith('_count') else mode_func
                    )
                    df_filled.loc[current_missing, fill_col] = fill_val[current_missing]

                # 策略3：按站点ID填充（揽收/派送站点专属特征）
                elif strategy == 'site':
                    if fill_col == 'delivery_waybill_count':
                        group_col = 'delivery_site_id'
                    elif fill_col == 'pickup_waybill_count':
                        group_col = 'pickup_site_id'
                    else:
                        pbar.update(1)
                        continue
                    fill_val = df_filled.groupby(group_col)[fill_col].transform('median')
                    df_filled.loc[current_missing, fill_col] = fill_val[current_missing]

                # 策略4：按town_id填充（地址层级关联）
                elif strategy == 'town':
                    if 'town_id' in df_filled.columns and not df_filled['town_id'].isna().all():
                        fill_val = df_filled.groupby('town_id')[fill_col].transform(mode_func)
                        df_filled.loc[current_missing, fill_col] = fill_val[current_missing]

                # 策略5：按产品+运输类型填充（业务场景关联）
                elif strategy == 'product_transport':
                    if 'product_type' in df_filled.columns and 'transport_type' in df_filled.columns:
                        group_col = ['product_type', 'transport_type']
                        fill_val = df_filled.groupby(group_col)[fill_col].transform(mode_func)
                        df_filled.loc[current_missing, fill_col] = fill_val[current_missing]

                # 统计当前策略填充数量
                new_filled = current_missing.sum() - df_filled[fill_col].isna().sum()
                filled_count += new_filled
                print(f"  - 策略[{strategy}]：填充{new_filled}个缺失值")
                pbar.update(1)

            except Exception as e:
                print(f"  - 策略[{strategy}]执行失败：{str(e)}")
                pbar.update(1)
                continue

    # 添加填充标记字段（便于后续模型优化）
    fill_flag_col = f'{fill_col}_fill_flag'
    df_filled[fill_flag_col] = missing_mask.astype(int)
    remaining_missing = df_filled[fill_col].isna().sum()
    print(f"填充完成：累计填充{filled_count}个，剩余缺失{remaining_missing}个（无全局兜底）")
    return df_filled


def process_single_file(file_path: str, output_dir: str, fill_config: Dict, eps: float, min_samples: int):
    """
    处理单个文件的缺失值填充（保留region_id和所有原始列）
    :param file_path: 输入文件路径
    :param output_dir: 输出文件夹路径
    :param fill_config: 填充配置
    :param eps: DBSCAN聚类邻域半径
    :param min_samples: DBSCAN核心点最小样本数
    :return: 处理结果统计信息
    """
    try:
        # 获取文件名和扩展名
        file_name = os.path.basename(file_path)
        file_base, file_ext = os.path.splitext(file_name)
        output_file = os.path.join(output_dir, f"{file_base}_数据填充后.xlsx")

        print(f"\n{'=' * 60}")
        print(f"开始处理文件：{file_name}")
        print(f"{'=' * 60}")

        # 加载数据（保留所有列）
        if file_path.endswith('.xlsx'):
            df_original = pd.read_excel(file_path)
        elif file_path.endswith('.csv'):
            df_original = pd.read_csv(file_path, encoding='utf-8')
        else:
            raise ValueError(f"不支持的文件格式：{file_ext}")

        print(f"原始数据量：{len(df_original)}")
        print(f"原始数据列数：{len(df_original.columns)}，列名：{list(df_original.columns)}")
        print(f"\n填充前缺失值统计（仅目标字段）：")
        fill_cols = [col for col in fill_config.keys() if col in df_original.columns]
        for col in fill_cols:
            print(f"  - {col}：{df_original[col].isna().sum()}个")

        # 核心字段校验（聚类依赖字段）
        required_cols = ['latitude', 'longitude', 'poi_id']
        missing_required = [col for col in required_cols if col not in df_original.columns]
        if missing_required:
            raise ValueError(f"缺少必需字段（聚类依赖）：{', '.join(missing_required)}")

        # 剔除无效数据（仅按聚类必需字段过滤，保留所有原始列）
        df_clean = df_original.dropna(subset=required_cols).reset_index(drop=True)
        print(f"\n有效数据量（经纬度/POI非空）：{len(df_clean)}")
        print(f"有效数据列数：{len(df_clean.columns)}（与原始一致）")

        # 地理聚类（新增region_id字段，**保留不删除**）
        print("\n" + "=" * 50)
        print("2. 基于POI+经纬度的区域聚类")
        print("=" * 50)
        with tqdm(total=100, desc="聚类进度") as pbar:
            # 经纬度标准化
            coords = df_clean[['latitude', 'longitude']].values
            scaler = StandardScaler()
            coords_scaled = scaler.fit_transform(coords)
            pbar.update(30)

            # DBSCAN聚类
            dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean')
            region_ids = dbscan.fit_predict(coords_scaled)
            pbar.update(40)

            # 处理噪声点
            noise_mask = region_ids == -1
            if np.any(noise_mask):
                print(f"\n发现{noise_mask.sum()}个噪声点，正在分配到最近区域...")
                valid_regions = np.unique(region_ids[~noise_mask])
                if len(valid_regions) > 0:
                    region_centers = [coords_scaled[region_ids == r].mean(axis=0) for r in valid_regions]
                    # 遍历噪声点
                    for i, idx in enumerate(np.where(noise_mask)[0]):
                        distances = [np.linalg.norm(coords_scaled[idx] - center) for center in region_centers]
                        region_ids[idx] = valid_regions[np.argmin(distances)]
            pbar.update(30)

        # 为清洗后的数据添加region_id（核心修改：保留该字段）
        df_clean['region_id'] = region_ids
        total_regions = len(np.unique(region_ids))
        print(f"聚类完成：共划分 {total_regions} 个地理区域")

        # 保存填充前的完整数据（含region_id）
        df_before = df_clean.copy()
        print(f"\n填充前数据：已添加region_id字段，列数={len(df_before.columns)}")

        # 缺失值填充（仅处理目标字段，保留region_id和所有原始列）
        print("\n" + "=" * 50)
        print("3. 多策略缺失值填充（无全局兜底）")
        print("=" * 50)
        df_filled = df_clean.copy()
        for fill_col, custom_strategies in fill_config.items():
            if fill_col not in df_filled.columns:
                print(f"\n{fill_col} 字段不存在，跳过填充")
                continue
            strategies = custom_strategies if custom_strategies else get_fill_strategy(fill_col)
            print(f"\n【{fill_col}】填充策略（优先级）：{strategies}")
            df_filled = fill_missing_by_strategy(df_filled, fill_col, strategies)

        # 生成对比数据（核心修改：填充前/后都保留region_id）
        print("\n" + "=" * 50)
        print("4. 生成填充前后对比数据（保留region_id和所有列）")
        print("=" * 50)
        # 填充前数据：含原始列 + region_id
        # 填充后数据：含原始列 + region_id + 填充标记列
        print(f"填充前数据列数：{len(df_before.columns)}（原始列+region_id）")
        print(f"填充后数据列数：{len(df_filled.columns)}（原始列+region_id+填充标记列）")
        print(f"验证：region_id字段在填充前/后均存在 → "
              f"填充前：{'region_id' in df_before.columns}，填充后：{'region_id' in df_filled.columns}")

        # 生成缺失值统计对比表（仅目标字段）
        compare_stats = []
        for col in fill_cols:
            before_missing = df_before[col].isna().sum() if col in df_before.columns else 0
            after_missing = df_filled[col].isna().sum() if col in df_filled.columns else 0
            filled_num = before_missing - after_missing
            fill_rate = f"{filled_num / before_missing * 100:.2f}%" if before_missing > 0 else "100.00%"
            compare_stats.append({
                '字段名': col,
                '填充前缺失数': before_missing,
                '填充后缺失数': after_missing,
                '填充数量': filled_num,
                '填充率': fill_rate
            })
        df_stats = pd.DataFrame(compare_stats)

        # 保存结果（所有工作表均保留region_id）
        print("\n" + "=" * 50)
        print("5. 保存对比结果到Excel（保留region_id）")
        print("=" * 50)
        # 完整填充后数据：含region_id + 所有原始列 + 填充标记列
        df_output = df_filled.copy()

        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            df_before.to_excel(writer, sheet_name='填充前数据', index=False)  # 含region_id
            df_filled.to_excel(writer, sheet_name='填充后数据', index=False)    # 含region_id + 填充标记
            df_stats.to_excel(writer, sheet_name='缺失值统计对比', index=False)
            df_output.to_excel(writer, sheet_name='完整填充后数据', index=False)  # 含region_id

        print(f"\n文件处理完成：{output_file}")
        print(f" 验证：region_id已保留在所有输出工作表中")
        return {
            'file_name': file_name,
            'status': 'success',
            'original_rows': len(df_original),
            'original_cols': len(df_original.columns),
            'valid_rows': len(df_clean),
            'output_file': output_file,
            'stats': df_stats.to_dict('records'),
            'region_id_preserved': True  # 标记region_id已保留
        }

    except Exception as e:
        error_msg = f"处理文件 {file_path} 时出错：{str(e)}"
        print(f"\n{error_msg}")
        return {
            'file_name': os.path.basename(file_path),
            'status': 'failed',
            'error': error_msg,
            'region_id_preserved': False
        }


def main():
    # -------------------------- 核心配置 --------------------------
    INPUT_DIR = "原始数据"  # 修改为附件1所在目录
    OUTPUT_DIR = "填充后数据"  # 输出目录
    # DBSCAN聚类参数
    EPS = 0.01  # 邻域半径（可根据数据调整）
    MIN_SAMPLES = 4  # 核心点最小样本数（可根据数据调整）
    # 待填充字段及自定义策略（可根据附件1实际字段调整）
    FILL_CONFIG: Dict[str, Optional[List[str]]] = {
        'delivery_waybill_count': None,
        'pickup_waybill_count': None,
        'town_id': None,
        'goods_type': ['poi', 'town', 'product_transport']
    }

    # 创建输出文件夹（如果不存在）
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 获取文件夹内所有支持的文件
    supported_extensions = ['*.xlsx', '*.csv']
    file_paths = []
    for ext in supported_extensions:
        file_paths.extend(glob.glob(os.path.join(INPUT_DIR, ext)))

    if not file_paths:
        print(f"在输入文件夹 {INPUT_DIR} 中未找到任何Excel/CSV文件")
        return

    print(f"共找到 {len(file_paths)} 个文件待处理：")
    for i, file_path in enumerate(file_paths, 1):
        print(f"  {i}. {os.path.basename(file_path)}")

    # 批量处理文件
    results = []
    with tqdm(total=len(file_paths), desc="总体处理进度") as pbar:
        for file_path in file_paths:
            result = process_single_file(file_path, OUTPUT_DIR, FILL_CONFIG, EPS, MIN_SAMPLES)
            results.append(result)
            pbar.update(1)

    # 生成处理汇总报告
    print(f"\n{'=' * 60}")
    print("批量处理完成 - 汇总报告")
    print(f"{'=' * 60}")

    success_count = sum(1 for r in results if r['status'] == 'success')
    failed_count = sum(1 for r in results if r['status'] == 'failed')

    print(f"\n处理结果：")
    print(f"  成功：{success_count} 个文件")
    print(f"  失败：{failed_count} 个文件")

    if failed_count > 0:
        print(f"\n失败文件列表：")
        for r in results:
            if r['status'] == 'failed':
                print(f"  - {r['file_name']}: {r['error']}")

    if success_count > 0:
        print(f"\n成功文件详情：")
        for r in results:
            if r['status'] == 'success':
                print(f"  - {r['file_name']}：原始{r['original_rows']}行/{r['original_cols']}列 → 有效{r['valid_rows']}行")
                print(f"     region_id字段已保留在填充前/后数据中")

    print(f"\n所有处理结果已保存至：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
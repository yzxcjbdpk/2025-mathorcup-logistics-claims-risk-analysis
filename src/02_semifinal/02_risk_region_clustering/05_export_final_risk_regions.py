# Project script: Final semifinal Q1 risk region export
# Input: semifinal attachment data and POI coordinates
# Output: risk region result table and visualization artifacts
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import numpy as np
import torch
from typing import Tuple, List, Dict
import warnings
from tqdm import tqdm  # 进度条库

warnings.filterwarnings('ignore')


# ===================== 配置参数 =====================
class Config:
    # 数据路径（需替换为你的附件1路径）
    DATA_PATH = "附件1.1.csv"  # 实际使用时改为你的数据路径
    # 输出路径
    OUTPUT_PATH = "问题一_重点风险区域结果（无预处理）.xlsx"
    # 聚类参数（根据数据调整）
    EPS = 150  # 距离阈值（米）
    MIN_SAMPLES = 5  # 最小样本数
    RELATIVE_THRESHOLD = 1.5  # 异常率相对阈值（1.5倍整体异常率）
    # 设备配置（自动检测GPU）
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {DEVICE}")


# ===================== 数据加载函数（无预处理） =====================
def load_raw_data(data_path: str) -> pd.DataFrame:
    """
    直接加载原始数据，仅提取核心字段和必要类型转换（无任何清洗预处理）
    """
    # 加载原始数据（不做任何过滤）
    df = pd.read_csv(data_path)

    # 仅提取核心字段（不删除任何行/列）
    core_cols = [
        "waybill_code", "poi_id", "longitude", "latitude", "claim_flag"
    ]
    df = df[core_cols].copy()

    # 仅做必要类型转换（确保异常率可计算，不改变原始数据）
    df["claim_flag"] = pd.to_numeric(df["claim_flag"], errors="coerce").fillna(0).astype(int)
    # 经纬度转为数值类型（避免字符串格式影响计算）
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")

    # 计算整体异常率（忽略NaN值，不改变原始数据）
    global_abnormal_rate = df["claim_flag"].dropna().mean() * 100  # 百分比形式
    print(f"原始数据整体异常率: {global_abnormal_rate:.2f}%")
    print(f"原始数据总运单量: {len(df)}")
    Config.GLOBAL_ABNORMAL_RATE = global_abnormal_rate

    return df


# ===================== GPU加速距离计算（兼容低版本PyTorch） =====================
def haversine_distance_gpu(lat_lng: torch.Tensor) -> torch.Tensor:
    """
    GPU加速计算Haversine距离矩阵（单位：米）
    输入：lat_lng (N, 2) -> 第0列纬度，第1列经度（弧度制）
    输出：dist_matrix (N, N) -> 两两之间的距离矩阵
    """
    lat1, lon1 = lat_lng[:, 0].unsqueeze(1), lat_lng[:, 1].unsqueeze(1)
    lat2, lon2 = lat_lng[:, 0].unsqueeze(0), lat_lng[:, 1].unsqueeze(0)

    # Haversine公式（兼容NaN值：含NaN的位置计算结果为NaN）
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = torch.sin(dlat / 2) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin(dlon / 2) ** 2
    c = 2 * torch.arcsin(torch.sqrt(a))
    r = 6371000  # 地球半径（米）
    dist_matrix = c * r

    return dist_matrix


# ===================== GPU版DBSCAN实现（兼容低版本PyTorch） =====================
class DBSCAN_GPU:
    def __init__(self, eps: float, min_samples: int, device: torch.device):
        self.eps = eps
        self.min_samples = min_samples
        self.device = device
        self.labels_ = None  # 聚类标签（-1=孤立点）

    def _find_neighbors(self, dist_matrix: torch.Tensor, idx: int) -> torch.Tensor:
        """
        找到点idx的所有邻居（距离≤eps，排除NaN值）
        兼容低版本PyTorch：用 ~torch.isnan(dist) 替代 dist.notna()
        """
        dist = dist_matrix[idx]
        # 条件：距离≤eps + 不是NaN（~表示取反）
        valid_mask = (dist <= self.eps) & (~torch.isnan(dist))
        return torch.where(valid_mask)[0]

    def _expand_cluster(self, dist_matrix: torch.Tensor, idx: int, neighbors: torch.Tensor,
                        cluster_id: int, labels: torch.Tensor) -> None:
        """扩展聚类：将密度可达的点加入当前聚类"""
        labels[idx] = cluster_id
        queue = neighbors.tolist()

        while queue:
            q_idx = queue.pop(0)
            if labels[q_idx] == -1:
                labels[q_idx] = cluster_id
                q_neighbors = self._find_neighbors(dist_matrix, q_idx)
                if len(q_neighbors) >= self.min_samples:
                    queue.extend(q_neighbors.tolist())
            elif labels[q_idx] == 0:
                labels[q_idx] = cluster_id

    def fit(self, dist_matrix: torch.Tensor) -> None:
        """
        拟合DBSCAN聚类（兼容含NaN的距离矩阵）
        输入：dist_matrix (N, N) -> GPU上的距离矩阵
        """
        n_samples = dist_matrix.shape[0]
        self.labels_ = torch.zeros(n_samples, dtype=torch.int32, device=self.device)  # 0=未分类，-1=孤立点
        cluster_id = 1

        for idx in range(n_samples):
            if self.labels_[idx] != 0:
                continue  # 已分类或孤立点，跳过

            # 找到当前点的邻居（排除NaN距离）
            neighbors = self._find_neighbors(dist_matrix, idx)

            # 判断是否为核心点
            if len(neighbors) < self.min_samples:
                self.labels_[idx] = -1  # 标记为孤立点
            else:
                # 扩展聚类
                self._expand_cluster(dist_matrix, idx, neighbors, cluster_id, self.labels_)
                cluster_id += 1


# ===================== 按POI分组聚类 =====================
def cluster_by_poi(df: pd.DataFrame) -> pd.DataFrame:
    """
    按POI分组，对每个组执行GPU版DBSCAN聚类（无数据预处理，直接用原始数据）
    返回：包含聚类结果的完整数据框
    """
    # 初始化全局聚类ID（确保唯一）
    global_cluster_id = 0
    result_list = []

    # 按POI分组处理（包含POI为空的组）
    poi_groups = df.groupby("poi_id", dropna=False)
    total_groups = len(poi_groups)
    print(f"共需处理 {total_groups} 个POI组")

    # 添加进度条
    with tqdm(total=total_groups, desc="POI分组聚类进度") as pbar:
        for poi_id, group in poi_groups:
            group_size = len(group)
            pbar.set_postfix({"当前POI": poi_id, "组内运单量": group_size})

            # 即使组内运单量少，也保留（无预处理，不过滤）
            if group_size < Config.MIN_SAMPLES:
                group["cluster_id"] = -1
                group["poi_id_cluster"] = poi_id if pd.notna(poi_id) else "缺失"
                result_list.append(group)
                pbar.update(1)
                continue

            # 1. 转换经纬度为弧度制（兼容低版本PyTorch：用numpy转弧度后再转tensor）
            lat_np = np.radians(group["latitude"].values)  # numpy角度转弧度（兼容所有版本）
            lon_np = np.radians(group["longitude"].values)
            lat = torch.tensor(lat_np, dtype=torch.float32, device=Config.DEVICE)
            lon = torch.tensor(lon_np, dtype=torch.float32, device=Config.DEVICE)
            lat_lng = torch.stack([lat, lon], dim=1)  # (N, 2)：纬度弧度、经度弧度

            # 2. GPU计算距离矩阵（含NaN时自动处理）
            dist_matrix = haversine_distance_gpu(lat_lng)

            # 3. GPU版DBSCAN聚类
            dbscan = DBSCAN_GPU(
                eps=Config.EPS,
                min_samples=Config.MIN_SAMPLES,
                device=Config.DEVICE
            )
            dbscan.fit(dist_matrix)
            cluster_labels = dbscan.labels_.cpu().numpy()  # 转回CPU

            # 4. 分配全局唯一聚类ID（避免不同POI组的聚类ID冲突）
            global_labels = np.where(
                cluster_labels >= 1,
                cluster_labels + global_cluster_id - 1,  # 偏移全局ID
                -1
            )
            # 更新全局聚类ID（只统计有效聚类）
            max_local_cluster = cluster_labels.max()
            if max_local_cluster >= 1:
                global_cluster_id += max_local_cluster

            # 5. 保存该组聚类结果
            group["cluster_id"] = global_labels
            group["poi_id_cluster"] = poi_id if pd.notna(poi_id) else "缺失"
            result_list.append(group)
            pbar.update(1)

    # 合并所有组结果
    df_clustered = pd.concat(result_list, ignore_index=True)
    print(f"聚类完成，共生成 {global_cluster_id} 个有效聚类（不含孤立点）")
    return df_clustered


# ===================== 风险区域识别 =====================
def identify_risk_regions(df_clustered: pd.DataFrame) -> pd.DataFrame:
    """
    计算每个聚类的异常率，识别重点风险区域（基于原始数据，无预处理）
    """
    # 1. 按聚类ID分组统计（忽略NaN值）
    cluster_stats = df_clustered.groupby("cluster_id").agg({
        "waybill_code": "count",  # 总运单量（含原始数据所有记录）
        "claim_flag": "sum",  # 异常运单量（claim_flag=1的记录数）
        "latitude": lambda x: x.dropna().mean(),  # 聚类中心纬度（忽略NaN）
        "longitude": lambda x: x.dropna().mean(),  # 聚类中心经度（忽略NaN）
        "poi_id_cluster": lambda x: ";".join(map(str, x.unique()))  # 关联的POI
    }).rename(
        columns={
            "waybill_code": "总运单量",
            "claim_flag": "异常运单量",
            "latitude": "聚类中心纬度",
            "longitude": "聚类中心经度",
            "poi_id_cluster": "关联POI"
        }
    ).reset_index()

    # 2. 计算异常率（百分比，保留2位小数，避免除零错误）
    cluster_stats["异常率(%)"] = np.where(
        cluster_stats["总运单量"] > 0,
        (cluster_stats["异常运单量"] / cluster_stats["总运单量"] * 100).round(2),
        0.00
    )

    # 3. 判定重点风险区域
    risk_threshold = Config.RELATIVE_THRESHOLD * Config.GLOBAL_ABNORMAL_RATE
    cluster_stats["风险识别结果"] = np.where(
        (cluster_stats["总运单量"] >= Config.MIN_SAMPLES) &
        (cluster_stats["异常率(%)"] >= risk_threshold),
        "重点风险区域",
        "非重点风险区域"
    )

    # 4. 处理孤立点（cluster_id=-1）
    cluster_stats.loc[cluster_stats["cluster_id"] == -1, "风险识别结果"] = "非重点风险区域（孤立点）"
    cluster_stats.loc[cluster_stats["cluster_id"] == -1, "关联POI"] = "孤立点（无聚类）"

    # 5. 格式化输出列顺序
    output_cols = [
        "cluster_id", "关联POI", "聚类中心经度", "聚类中心纬度",
        "总运单量", "异常运单量", "异常率(%)", "风险识别结果"
    ]
    result_table1 = cluster_stats[output_cols].copy()
    result_table1.rename(columns={"cluster_id": "聚类ID"}, inplace=True)

    # 填充聚类中心的NaN值（无有效经纬度时显示为"-"）
    result_table1["聚类中心经度"] = result_table1["聚类中心经度"].fillna("-")
    result_table1["聚类中心纬度"] = result_table1["聚类中心纬度"].fillna("-")

    return result_table1


# ===================== 主流程 =====================
def main():
    # 1. 加载原始数据（无任何预处理）
    df = load_raw_data(Config.DATA_PATH)
    print(f"加载完成，原始运单量：{len(df)}")

    # 2. 按POI分组GPU聚类（带进度条）
    df_clustered = cluster_by_poi(df)

    # 3. 风险区域识别
    result_table1 = identify_risk_regions(df_clustered)

    # 4. 保存结果到Excel
    result_table1.to_excel(Config.OUTPUT_PATH, index=False, sheet_name="重点风险区域结果")
    print(f"结果已保存到：{Config.OUTPUT_PATH}")

    # 打印结果预览
    print("\n结果预览（前10行）：")
    print(result_table1.head(10))

    # 统计重点风险区域数量
    risk_count = (result_table1["风险识别结果"] == "重点风险区域").sum()
    print(f"\n共识别出 {risk_count} 个重点风险区域")


if __name__ == "__main__":
    main()
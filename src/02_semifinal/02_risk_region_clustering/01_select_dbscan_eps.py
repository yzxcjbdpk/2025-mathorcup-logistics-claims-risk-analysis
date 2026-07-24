# Project script: DBSCAN k-distance analysis for eps selection
# Input: standardized POI coordinate data
# Output: k-distance curve used to choose clustering radius
# Note: data files are intentionally excluded from the public repository.

# 最终稳定版：CSV经纬度→DBSCAN ε确定（解决OpenMP冲突+8GB GPU适配）
import os

# 第一步：优先解决OpenMP冲突（必须放在所有导入前！）
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 允许重复OpenMP库，避免初始化错误
os.environ["OMP_NUM_THREADS"] = "1"  # 限制OpenMP线程数，减少冲突

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.signal import argrelextrema
import warnings

warnings.filterwarnings("ignore")


# ------------------------------------------------------------------------------
# 1. GPU显存优化（8GB GPU专用）
# ------------------------------------------------------------------------------
def init_cuda_optimization():
    """初始化GPU显存，减少碎片和占用"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # 启用可扩展内存段，官方推荐解决OOM
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        # 清空初始缓存
        torch.cuda.empty_cache()
        # 打印GPU信息，确认适配
        gpu_prop = torch.cuda.get_device_properties(0)
        print(f"✅ GPU信息：{gpu_prop.name}（显存：{gpu_prop.total_memory / 1024 ** 3:.2f} GB）")
    return device


# ------------------------------------------------------------------------------
# 2. 轻量CSV加载（仅保留经纬度，省内存）
# ------------------------------------------------------------------------------
def load_clean_csv_latlon(file_path, lon_col="longitude", lat_col="latitude", sep=","):
    """只加载经纬度列，用float32存储，减少内存消耗"""
    # 读取编码适配（utf-8/gbk）+ 仅保留目标列
    try:
        df = pd.read_csv(
            file_path,
            sep=sep,
            encoding="utf-8",
            usecols=[lon_col, lat_col],  # 关键：不加载无关列
            dtype=np.float32  # 用float32替代float64，省50%内存
        )
    except UnicodeDecodeError:
        df = pd.read_csv(
            file_path,
            sep=sep,
            encoding="gbk",
            usecols=[lon_col, lat_col],
            dtype=np.float32
        )
    print(f"原始CSV数据量：{len(df)} 条")

    # 校验列名
    missing_cols = [col for col in [lon_col, lat_col] if col not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV缺少列：{missing_cols}！请修改 lon_col/lat_col 参数")

    # 清洗异常值（用numpy直接处理，比pandas更快）
    lon = df[lon_col].to_numpy()
    lat = df[lat_col].to_numpy()
    valid_mask = (
            ~(np.isnan(lon) | np.isnan(lat)) &  # 排除空值
            (lon >= -180) & (lon <= 180) &  # 经度范围
            (lat >= -90) & (lat <= 90)  # 纬度范围
    )
    lon_valid = lon[valid_mask]
    lat_valid = lat[valid_mask]

    # 转换为弧度（GPU计算Haversine必需）
    lon_rad = torch.tensor(np.radians(lon_valid), dtype=torch.float32)
    lat_rad = torch.tensor(np.radians(lat_valid), dtype=torch.float32)
    data = torch.stack([lon_rad, lat_rad], dim=1)

    print(f"清洗后有效数据量：{len(data)} 条")
    return data


# ------------------------------------------------------------------------------
# 3. 8GB GPU小分块计算k-距离（实时释放内存）
# ------------------------------------------------------------------------------
def haversine_dist_gpu(x_block, full_data):
    """精简Haversine距离计算，减少中间变量"""
    lon1, lat1 = x_block[:, 0].unsqueeze(1), x_block[:, 1].unsqueeze(1)
    lon2, lat2 = full_data[:, 0].unsqueeze(0), full_data[:, 1].unsqueeze(0)

    # 合并计算步骤，避免生成过多临时张量
    delta_lon = lon2 - lon1
    delta_lat = lat2 - lat1
    a = torch.sin(delta_lat / 2) ** 2 + torch.cos(lat1) * torch.cos(lat2) * torch.sin(delta_lon / 2) ** 2
    return 6371.0 * 2 * torch.arcsin(torch.sqrt(a))  # 地球半径6371km，直接返回km


def compute_k_distance(data, k=6, block_size=800):
    """小分块+实时释放，8GB GPU稳定运行"""
    n_samples = data.shape[0]
    k_dist = torch.zeros(n_samples, device=data.device, dtype=torch.float32)

    for i in tqdm(range(0, n_samples, block_size), desc="GPU计算k-距离"):
        end_idx = min(i + block_size, n_samples)
        x_block = data[i:end_idx]

        # 禁用梯度+计算后立即释放
        with torch.no_grad():  # 关键：节省梯度占用的显存
            dist_block = haversine_dist_gpu(x_block, data)
            dist_sorted, _ = torch.sort(dist_block, dim=1)
            k_dist[i:end_idx] = dist_sorted[:, k]  # 取第k个近邻（排除自身）

        # 强制释放当前分块的中间变量
        del dist_block, dist_sorted
        torch.cuda.empty_cache()  # 清空GPU缓存，避免累积

    return k_dist.cpu().numpy()


# ------------------------------------------------------------------------------
# 4. 拐点识别与可视化（轻量绘图，不占内存）
# ------------------------------------------------------------------------------
def find_optimal_eps(k_dist, save_path="-latlon_k_distance_plot.png"):
    """自动找拐点，推荐最优ε，轻量绘图"""
    # 降序排列k-距离
    k_dist_sorted = np.sort(k_dist)[::-1]
    # 计算斜率找拐点（一阶差分）
    slope = np.diff(k_dist_sorted)
    peak_indices = argrelextrema(slope, np.greater)[0]  # 斜率极大值即拐点

    # 确定推荐ε（取前3个拐点平均，避免异常）
    if len(peak_indices) >= 3:
        recommended_eps = np.mean(k_dist_sorted[peak_indices[:3]])
    elif len(peak_indices) > 0:
        recommended_eps = np.mean(k_dist_sorted[peak_indices])
    else:
        recommended_eps = np.percentile(k_dist_sorted, 10)  # 无拐点时保守推荐

    # 轻量绘图（低dpi+及时关闭）
    plt.figure(figsize=(12, 6), dpi=150)  # dpi=150，比300省一半内存
    plt.plot(range(len(k_dist_sorted)), k_dist_sorted, color="#2F4F4F", linewidth=1.0)
    # 标注拐点
    if len(peak_indices) > 0:
        plt.scatter(peak_indices, k_dist_sorted[peak_indices], color="#DC143C", s=30, label="拐点")
    # 标注推荐ε
    plt.axhline(
        y=recommended_eps,
        color="#008080",
        linestyle="--",
        linewidth=2.0,
        label=f"推荐ε = {recommended_eps:.3f} km"
    )

    # 图表基础信息
    plt.xlabel("样本序号（按k-距离降序）", fontsize=10)
    plt.ylabel(f"k-距离（km，k={k}）", fontsize=10)
    plt.title(f"DBSCAN邻域半径ε选择图（有效样本：{len(k_dist_sorted)}）", fontsize=12)
    plt.legend(fontsize=9)
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()  # 避免标签截断
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()  # 及时关闭，释放绘图内存

    print(f"\n✅ k-距离图已保存至：{save_path}")
    print(f"✅ 推荐DBSCAN邻域半径ε = {recommended_eps:.3f} km")
    return recommended_eps


# ------------------------------------------------------------------------------
# 5. 主执行流程（稳定版，直接运行）
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    # -------------------------- 需修改的参数（仅3处） --------------------------
    CSV_PATH = "附件1.1.csv"  # 替换为你的CSV文件路径（如"D:/data.csv"）
    LON_COL = "longitude"  # 替换为CSV中的经度列名（如"经度"）
    LAT_COL = "latitude"  # 替换为CSV中的纬度列名（如"纬度"）
    # -------------------------- 无需修改的参数（8GB GPU适配） --------------------------
    k = 6  # MinPts（经纬度推荐值，不变）
    BLOCK_SIZE = 800  # 8GB GPU稳定分块，OOM则改600
    CSV_SEP = ","  # CSV分隔符（逗号，制表符改"\t"）
    # ------------------------------------------------------------------------------

    # 初始化（先解决OpenMP，再优化GPU）
    print("=" * 60)
    print("🔧 初始化环境（解决OpenMP冲突+GPU优化）...")
    device = init_cuda_optimization()
    print(f"当前计算设备：{device}")
    if device.type == "cpu":
        print("⚠️  未检测到GPU，建议将BLOCK_SIZE改为500，运行时间约10-15分钟")
    print("=" * 60)

    # 加载数据
    print("\n1. 加载并清洗CSV经纬度数据...")
    data = load_clean_csv_latlon(
        file_path=CSV_PATH,
        lon_col=LON_COL,
        lat_col=LAT_COL,
        sep=CSV_SEP
    )
    data = data.to(device)
    torch.cuda.empty_cache()  # 加载后清空缓存

    # 计算k-距离
    print("\n2. 计算k-距离（分块大小：{}）...".format(BLOCK_SIZE))
    k_dist_values = compute_k_distance(
        data=data,
        k=k,
        block_size=BLOCK_SIZE
    )
    torch.cuda.empty_cache()  # 计算后释放显存

    # 确定最优ε
    print("\n3. 分析k-距离图，推荐最优ε...")
    optimal_eps = find_optimal_eps(k_dist_values)

    # 输出最终结果
    print("\n" + "=" * 60)
    print("📊 最终结果（DBSCAN邻域半径ε）")
    print("-" * 60)
    print(f"推荐ε值（邻域半径）：{optimal_eps:.3f} km")
    print(f"推荐MinPts（最小邻域点数）：{k}")
    print(f"距离度量：Haversine距离（适配经纬度，单位：km）")
    print("-" * 60)
    print("💡 微调建议：")
    print("   - 数据密集（如城市内）：ε可±0.1km调整")
    print("   - 数据稀疏（如跨区域）：ε可±0.3km调整")
    print("   - 仍OOM：将BLOCK_SIZE降至600（8GB GPU）或500（CPU）")
    print("=" * 60)
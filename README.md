# MathorCup Logistics Claims Analysis

本项目整理自 2025 年 MathorCup 数学应用挑战赛大数据赛道 B，围绕物流理赔场景中的异常识别、风险区域分析与赔付预测展开。仓库保留了可公开展示的赛题材料、核心建模脚本、部分可视化结果和小型结果表，适合作为课程/竞赛项目作品集。

## Project Highlights

- 面向物流理赔数据，完成异常运单识别、保障服务推荐和赔付金额预测等任务。
- 使用 Random Forest、XGBoost、LightGBM、SMOTE/ADASYN 等方法进行分类与回归建模。
- 结合 DBSCAN、POI 聚类、经纬度标准化和风险阈值分析，识别高风险区域。
- 输出 ROC 曲线、混淆矩阵、特征重要性、风险区域散点图等结果图。

## Repository Structure

```text
.
├── docs/
│   ├── problem/              # 可公开的赛题 PDF
│   └── privacy/              # 发布边界与隐私复查说明
├── src/
│   ├── 01_preliminary/       # 初赛脚本：分类、回归、推荐与可视化
│   └── 02_semifinal/         # 复赛脚本：预处理、聚类、建模与阈值分析
├── results/
│   ├── figures/              # 部分可公开结果图
│   └── tables/               # 小型提交结果表
├── data/                     # 本地数据放置说明，实际数据不上传
├── requirements.txt
└── .gitignore
```

## Environment

建议使用 Python 3.10+。

```bash
pip install -r requirements.txt
```

脚本主要依赖 `pandas`、`numpy`、`scikit-learn`、`matplotlib`、`xgboost`、`lightgbm`、`imbalanced-learn`、`scipy`、`torch`、`geopy` 和 `tqdm`。

Python 脚本已删重并按比赛阶段、任务目标和核心方法重新命名。当前公开版保留 28 个代表性脚本，导航说明见 [src/README.md](src/README.md)。

## Data

完整竞赛附件、原始数据、中间处理数据和模型文件未纳入仓库，原因包括：

- 文件体积较大，不适合直接放入 Git 仓库；
- 竞赛数据和第三方材料存在发布边界；
- 避免误上传个人信息、队伍信息或本机路径。

如需复现实验，请将官方附件放入 `data/raw/`，并根据脚本中的读取路径调整为本地路径。更多说明见 [data/README.md](data/README.md)。

## Publication Notes

本公开版刻意排除了以下内容：

- 个人论文终稿、队伍编号、承诺书、签名或身份信息；
- 外部参考包/购买资料/他人代码包；
- 大型 Excel/CSV 附件、训练好的 `.pkl` 模型和 IDE 缓存；
- 含有本机绝对路径或疑似隐私字段的测试目录。

详细复查记录见 [docs/privacy/publication_checklist.md](docs/privacy/publication_checklist.md)。

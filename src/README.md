# Python Script Guide

本目录是公开版的最终 Python 源码区。原始过程稿中有大量同题重复试验脚本，本次整理后只保留 28 个代表性脚本：每个任务保留最终主线脚本，并保留少量用于方法比较的模型版本。

## Cleanup Strategy

- 删除同一任务下的连续调参稿、早期试验稿和功能重复脚本。
- 保留能体现完整建模链路的脚本：数据清洗、特征工程、模型训练、预测导出、可视化检查。
- 保留具有方法对比价值的脚本：Random Forest、LightGBM、XGBoost、SMOTE/BorderlineSMOTE、DBSCAN。
- 每个保留脚本顶部都补充了用途、输入、输出和公开数据说明。

## Directory Map

```text
src/
├── 01_preliminary/
│   ├── 01_label_classification/       # 初赛问题一：理赔标签分类
│   ├── 02_payout_regression/          # 初赛问题二：实际赔付金额预测
│   ├── 03_service_recommendation/     # 初赛问题三：保障服务推荐
│   └── 04_visual_checks/              # 表格整理与探索性图表
└── 02_semifinal/
    ├── 01_preprocessing/              # 复赛数据清洗与缺失值处理
    ├── 02_risk_region_clustering/     # 复赛问题一：POI 聚类与风险区域识别
    ├── 03_abnormal_waybill_modeling/  # 复赛问题二：异常运单推荐模型
    └── 04_feature_threshold_analysis/ # 特征统计与阈值分析
```

## Recommended Entry Points

初赛问题一：

- `01_preliminary/01_label_classification/01_random_forest_final.py`
- `01_preliminary/01_label_classification/02_lightgbm_comparison.py`
- `01_preliminary/01_label_classification/03_xgboost_comparison.py`

初赛问题二：

- `01_preliminary/02_payout_regression/01_random_forest_best.py`
- `01_preliminary/02_payout_regression/02_lightgbm_best.py`
- `01_preliminary/02_payout_regression/03_xgboost_best.py`
- `01_preliminary/02_payout_regression/04_prediction_export.py`

复赛问题一：

- `02_semifinal/01_preprocessing/01_missing_value_pipeline.py`
- `02_semifinal/02_risk_region_clustering/01_select_dbscan_eps.py`
- `02_semifinal/02_risk_region_clustering/05_export_final_risk_regions.py`

复赛问题二：

- `02_semifinal/03_abnormal_waybill_modeling/01_random_forest_final.py`
- `02_semifinal/03_abnormal_waybill_modeling/04_lightgbm_smote.py`
- `02_semifinal/03_abnormal_waybill_modeling/05_xgboost_borderline_smote_final.py`

## Notes

- 本次整理没有重写模型逻辑，主要是删重、重命名、补充说明注释和更新项目导航。
- 原始数据、训练模型和大体量中间文件不在仓库中，运行前请根据 `data/README.md` 放置数据并调整脚本路径。
- 被移出公开仓库的重复过程稿备份在项目目录旁边的 `MathorCup大数据_Python重复稿_勿上传/`，不要上传。


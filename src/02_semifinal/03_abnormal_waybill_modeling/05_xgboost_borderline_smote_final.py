# Project script: XGBoost classifier with BorderlineSMOTE final variant
# Input: processed semifinal training and prediction datasets
# Output: XGBoost abnormal waybill recommendation result table
# Note: data files are intentionally excluded from the public repository.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, auc
)
from imblearn.over_sampling import BorderlineSMOTE
import xgboost as xgb
import warnings
from datetime import datetime

plt.rcParams['font.sans-serif'] = ['SimSun', 'DejaVu Sans', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号
plt.rcParams['font.family'] = 'serif'       # 设置字体族为衬线字体
plt.rcParams['font.size'] = 10              # 设置默认字体大小
warnings.filterwarnings('ignore')

# 超参数集中管理
PARAMS = {
    'borderline_smote': {
        'k_neighbors': 5,
        'm_neighbors': 10,
        'kind': 'borderline-1',
        'random_state': 42,
        'n_jobs': -1,
        'sampling_strategy': 0.3
    },
    'xgb': {
        'n_estimators': 400,
        'max_depth': 7,
        'min_child_weight': 5,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0.1,
        'reg_alpha': 0.1,
        'reg_lambda': 1,
        'scale_pos_weight': 1,
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'random_state': 42,
        'n_jobs': -1
    },
    'train_test_split': {
        'test_size': 0.2,
        'random_state': 42
    },
    'top_k': 300,
    'abnormal_threshold': 0.5  # 识别异常运单的概率阈值
}


# -------------------------- 1. 数据加载与预处理 --------------------------
def load_and_preprocess_data(train_path, test_path):
    """加载并预处理训练集和测试集"""
    try:
        train_df = pd.read_excel(train_path)
        test_df = pd.read_excel(test_path)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"文件路径错误：{e}")
    except Exception as e:
        raise RuntimeError(f"文件加载失败：{e}")

    # 保存测试集的运单编码（waybill_code），兼容poi_id字段名
    if 'waybill_code' in test_df.columns:
        test_waybill_codes = test_df['waybill_code'].values
    elif 'poi_id' in test_df.columns:
        test_waybill_codes = test_df['poi_id'].values
        print("警告：未找到waybill_code字段，使用poi_id替代")
    else:
        raise ValueError("测试集缺少waybill_code或poi_id字段")

    # 定义特征列
    feature_cols = [
        'insured_value', 'product_type', 'transport_type', 'resend_flag',
        'private_waybill_flag', 'protect_flag', 'insurance_flag', 'damage_flag',
        'photo_flag', 'latitude', 'longitude', 'town_id', 'goods_type',
        'delivery_waybill_count'
    ]

    # 检查必要列
    required_train_cols = feature_cols + ['claim_flag']
    if 'waybill_code' in train_df.columns:
        required_train_cols.append('waybill_code')
    elif 'poi_id' in train_df.columns:
        required_train_cols.append('poi_id')

    required_test_cols = feature_cols.copy()
    if 'waybill_code' in test_df.columns:
        required_test_cols.append('waybill_code')
    elif 'poi_id' in test_df.columns:
        required_test_cols.append('poi_id')

    for col in required_train_cols:
        if col not in train_df.columns:
            raise ValueError(f"训练集缺少列：{col}")
    for col in required_test_cols:
        if col not in test_df.columns:
            raise ValueError(f"测试集缺少列：{col}")

    # 分离特征和标签
    X_train = train_df[feature_cols].copy()
    y_train = train_df['claim_flag'].copy()
    X_test = test_df[feature_cols].copy()

    # 处理缺失值
    for col in X_train.columns:
        if X_train[col].dtype == 'object':
            mode_val = X_train[col].mode()[0]
            X_train[col].fillna(mode_val, inplace=True)
            X_test[col].fillna(mode_val, inplace=True)
        else:
            X_train[col].fillna(0, inplace=True)
            X_test[col].fillna(0, inplace=True)

    # 分类特征编码
    cat_cols = ['product_type', 'transport_type', 'resend_flag', 'private_waybill_flag',
                'protect_flag', 'insurance_flag', 'damage_flag', 'photo_flag',
                'town_id', 'goods_type']
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        le.fit(X_train[col])
        X_train[col] = le.transform(X_train[col])
        X_test[col] = X_test[col].apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
        le_dict[col] = le

    # 数值特征标准化
    num_cols = ['insured_value', 'latitude', 'longitude', 'delivery_waybill_count']
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    # 打印类别分布
    print("=" * 50)
    print("原始训练集类别分布")
    print("=" * 50)
    print(f"正常运单（0）数量：{len(y_train[y_train == 0])}，占比：{len(y_train[y_train == 0]) / len(y_train):.4f}")
    print(f"异常运单（1）数量：{len(y_train[y_train == 1])}，占比：{len(y_train[y_train == 1]) / len(y_train):.4f}")

    # 空值检查
    print(f"\n训练集空值总数：{X_train.isnull().sum().sum()}")
    print(f"测试集空值总数：{X_test.isnull().sum().sum()}")

    return X_train, y_train, X_test, test_waybill_codes, le_dict, scaler


# -------------------------- 2. 可视化函数 --------------------------
def plot_feature_importance(model, feature_names, top_n=10):
    """绘制特征重要性图"""
    # 获取特征重要性
    importance = model.feature_importances_
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False).head(top_n)

    # 创建图形
    plt.figure(figsize=(12, 8))
    sns.barplot(x='importance', y='feature', data=feature_importance, palette='viridis')
    plt.title(f'XGBoost特征重要性（前{top_n}）', fontsize=14, fontweight='bold')
    plt.xlabel('重要性得分', fontsize=12)
    plt.ylabel('特征名称', fontsize=12)
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('特征重要性.png', dpi=300, bbox_inches='tight')
    plt.close()

    return feature_importance


def plot_roc_curve(y_true, y_prob, model_name='XGBoost'):
    """绘制ROC曲线"""
    # 计算ROC曲线
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    # 创建图形
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC曲线 (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='随机猜测')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假阳性率 (FPR)', fontsize=12)
    plt.ylabel('真阳性率 (TPR)', fontsize=12)
    plt.title(f'{model_name} ROC曲线', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('ROC曲线.png', dpi=300, bbox_inches='tight')
    plt.close()

    return fpr, tpr, roc_auc


def plot_confusion_matrix(cm, labels=['正常运单', '异常运单']):
    """绘制混淆矩阵热力图"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title('混淆矩阵', fontsize=14, fontweight='bold')
    plt.xlabel('预测标签', fontsize=12)
    plt.ylabel('真实标签', fontsize=12)
    plt.tight_layout()
    plt.savefig('混淆矩阵.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_precision_recall_curve(y_true, y_prob):
    """绘制精确率-召回率曲线"""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)

    plt.figure(figsize=(10, 8))
    plt.plot(recall, precision, color='purple', lw=2,
             label=f'PR曲线 (AUC = {pr_auc:.4f})')
    plt.xlabel('召回率 (Recall)', fontsize=12)
    plt.ylabel('精确率 (Precision)', fontsize=12)
    plt.title('精确率-召回率曲线', fontsize=14, fontweight='bold')
    plt.legend(loc="lower left", fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('精确率召回率曲线.png', dpi=300, bbox_inches='tight')
    plt.close()

    return precision, recall, pr_auc


# -------------------------- 3. 模型构建与训练 --------------------------
def train_borderline_smote_model(X_train, y_train):
    """构建BorderlineSMOTE过采样+XGBoost模型"""
    # 配置BorderlineSMOTE
    borderline_smote = BorderlineSMOTE(**PARAMS['borderline_smote'])

    # 仅对训练集做过采样
    X_resampled, y_resampled = borderline_smote.fit_resample(X_train, y_train)

    # 训练XGBoost
    classifier = xgb.XGBClassifier(**PARAMS['xgb'])
    classifier.fit(X_resampled, y_resampled)

    # 打印处理后分布
    print("\n" + "=" * 50)
    print("BorderlineSMOTE处理后训练集类别分布")
    print("=" * 50)
    print(
        f"正常运单（0）数量：{len(y_resampled[y_resampled == 0])}，占比：{len(y_resampled[y_resampled == 0]) / len(y_resampled):.4f}")
    print(
        f"异常运单（1）数量：{len(y_resampled[y_resampled == 1])}，占比：{len(y_resampled[y_resampled == 1]) / len(y_resampled):.4f}")
    print(f"BorderlineSMOTE合成样本总数：{len(X_resampled) - len(X_train)}")

    # 打印特征重要性
    print("\n" + "=" * 50)
    print("XGBoost特征重要性（前10）")
    print("=" * 50)
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': classifier.feature_importances_
    }).sort_values('importance', ascending=False)
    print(feature_importance.head(10))

    # 绘制特征重要性图
    plot_feature_importance(classifier, X_train.columns)

    return classifier, borderline_smote


# -------------------------- 4. 模型评价 --------------------------
def evaluate_model(X_train, y_train):
    """正确的模型评估流程，包含可视化和结果保存"""
    # 拆分训练集和验证集
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=PARAMS['train_test_split']['test_size'],
        random_state=PARAMS['train_test_split']['random_state'],
        stratify=y_train
    )

    # 仅训练集过采样
    borderline_smote = BorderlineSMOTE(**PARAMS['borderline_smote'])
    X_tr_resampled, y_tr_resampled = borderline_smote.fit_resample(X_tr, y_tr)

    # 训练XGBoost模型
    classifier = xgb.XGBClassifier(**PARAMS['xgb'])

    try:
        classifier.fit(
            X_tr_resampled, y_tr_resampled,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=50,
            verbose=False
        )
    except TypeError:
        classifier.fit(
            X_tr_resampled, y_tr_resampled,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

    # 验证集预测
    y_val_prob = classifier.predict_proba(X_val)[:, 1]
    threshold = 0.7
    y_val_pred = (y_val_prob >= threshold).astype(int)

    # 计算指标
    metrics = {
        'accuracy': accuracy_score(y_val, y_val_pred),
        'precision': precision_score(y_val, y_val_pred, zero_division=0),
        'recall': recall_score(y_val, y_val_pred, zero_division=0),
        'f1_score': f1_score(y_val, y_val_pred, zero_division=0),
        'auc': roc_auc_score(y_val, y_val_prob) if len(np.unique(y_val)) > 1 else 0.5,
        'confusion_matrix': confusion_matrix(y_val, y_val_pred),
        'threshold': threshold,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    # 绘制可视化图表
    print("\n" + "=" * 50)
    print("生成模型可视化图表...")
    print("=" * 50)

    # ROC曲线
    plot_roc_curve(y_val, y_val_prob)

    # 混淆矩阵热力图
    plot_confusion_matrix(metrics['confusion_matrix'])

    # 精确率-召回率曲线
    plot_precision_recall_curve(y_val, y_val_prob)

    # 特征重要性
    plot_feature_importance(classifier, X_train.columns)

    # 打印报告
    print("\n" + "=" * 50)
    print("模型评价指标（验证集）")
    print("=" * 50)
    for key, value in metrics.items():
        if key not in ['confusion_matrix', 'timestamp']:
            print(f"{key}: {value:.4f}")
    print("\n混淆矩阵:")
    print(metrics['confusion_matrix'])
    print("\n分类报告:")
    cls_report = classification_report(y_val, y_val_pred, zero_division=0, output_dict=True)
    print(classification_report(y_val, y_val_pred, zero_division=0))

    # 保存模型评价结果到Excel
    save_model_evaluation(metrics, cls_report, X_train.columns, classifier)

    return metrics, classifier, cls_report


def save_model_evaluation(metrics, cls_report, feature_names, model):
    """保存模型评价结果到Excel文件"""
    # 创建Excel写入器
    with pd.ExcelWriter('模型评价报告.xlsx', engine='openpyxl') as writer:
        # 1. 主要评价指标
        metrics_df = pd.DataFrame({
            '指标名称': ['准确率(Accuracy)', '精确率(Precision)', '召回率(Recall)',
                         'F1分数(F1-Score)', 'AUC值', '分类阈值', '生成时间'],
            '数值': [
                f"{metrics['accuracy']:.4f}",
                f"{metrics['precision']:.4f}",
                f"{metrics['recall']:.4f}",
                f"{metrics['f1_score']:.4f}",
                f"{metrics['auc']:.4f}",
                f"{metrics['threshold']:.2f}",
                metrics['timestamp']
            ]
        })
        metrics_df.to_excel(writer, sheet_name='主要指标', index=False)

        # 2. 混淆矩阵
        cm_df = pd.DataFrame(
            metrics['confusion_matrix'],
            columns=['预测正常', '预测异常'],
            index=['实际正常', '实际异常']
        )
        cm_df.to_excel(writer, sheet_name='混淆矩阵')

        # 3. 详细分类报告
        cls_report_df = pd.DataFrame(cls_report).T
        cls_report_df = cls_report_df.round(4)
        cls_report_df.to_excel(writer, sheet_name='分类报告')

        # 4. 特征重要性
        feature_importance = pd.DataFrame({
            '特征名称': feature_names,
            '重要性得分': model.feature_importances_
        }).sort_values('重要性得分', ascending=False)
        feature_importance.to_excel(writer, sheet_name='特征重要性', index=False)

        # 5. 模型参数
        params_df = pd.DataFrame({
            '参数类别': ['BorderlineSMOTE'] * len(PARAMS['borderline_smote']) + ['XGBoost'] * len(PARAMS['xgb']),
            '参数名称': list(PARAMS['borderline_smote'].keys()) + list(PARAMS['xgb'].keys()),
            '参数值': list(PARAMS['borderline_smote'].values()) + list(PARAMS['xgb'].values())
        })
        params_df.to_excel(writer, sheet_name='模型参数', index=False)

    print(f"\n模型评价报告已保存到：模型评价报告.xlsx")
    print("包含工作表：主要指标、混淆矩阵、分类报告、特征重要性、模型参数")


# -------------------------- 5. 测试集预测与结果输出 --------------------------
def predict_test_set(model, X_test, test_waybill_codes):
    """
    预测测试集：
    1. 识别所有异常运单（概率≥异常阈值）
    2. 标记前300个高风险运单为推荐保障服务
    3. 输出指定格式的Excel文件
    """
    # 预测异常概率
    test_prob = model.predict_proba(X_test)[:, 1]

    # 概率分布校验
    print(f"\n" + "=" * 50)
    print("测试集异常概率统计")
    print("=" * 50)
    print(f"均值：{test_prob.mean():.4f}，中位数：{np.median(test_prob):.4f}")
    print(f"最大值：{test_prob.max():.4f}，最小值：{test_prob.min():.4f}")

    # 1. 构建完整结果表
    result_df = pd.DataFrame({
        'waybill_code': test_waybill_codes,
        'abnormal_probability': test_prob,
        'is_abnormal': (test_prob >= PARAMS['abnormal_threshold']).astype(int)
    })

    # 2. 识别所有异常运单
    abnormal_df = result_df[result_df['is_abnormal'] == 1].copy()
    print(f"\n识别出的异常运单总数：{len(abnormal_df)}")

    # 3. 对异常运单按风险概率排序，标记前300个为推荐保障服务
    abnormal_df = abnormal_df.sort_values('abnormal_probability', ascending=False)
    top_k = min(PARAMS['top_k'], len(abnormal_df))

    # 创建service_flag列（1=推荐保障服务，0=异常但不推荐）
    abnormal_df['service_flag'] = 0
    abnormal_df.iloc[:top_k, abnormal_df.columns.get_loc('service_flag')] = 1

    # 4. 构建最终输出表（仅包含异常运单，按指定格式）
    final_output = abnormal_df[['waybill_code', 'service_flag']].copy()

    # 5. 打印统计信息
    print(f"\n" + "=" * 50)
    print("异常运单推荐统计")
    print("=" * 50)
    print(f"识别的异常运单总数：{len(abnormal_df)}")
    print(f"推荐保障服务的运单数量：{top_k}")
    print(f"推荐运单的最低异常概率：{abnormal_df.head(top_k)['abnormal_probability'].min():.4f}")

    # 打印前10个推荐的运单
    print(f"\n前10个推荐保障服务的异常运单：")
    top_10_recommend = abnormal_df.head(10)[['waybill_code', 'abnormal_probability', 'service_flag']]
    print(top_10_recommend)

    # 6. 保存结果到Excel
    output_filename = '异常运单推荐结果.xlsx'
    final_output.to_excel(output_filename, index=False)
    print(f"\n结果已保存到：{output_filename}")
    print(f"文件格式说明：")
    print(f"- waybill_code：运单编码")
    print(f"- service_flag：1=推荐保障服务，0=异常运单但暂不推荐")

    # 可选：保存完整的异常运单详情（包含概率）
    abnormal_df.to_excel('异常运单详情表.xlsx', index=False)
    print(f"异常运单详情已保存到：异常运单详情表.xlsx")

    return final_output, abnormal_df


# -------------------------- 主函数 --------------------------
if __name__ == "__main__":
    # 数据路径（请根据实际路径修改）
    TRAIN_PATH = "附件1_含region_id_数据填充后.xlsx"
    TEST_PATH = "附件2_数据填充后.xlsx"

    try:
        # 设置绘图样式
        plt.style.use('seaborn-v0_8-whitegrid')

        # 1. 数据预处理
        X_train, y_train, X_test, test_waybill_codes, le_dict, scaler = load_and_preprocess_data(TRAIN_PATH, TEST_PATH)

        # 2. 模型评估（获取最优模型）
        model_metrics, best_model, cls_report = evaluate_model(X_train, y_train)

        # 3. 用全量训练集训练最终模型
        final_model, borderline_smote = train_borderline_smote_model(X_train, y_train)

        # 4. 测试集预测与结果输出
        final_output, abnormal_details = predict_test_set(final_model, X_test, test_waybill_codes)

        print("\n" + "=" * 50)
        print("程序执行完成！生成的文件清单：")
        print("=" * 50)
        print("1. 模型评价报告.xlsx - 完整的模型评价指标和分析")
        print("2. 特征重要性.png - 特征重要性可视化图")
        print("3. ROC曲线.png - ROC曲线和AUC值")
        print("4. 混淆矩阵.png - 混淆矩阵热力图")
        print("5. 精确率召回率曲线.png - 精确率-召回率曲线")
        print("6. 异常运单推荐结果.xlsx - 最终推荐结果")
        print("7. 异常运单详情表.xlsx - 异常运单详细信息")

    except Exception as e:
        print(f"\n程序执行失败：{e}")
        raise
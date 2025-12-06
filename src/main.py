"""
信用评分卡建模主入口脚本

从合成数据生成到评分卡建模的完整流程。
"""

import sys
import os
import pandas as pd
import numpy as np

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_generator import generate_synthetic_credit_data
from scorecard.pipeline import ScorecardPipeline


def main():
    """主函数"""
    print("=" * 80)
    print("信用评分卡建模 - 完整流程")
    print("=" * 80)
    
    # ========== 1. 生成合成数据 ==========
    print("\n" + "=" * 80)
    print("阶段1: 生成合成信用数据")
    print("=" * 80)
    
    df = generate_synthetic_credit_data(
        n_samples=50000,
        random_state=42,
        default_rate=0.15
    )
    
    print(f"\n数据概览:")
    print(f"总样本数: {len(df)}")
    print(f"特征数: {len(df.columns) - 1}")
    print(f"违约率: {df['default'].mean():.4f}")
    print(f"\n前5行数据:")
    print(df.head())
    
    # ========== 2. 定义特征类型 ==========
    print("\n" + "=" * 80)
    print("阶段2: 定义特征类型")
    print("=" * 80)
    
    # 数值型特征
    numeric_features = [
        'age',
        'monthly_income',
        'years_on_job',
        'num_credit_cards',
        'num_loans',
        'total_credit_limit',
        'current_balance',
        'utilization_ratio',
        'overdue_30d',
        'overdue_60d',
        'overdue_90d',
        'tenure_with_bank',
        'num_dependents',
        'online_shopping_freq',
        'mobile_bill_amount',
        'num_bank_accounts',
        'credit_inquiry_count'
    ]
    
    # 类别型特征
    categorical_features = [
        'gender',
        'marital_status',
        'city_tier',
        'region',
        'employment_type',
        'education_level',
        'has_mortgage',
        'has_car_loan'
    ]
    
    # 确保所有特征都在数据中
    numeric_features = [f for f in numeric_features if f in df.columns]
    categorical_features = [f for f in categorical_features if f in df.columns]
    
    print(f"数值型特征 ({len(numeric_features)}个): {', '.join(numeric_features)}")
    print(f"类别型特征 ({len(categorical_features)}个): {', '.join(categorical_features)}")
    
    # ========== 3. 构建Pipeline并训练 ==========
    print("\n" + "=" * 80)
    print("阶段3: 构建评分卡Pipeline并训练")
    print("=" * 80)
    
    pipeline = ScorecardPipeline(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        target_col='default',
        n_bins=5,
        iv_threshold=0.02,  # IV >= 0.02的特征才保留
        test_size=0.3,
        random_state=42,
        pdo=20,  # 分数翻倍所需的点数
        base_score=600,  # 基准分数
        base_odds=50  # 基准odds (50:1)
    )
    
    # 训练
    pipeline.fit(df)
    
    # ========== 4. 输出评分卡表格 ==========
    print("\n" + "=" * 80)
    print("阶段4: 评分卡表格")
    print("=" * 80)
    
    scorecard_tables = pipeline.get_scorecard_tables()
    
    print(f"\n共 {len(scorecard_tables)} 个特征的评分卡:")
    print("-" * 80)
    
    # 展示前3个特征的评分卡
    for i, (feature, table) in enumerate(list(scorecard_tables.items())[:3]):
        print(f"\n特征: {feature}")
        print(table.to_string(index=False))
        if i < 2:
            print("-" * 80)
    
    if len(scorecard_tables) > 3:
        print(f"\n... 还有 {len(scorecard_tables) - 3} 个特征的评分卡未展示")
    
    # ========== 5. 展示样本分数拆解 ==========
    print("\n" + "=" * 80)
    print("阶段5: 样本分数拆解示例")
    print("=" * 80)
    
    # 从测试集中选择几个样本
    test_df = pipeline.test_data['X']
    score_decomp = pipeline.get_score_decomposition(test_df, n_samples=3)
    
    print("\n分数拆解表（每个特征的贡献 + 基础分数 = 总分）:")
    print(score_decomp.to_string())
    
    # ========== 6. 模型评估总结 ==========
    print("\n" + "=" * 80)
    print("阶段6: 模型评估总结")
    print("=" * 80)
    
    metrics = pipeline.metrics
    print(f"\n训练集指标:")
    print(f"  AUC: {metrics['train_auc']:.4f}")
    print(f"  KS:  {metrics['train_ks']:.4f}")
    
    print(f"\n测试集指标:")
    print(f"  AUC: {metrics['test_auc']:.4f}")
    print(f"  KS:  {metrics['test_ks']:.4f}")
    
    # ========== 7. 分数分布统计 ==========
    print("\n" + "=" * 80)
    print("阶段7: 分数分布统计")
    print("=" * 80)
    
    train_scores = pipeline.train_scores
    test_scores = pipeline.test_scores
    
    print(f"\n训练集分数统计:")
    print(f"  均值: {train_scores.mean():.2f}")
    print(f"  标准差: {train_scores.std():.2f}")
    print(f"  最小值: {train_scores.min():.2f}")
    print(f"  25%分位数: {np.percentile(train_scores, 25):.2f}")
    print(f"  中位数: {np.percentile(train_scores, 50):.2f}")
    print(f"  75%分位数: {np.percentile(train_scores, 75):.2f}")
    print(f"  最大值: {train_scores.max():.2f}")
    
    print(f"\n测试集分数统计:")
    print(f"  均值: {test_scores.mean():.2f}")
    print(f"  标准差: {test_scores.std():.2f}")
    print(f"  最小值: {test_scores.min():.2f}")
    print(f"  25%分位数: {np.percentile(test_scores, 25):.2f}")
    print(f"  中位数: {np.percentile(test_scores, 50):.2f}")
    print(f"  75%分位数: {np.percentile(test_scores, 75):.2f}")
    print(f"  最大值: {test_scores.max():.2f}")
    
    # 按违约状态分组统计
    train_y = pipeline.train_data['y']
    test_y = pipeline.test_data['y']
    
    print(f"\n训练集 - 好客分数均值: {train_scores[train_y == 0].mean():.2f}")
    print(f"训练集 - 坏客分数均值: {train_scores[train_y == 1].mean():.2f}")
    print(f"测试集 - 好客分数均值: {test_scores[test_y == 0].mean():.2f}")
    print(f"测试集 - 坏客分数均值: {test_scores[test_y == 1].mean():.2f}")
    
    print("\n" + "=" * 80)
    print("建模流程完成！")
    print("=" * 80)


if __name__ == '__main__':
    main()


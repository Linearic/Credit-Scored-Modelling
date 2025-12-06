"""
合成信用数据生成模块

生成模拟的信用评分卡建模数据，包含至少20个特征和违约标签。
违约标签通过隐藏的逻辑回归模型生成，确保特征与违约有真实相关性。
"""

import numpy as np
import pandas as pd
from typing import Optional


def generate_synthetic_credit_data(
    n_samples: int = 50000,
    random_state: int = 42,
    default_rate: float = 0.15
) -> pd.DataFrame:
    """
    生成合成信用数据
    
    Parameters
    ----------
    n_samples : int
        样本数量，默认50000
    random_state : int
        随机种子，默认42
    default_rate : float
        目标违约率（0.05-0.20之间），默认0.15
    
    Returns
    -------
    pd.DataFrame
        包含特征和违约标签的数据框
    """
    np.random.seed(random_state)
    
    # ========== 1. 人口学特征 ==========
    age = np.random.normal(35, 12, n_samples)
    age = np.clip(age, 18, 70).astype(int)
    
    gender = np.random.choice(['M', 'F'], n_samples, p=[0.52, 0.48])
    
    marital_status = np.random.choice(
        ['single', 'married', 'divorced', 'widowed'],
        n_samples,
        p=[0.3, 0.5, 0.15, 0.05]
    )
    
    city_tier = np.random.choice([1, 2, 3], n_samples, p=[0.2, 0.4, 0.4])
    
    region = np.random.choice(
        ['华东', '华南', '华北', '西南', '西北', '东北', '华中'],
        n_samples,
        p=[0.25, 0.15, 0.15, 0.15, 0.1, 0.1, 0.1]
    )
    
    # ========== 2. 收入与就业特征 ==========
    # 月收入：正偏分布（对数正态）
    monthly_income = np.random.lognormal(9.5, 0.6, n_samples)
    monthly_income = np.clip(monthly_income, 2000, 100000)
    
    employment_type = np.random.choice(
        ['salaried', 'self_employed', 'student', 'unemployed', 'retired'],
        n_samples,
        p=[0.6, 0.2, 0.1, 0.05, 0.05]
    )
    
    years_on_job = np.random.exponential(3, n_samples)
    years_on_job = np.clip(years_on_job, 0, 30)
    
    education_level = np.random.choice(
        ['high_school', 'bachelor', 'master', 'phd'],
        n_samples,
        p=[0.3, 0.5, 0.15, 0.05]
    )
    
    # ========== 3. 信用额度/使用情况 ==========
    num_credit_cards = np.random.poisson(2, n_samples)
    num_credit_cards = np.clip(num_credit_cards, 0, 10)
    
    num_loans = np.random.poisson(1.5, n_samples)
    num_loans = np.clip(num_loans, 0, 8)
    
    # 信用额度与收入相关
    total_credit_limit = monthly_income * np.random.uniform(0.5, 3.0, n_samples)
    total_credit_limit = np.clip(total_credit_limit, 5000, 500000)
    
    # 当前余额：与额度相关，但有一定随机性
    utilization_base = np.random.beta(2, 5, n_samples)  # 偏向低使用率
    current_balance = total_credit_limit * utilization_base
    
    utilization_ratio = current_balance / (total_credit_limit + 1e-6)
    utilization_ratio = np.clip(utilization_ratio, 0, 1)
    
    # ========== 4. 逾期/不良行为特征 ==========
    # 逾期次数：与违约风险相关，使用泊松分布
    overdue_30d = np.random.poisson(0.3, n_samples)
    overdue_30d = np.clip(overdue_30d, 0, 12)
    
    overdue_60d = np.random.poisson(0.1, n_samples)
    overdue_60d = np.clip(overdue_60d, 0, 6)
    
    overdue_90d = np.random.poisson(0.05, n_samples)
    overdue_90d = np.clip(overdue_90d, 0, 4)
    
    # ========== 5. 银行关系特征 ==========
    tenure_with_bank = np.random.exponential(5, n_samples)
    tenure_with_bank = np.clip(tenure_with_bank, 0, 30)
    
    has_mortgage = np.random.binomial(1, 0.3, n_samples)
    
    has_car_loan = np.random.binomial(1, 0.25, n_samples)
    
    # ========== 6. 其他特征 ==========
    num_dependents = np.random.poisson(1.2, n_samples)
    num_dependents = np.clip(num_dependents, 0, 6)
    
    online_shopping_freq = np.random.poisson(8, n_samples)
    online_shopping_freq = np.clip(online_shopping_freq, 0, 50)
    
    mobile_bill_amount = np.random.lognormal(4.5, 0.5, n_samples)
    mobile_bill_amount = np.clip(mobile_bill_amount, 30, 500)
    
    # 添加一些弱相关特征
    num_bank_accounts = np.random.poisson(2, n_samples)
    num_bank_accounts = np.clip(num_bank_accounts, 1, 8)
    
    credit_inquiry_count = np.random.poisson(2, n_samples)
    credit_inquiry_count = np.clip(credit_inquiry_count, 0, 20)
    
    # ========== 7. 构建DataFrame ==========
    df = pd.DataFrame({
        # 人口学
        'age': age,
        'gender': gender,
        'marital_status': marital_status,
        'city_tier': city_tier,
        'region': region,
        
        # 收入就业
        'monthly_income': monthly_income,
        'employment_type': employment_type,
        'years_on_job': years_on_job,
        'education_level': education_level,
        
        # 信用额度
        'num_credit_cards': num_credit_cards,
        'num_loans': num_loans,
        'total_credit_limit': total_credit_limit,
        'current_balance': current_balance,
        'utilization_ratio': utilization_ratio,
        
        # 逾期
        'overdue_30d': overdue_30d,
        'overdue_60d': overdue_60d,
        'overdue_90d': overdue_90d,
        
        # 银行关系
        'tenure_with_bank': tenure_with_bank,
        'has_mortgage': has_mortgage,
        'has_car_loan': has_car_loan,
        
        # 其他
        'num_dependents': num_dependents,
        'online_shopping_freq': online_shopping_freq,
        'mobile_bill_amount': mobile_bill_amount,
        'num_bank_accounts': num_bank_accounts,
        'credit_inquiry_count': credit_inquiry_count,
    })
    
    # ========== 8. 生成违约标签（通过隐藏逻辑回归模型） ==========
    # 定义隐藏的逻辑回归系数（这些是"真实"的风险因子）
    # 注意：这里我们手动设计系数，使得特征与违约有真实相关性
    
    # 数值特征标准化（用于逻辑回归）
    age_norm = (age - 35) / 12
    income_norm = (np.log(monthly_income) - 9.5) / 0.6
    utilization_norm = (utilization_ratio - 0.3) / 0.3
    tenure_norm = (tenure_with_bank - 5) / 5
    overdue_30d_norm = overdue_30d / 3
    overdue_60d_norm = overdue_60d / 2
    overdue_90d_norm = overdue_90d / 1.5
    
    # 计算线性组合（log-odds）
    log_odds = (
        -2.5  # 截距项（控制整体违约率）
        - 0.3 * age_norm  # 年龄：中间年龄风险较低
        + 0.1 * (age_norm ** 2)  # 年龄的平方项（非线性）
        - 0.8 * income_norm  # 收入：收入越高风险越低
        + 1.5 * utilization_norm  # 使用率：使用率越高风险越高
        - 0.4 * tenure_norm  # 银行关系：关系越长风险越低
        + 1.2 * overdue_30d_norm  # 30天逾期：逾期次数越多风险越高
        + 1.8 * overdue_60d_norm  # 60天逾期
        + 2.5 * overdue_90d_norm  # 90天逾期
        + 0.3 * (overdue_30d + overdue_60d + overdue_90d)  # 总逾期次数
        - 0.2 * years_on_job / 5  # 工作年限：越长越稳定
        + 0.15 * num_credit_cards  # 信用卡数量：可能增加风险
        - 0.1 * num_bank_accounts  # 银行账户数：越多可能越稳定
    )
    
    # 类别特征的影响（通过编码）
    # 性别：F略低风险
    gender_effect = np.where(gender == 'F', -0.1, 0)
    
    # 婚姻状况：已婚风险较低
    marital_effect = np.where(marital_status == 'married', -0.3,
                     np.where(marital_status == 'divorced', 0.2, 0))
    
    # 城市等级：等级越高风险越低
    city_effect = -0.15 * (city_tier - 2)
    
    # 就业类型：失业风险高
    employment_effect = np.where(employment_type == 'unemployed', 0.8,
                        np.where(employment_type == 'self_employed', 0.2,
                        np.where(employment_type == 'student', 0.1, -0.1)))
    
    # 教育水平：教育水平越高风险越低
    edu_effect = np.where(education_level == 'phd', -0.3,
                 np.where(education_level == 'master', -0.2,
                 np.where(education_level == 'bachelor', -0.1, 0)))
    
    # 房贷：有房贷可能风险略低（更稳定）
    mortgage_effect = -0.15 * has_mortgage
    
    # 车贷：有车贷可能风险略高
    car_loan_effect = 0.1 * has_car_loan
    
    # 合并所有效应
    log_odds += (gender_effect + marital_effect + city_effect + 
                 employment_effect + edu_effect + mortgage_effect + car_loan_effect)
    
    # 添加噪声
    noise = np.random.normal(0, 0.5, n_samples)
    log_odds += noise
    
    # 转换为概率
    prob_default = 1 / (1 + np.exp(-log_odds))
    
    # 调整概率以匹配目标违约率
    # 通过调整截距项来微调
    current_rate = prob_default.mean()
    if current_rate > 0:
        adjustment = np.log(default_rate / (1 - default_rate)) - np.log(current_rate / (1 - current_rate))
        log_odds += adjustment
        prob_default = 1 / (1 + np.exp(-log_odds))
    
    # 伯努利采样生成违约标签
    default = np.random.binomial(1, prob_default, n_samples)
    
    df['default'] = default
    
    # 验证违约率
    actual_rate = default.mean()
    print(f"生成数据完成: {n_samples} 个样本, 实际违约率: {actual_rate:.4f}")
    
    return df


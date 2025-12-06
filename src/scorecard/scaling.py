"""
分数刻度转换模块

实现评分卡的分数转换逻辑：
- 将log-odds转换为分数
- 支持按特征维度拆分得分
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict
from .model import ScorecardModel
from .woe import WOEEncoder


class ScoreScaler:
    """
    分数刻度转换器
    
    将逻辑回归模型的输出（log-odds或概率）转换为评分卡分数。
    基于经典的评分卡转换公式：
    Score = offset + factor * log_odds
    其中：
    - factor = PDO / ln(2)
    - offset = base_score - factor * ln(base_odds)
    """
    
    def __init__(self, pdo: float = 20, base_score: float = 600, base_odds: float = 50):
        """
        初始化分数转换器
        
        Parameters
        ----------
        pdo : float
            Points to Double the Odds，分数翻倍所需的点数，默认20
            即：odds翻倍时，分数增加pdo分
        base_score : float
            基准分数，默认600
        base_odds : float
            基准odds（好:坏的比例），默认50（即50:1）
        """
        self.pdo = pdo
        self.base_score = base_score
        self.base_odds = base_odds
        
        # 计算转换因子
        # factor = PDO / ln(2)
        self.factor = pdo / np.log(2)
        
        # 计算偏移量
        # offset = base_score - factor * ln(base_odds)
        self.offset = base_score - self.factor * np.log(base_odds)
    
    def log_odds_to_score(self, log_odds: np.ndarray) -> np.ndarray:
        """
        将log-odds转换为分数
        
        Parameters
        ----------
        log_odds : np.ndarray
            log-odds值
        
        Returns
        -------
        np.ndarray
            分数值
        """
        # Score = offset + factor * log_odds
        scores = self.offset + self.factor * log_odds
        return scores
    
    def proba_to_score(self, proba: np.ndarray) -> np.ndarray:
        """
        将违约概率转换为分数
        
        Parameters
        ----------
        proba : np.ndarray
            违约概率（P(default=1)），形状为 (n_samples,)
        
        Returns
        -------
        np.ndarray
            分数值
        """
        # 先转换为log-odds
        # log_odds = ln(p / (1-p))
        # 注意：proba是违约概率，所以odds = proba / (1-proba)
        # 但评分卡中通常用"好:坏"的odds，所以需要取倒数
        # 好:坏的odds = (1-proba) / proba
        good_bad_odds = (1 - proba) / (proba + 1e-10)  # 避免除零
        log_odds = np.log(good_bad_odds + 1e-10)
        
        return self.log_odds_to_score(log_odds)
    
    def decompose_score(
        self,
        model: ScorecardModel,
        woe_encoder: WOEEncoder,
        X_woe: pd.DataFrame,
        sample_indices: Optional[np.ndarray] = None
    ) -> pd.DataFrame:
        """
        将总分拆解为每个特征的贡献分数
        
        Parameters
        ----------
        model : ScorecardModel
            训练好的评分卡模型
        woe_encoder : WOEEncoder
            训练好的WOE编码器
        X_woe : pd.DataFrame
            WOE编码后的特征数据框
        sample_indices : np.ndarray, optional
            要拆分的样本索引，如果为None则拆分所有样本
        
        Returns
        -------
        pd.DataFrame
            每个样本每个特征的分数贡献，形状为 (n_samples, n_features+1)
            包含 'base_score'（截距项）和各特征的贡献
        """
        if not model.is_fitted_:
            raise ValueError("模型尚未训练")
        
        if sample_indices is not None:
            X_woe = X_woe.iloc[sample_indices]
        
        # 获取模型系数
        coef_df = model.get_coefficients()
        intercept = coef_df[coef_df['feature'] == 'intercept']['coefficient'].values[0]
        feature_coefs = coef_df[coef_df['feature'] != 'intercept']
        
        # 构建系数字典
        coef_dict = dict(zip(feature_coefs['feature'], feature_coefs['coefficient']))
        
        # 计算每个特征的分数贡献
        # 特征贡献 = factor * (coefficient * WOE)
        score_decomposition = pd.DataFrame(index=X_woe.index)
        
        # 基础分数（截距项）
        base_score_contribution = self.offset + self.factor * intercept
        score_decomposition['base_score'] = base_score_contribution
        
        # 各特征的贡献
        for feature in X_woe.columns:
            if feature in coef_dict:
                # 特征分数 = factor * coefficient * WOE
                feature_score = self.factor * coef_dict[feature] * X_woe[feature]
                score_decomposition[feature] = feature_score
            else:
                # 如果特征不在模型中，贡献为0
                score_decomposition[feature] = 0
        
        # 计算总分（用于验证）
        total_score = score_decomposition.sum(axis=1)
        score_decomposition['total_score'] = total_score
        
        return score_decomposition
    
    def get_scorecard_table(
        self,
        model: ScorecardModel,
        woe_encoder: WOEEncoder,
        feature_names: Optional[list] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        生成评分卡表格：每个特征每个分箱对应的分数
        
        Parameters
        ----------
        model : ScorecardModel
            训练好的评分卡模型
        woe_encoder : WOEEncoder
            训练好的WOE编码器
        feature_names : list, optional
            要生成表格的特征列表，如果为None则包含所有特征
        
        Returns
        -------
        Dict[str, pd.DataFrame]
            字典，键为特征名，值为包含分箱、WOE、系数、分数的DataFrame
        """
        if not model.is_fitted_:
            raise ValueError("模型尚未训练")
        
        # 获取模型系数
        coef_df = model.get_coefficients()
        coef_dict = dict(zip(coef_df['feature'], coef_df['coefficient']))
        intercept = coef_dict.get('intercept', 0)
        
        # 获取WOE映射
        woe_mapping = woe_encoder.get_woe_mapping()
        
        # 确定要处理的特征
        if feature_names is None:
            feature_names = [f for f in model.feature_names_ if f in woe_mapping]
        
        scorecard_tables = {}
        
        for feature in feature_names:
            if feature not in woe_mapping:
                continue
            
            # 获取该特征的WOE映射
            feature_woe = woe_mapping[feature]
            feature_coef = coef_dict.get(feature, 0)
            
            # 构建表格
            table_data = []
            for bin_value, woe_value in feature_woe.items():
                # 计算该分箱的分数贡献
                # 分数 = factor * coefficient * WOE
                score_contribution = self.factor * feature_coef * woe_value
                
                table_data.append({
                    'bin': bin_value,
                    'woe': woe_value,
                    'coefficient': feature_coef,
                    'score': score_contribution
                })
            
            scorecard_tables[feature] = pd.DataFrame(table_data)
        
        return scorecard_tables


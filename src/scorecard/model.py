"""
评分卡模型模块

使用逻辑回归模型进行训练和预测。
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from typing import Optional


class ScorecardModel:
    """
    评分卡模型
    
    基于逻辑回归的评分卡模型，在WOE编码后的特征上训练。
    """
    
    def __init__(self, random_state: int = 42, **kwargs):
        """
        初始化评分卡模型
        
        Parameters
        ----------
        random_state : int
            随机种子，默认42
        **kwargs
            传递给LogisticRegression的其他参数
        """
        # 设置默认参数
        lr_params = {
            'random_state': random_state,
            'max_iter': 1000,
            'solver': 'lbfgs',  # 适合小到中等规模数据集
        }
        lr_params.update(kwargs)
        
        self.model = LogisticRegression(**lr_params)
        self.feature_names_ = None
        self.is_fitted_ = False
    
    def fit(self, X_woe: pd.DataFrame, y: pd.Series) -> 'ScorecardModel':
        """
        训练逻辑回归模型
        
        Parameters
        ----------
        X_woe : pd.DataFrame
            WOE编码后的特征数据框
        y : pd.Series
            目标变量（0=好客，1=坏客）
        
        Returns
        -------
        self
        """
        if len(X_woe) != len(y):
            raise ValueError("特征和目标变量的长度不匹配")
        
        self.feature_names_ = list(X_woe.columns)
        
        # 训练模型
        self.model.fit(X_woe, y)
        self.is_fitted_ = True
        
        return self
    
    def predict_proba(self, X_woe: pd.DataFrame) -> np.ndarray:
        """
        预测违约概率
        
        Parameters
        ----------
        X_woe : pd.DataFrame
            WOE编码后的特征数据框
        
        Returns
        -------
        np.ndarray
            预测概率，形状为 (n_samples, 2)，第二列为违约概率（P(default=1)）
        """
        if not self.is_fitted_:
            raise ValueError("模型尚未训练，请先调用 fit()")
        
        return self.model.predict_proba(X_woe)
    
    def predict(self, X_woe: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """
        预测违约标签
        
        Parameters
        ----------
        X_woe : pd.DataFrame
            WOE编码后的特征数据框
        threshold : float
            分类阈值，默认0.5
        
        Returns
        -------
        np.ndarray
            预测标签（0或1）
        """
        proba = self.predict_proba(X_woe)
        return (proba[:, 1] >= threshold).astype(int)
    
    def get_coefficients(self) -> pd.DataFrame:
        """
        获取模型系数
        
        Returns
        -------
        pd.DataFrame
            包含特征名和对应系数的表格
        """
        if not self.is_fitted_:
            raise ValueError("模型尚未训练，请先调用 fit()")
        
        coef_df = pd.DataFrame({
            'feature': self.feature_names_,
            'coefficient': self.model.coef_[0]
        })
        
        # 添加截距项
        intercept_row = pd.DataFrame({
            'feature': ['intercept'],
            'coefficient': [self.model.intercept_[0]]
        })
        
        coef_df = pd.concat([intercept_row, coef_df], ignore_index=True)
        
        return coef_df
    
    def get_log_odds(self, X_woe: pd.DataFrame) -> np.ndarray:
        """
        计算log-odds（对数几率）
        
        Parameters
        ----------
        X_woe : pd.DataFrame
            WOE编码后的特征数据框
        
        Returns
        -------
        np.ndarray
            log-odds值，形状为 (n_samples,)
        """
        if not self.is_fitted_:
            raise ValueError("模型尚未训练，请先调用 fit()")
        
        # log-odds = intercept + sum(coef * feature)
        log_odds = self.model.intercept_[0] + np.dot(X_woe, self.model.coef_[0])
        
        return log_odds


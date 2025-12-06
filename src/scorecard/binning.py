"""
分箱模块

提供数值型和类别型变量的分箱功能，支持等频分箱、等距分箱等策略。
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Union
from collections import Counter


class NumericBinner:
    """
    数值型变量分箱器
    
    支持等频分箱（quantile-based），将连续数值变量转换为离散的分箱。
    """
    
    def __init__(self, n_bins: int = 5, method: str = 'quantile'):
        """
        初始化数值型分箱器
        
        Parameters
        ----------
        n_bins : int
            分箱数量，默认5
        method : str
            分箱方法，'quantile'（等频）或 'uniform'（等距），默认'quantile'
        """
        self.n_bins = n_bins
        self.method = method
        self.bin_edges_ = None  # 分箱边界
        self.feature_name_ = None
    
    def fit(self, X: pd.Series, y: pd.Series) -> 'NumericBinner':
        """
        拟合分箱器，确定分箱边界
        
        Parameters
        ----------
        X : pd.Series
            待分箱的特征列
        y : pd.Series
            目标变量（用于后续WOE计算，这里主要用于验证）
        
        Returns
        -------
        self
        """
        self.feature_name_ = X.name
        
        # 移除缺失值（如果有）
        valid_mask = ~(X.isna() | np.isinf(X))
        X_valid = X[valid_mask]
        
        if len(X_valid) == 0:
            raise ValueError(f"特征 {X.name} 没有有效值")
        
        if self.method == 'quantile':
            # 等频分箱：基于分位数
            # 使用 qcut 的思路，但手动计算边界以避免重复值问题
            quantiles = np.linspace(0, 1, self.n_bins + 1)
            bin_edges = np.quantile(X_valid, quantiles)
            # 确保边界唯一且单调递增
            bin_edges = np.unique(bin_edges)
            if len(bin_edges) < 2:
                # 如果所有值相同，创建两个箱
                bin_edges = np.array([X_valid.min() - 0.1, X_valid.max() + 0.1])
            else:
                # 确保第一个和最后一个边界包含所有值
                bin_edges[0] = X_valid.min() - 1e-6
                bin_edges[-1] = X_valid.max() + 1e-6
            self.bin_edges_ = bin_edges
            
        elif self.method == 'uniform':
            # 等距分箱：基于值域范围
            min_val = X_valid.min()
            max_val = X_valid.max()
            self.bin_edges_ = np.linspace(min_val, max_val, self.n_bins + 1)
            self.bin_edges_[0] = min_val - 1e-6
            self.bin_edges_[-1] = max_val + 1e-6
        else:
            raise ValueError(f"不支持的分箱方法: {self.method}")
        
        return self
    
    def transform(self, X: pd.Series) -> pd.Series:
        """
        将原始特征转换为分箱后的类别
        
        Parameters
        ----------
        X : pd.Series
            待转换的特征列
        
        Returns
        -------
        pd.Series
            分箱后的类别（字符串格式，如 '[18, 25)'）
        """
        if self.bin_edges_ is None:
            raise ValueError("分箱器尚未拟合，请先调用 fit()")
        
        # 使用 pd.cut 进行分箱
        binned = pd.cut(
            X,
            bins=self.bin_edges_,
            include_lowest=True,
            right=False,  # 左闭右开区间
            duplicates='drop'
        )
        
        # 转换为字符串格式
        binned_str = binned.astype(str)
        
        # 处理缺失值和异常值
        binned_str = binned_str.fillna('missing')
        
        return binned_str
    
    def fit_transform(self, X: pd.Series, y: pd.Series) -> pd.Series:
        """
        拟合并转换
        
        Parameters
        ----------
        X : pd.Series
            待分箱的特征列
        y : pd.Series
            目标变量
        
        Returns
        -------
        pd.Series
            分箱后的类别
        """
        return self.fit(X, y).transform(X)
    
    def get_bin_edges(self) -> np.ndarray:
        """
        获取分箱边界
        
        Returns
        -------
        np.ndarray
            分箱边界数组
        """
        return self.bin_edges_


class CategoricalBinner:
    """
    类别型变量分箱器
    
    对于类别型变量，可以：
    1. 直接使用原始类别（不做分箱）
    2. 合并低频类别（可选功能）
    """
    
    def __init__(self, min_freq: float = 0.01):
        """
        初始化类别型分箱器
        
        Parameters
        ----------
        min_freq : float
            最小频率阈值，低于此频率的类别会被合并为'other'，默认0.01
        """
        self.min_freq = min_freq
        self.categories_ = None  # 保留的类别列表
        self.feature_name_ = None
    
    def fit(self, X: pd.Series, y: pd.Series) -> 'CategoricalBinner':
        """
        拟合分箱器，确定保留的类别
        
        Parameters
        ----------
        X : pd.Series
            待分箱的特征列
        y : pd.Series
            目标变量（用于后续WOE计算，这里主要用于验证）
        
        Returns
        -------
        self
        """
        self.feature_name_ = X.name
        
        # 计算每个类别的频率
        value_counts = X.value_counts(normalize=True)
        
        # 保留频率 >= min_freq 的类别
        self.categories_ = value_counts[value_counts >= self.min_freq].index.tolist()
        
        # 如果所有类别都保留，则不需要合并
        if len(self.categories_) == len(value_counts):
            self.categories_ = None  # None表示不合并
        
        return self
    
    def transform(self, X: pd.Series) -> pd.Series:
        """
        转换类别型变量（可选：合并低频类别）
        
        Parameters
        ----------
        X : pd.Series
            待转换的特征列
        
        Returns
        -------
        pd.Series
            转换后的类别（如果设置了min_freq，低频类别会被合并为'other'）
        """
        if self.categories_ is None:
            # 不合并，直接返回原始值（转换为字符串）
            return X.astype(str)
        else:
            # 合并低频类别
            result = X.copy().astype(str)
            mask = ~result.isin(self.categories_)
            result[mask] = 'other'
            return result
    
    def fit_transform(self, X: pd.Series, y: pd.Series) -> pd.Series:
        """
        拟合并转换
        
        Parameters
        ----------
        X : pd.Series
            待分箱的特征列
        y : pd.Series
            目标变量
        
        Returns
        -------
        pd.Series
            转换后的类别
        """
        return self.fit(X, y).transform(X)


"""
WOE (Weight of Evidence) 和 IV (Information Value) 计算模块

实现标准的信用评分卡WOE/IV计算逻辑：
- WOE = ln(Good% / Bad%)
- IV = Σ(Good% - Bad%) * WOE
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import warnings


class WOEEncoder:
    """
    WOE编码器
    
    对分箱后的特征计算WOE值并进行编码，同时计算IV值用于变量筛选。
    """
    
    def __init__(self, smooth: float = 0.5):
        """
        初始化WOE编码器
        
        Parameters
        ----------
        smooth : float
            平滑系数，用于避免除零错误，默认0.5
        """
        self.smooth = smooth
        self.woe_mapping_ = {}  # 存储每个变量每个分箱的WOE值
        self.iv_table_ = None  # 存储每个变量的IV值
        self.feature_names_ = []
    
    def fit(self, binned_df: pd.DataFrame, y: pd.Series) -> 'WOEEncoder':
        """
        拟合WOE编码器，计算所有特征的WOE和IV
        
        Parameters
        ----------
        binned_df : pd.DataFrame
            分箱后的特征数据框（每列都是分箱后的类别）
        y : pd.Series
            目标变量（0=好客，1=坏客）
        
        Returns
        -------
        self
        """
        if len(binned_df) != len(y):
            raise ValueError("特征和目标变量的长度不匹配")
        
        self.feature_names_ = list(binned_df.columns)
        self.woe_mapping_ = {}
        iv_values = []
        
        # 计算总体好坏样本数
        total_good = (y == 0).sum()
        total_bad = (y == 1).sum()
        
        if total_good == 0 or total_bad == 0:
            raise ValueError("目标变量中缺少好样本或坏样本")
        
        # 对每个特征计算WOE和IV
        for feature in self.feature_names_:
            woe_dict, iv = self._calculate_woe_iv(
                binned_df[feature],
                y,
                total_good,
                total_bad
            )
            self.woe_mapping_[feature] = woe_dict
            iv_values.append(iv)
        
        # 构建IV表
        self.iv_table_ = pd.DataFrame({
            'feature': self.feature_names_,
            'iv': iv_values
        }).sort_values('iv', ascending=False)
        
        return self
    
    def _calculate_woe_iv(
        self,
        binned_series: pd.Series,
        y: pd.Series,
        total_good: int,
        total_bad: int
    ) -> tuple:
        """
        计算单个特征的WOE和IV
        
        Parameters
        ----------
        binned_series : pd.Series
            分箱后的特征列
        y : pd.Series
            目标变量
        total_good : int
            总好样本数
        total_bad : int
            总坏样本数
        
        Returns
        -------
        tuple
            (woe_dict, iv_value)
            - woe_dict: 字典，{分箱值: WOE值}
            - iv_value: 该特征的IV值
        """
        # 构建交叉表：分箱 vs 好坏
        crosstab = pd.crosstab(binned_series, y, margins=False)
        
        # 确保列名为0和1
        if 0 not in crosstab.columns:
            crosstab[0] = 0
        if 1 not in crosstab.columns:
            crosstab[1] = 0
        
        crosstab = crosstab[[0, 1]]  # 确保顺序：0=好，1=坏
        
        # 计算每个分箱的好样本数和坏样本数
        good_counts = crosstab[0].fillna(0).astype(int)
        bad_counts = crosstab[1].fillna(0).astype(int)
        
        # 应用平滑：避免除零
        good_counts_smooth = good_counts + self.smooth
        bad_counts_smooth = bad_counts + self.smooth
        total_good_smooth = total_good + self.smooth * len(good_counts)
        total_bad_smooth = total_bad + self.smooth * len(bad_counts)
        
        # 计算每个分箱的好样本比例和坏样本比例
        good_pct = good_counts_smooth / total_good_smooth
        bad_pct = bad_counts_smooth / total_bad_smooth
        
        # 计算WOE: ln(Good% / Bad%)
        # 避免除零和对数域问题
        ratio = good_pct / (bad_pct + 1e-10)
        woe = np.log(ratio + 1e-10)  # 添加极小值避免log(0)
        
        # 处理特殊情况
        woe = woe.replace([np.inf, -np.inf], 0)
        woe = woe.fillna(0)
        
        # 构建WOE字典
        woe_dict = woe.to_dict()
        
        # 计算IV: Σ(Good% - Bad%) * WOE
        # 注意：这里使用原始比例（未平滑）计算IV，但WOE使用平滑后的值
        good_pct_orig = good_counts / total_good
        bad_pct_orig = bad_counts / total_bad
        
        # 对于缺失值，使用平滑后的比例
        good_pct_orig = good_pct_orig.fillna(self.smooth / total_good_smooth)
        bad_pct_orig = bad_pct_orig.fillna(self.smooth / total_bad_smooth)
        
        diff = good_pct_orig - bad_pct_orig
        iv_value = (diff * woe).sum()
        
        # IV不能为负，取绝对值
        iv_value = abs(iv_value)
        
        return woe_dict, iv_value
    
    def transform(self, binned_df: pd.DataFrame) -> pd.DataFrame:
        """
        将分箱后的特征转换为WOE编码
        
        Parameters
        ----------
        binned_df : pd.DataFrame
            分箱后的特征数据框
        
        Returns
        -------
        pd.DataFrame
            WOE编码后的特征数据框
        """
        if not self.woe_mapping_:
            raise ValueError("WOE编码器尚未拟合，请先调用 fit()")
        
        woe_df = pd.DataFrame(index=binned_df.index)
        
        for feature in binned_df.columns:
            if feature not in self.woe_mapping_:
                warnings.warn(f"特征 {feature} 未在训练时出现，将使用0作为WOE值")
                woe_df[feature] = 0
                continue
            
            woe_dict = self.woe_mapping_[feature]
            
            # 将分箱值映射为WOE值
            woe_series = binned_df[feature].map(woe_dict)
            
            # 处理未见过的分箱值（使用该特征WOE的中位数或0）
            if woe_series.isna().any():
                default_woe = np.median(list(woe_dict.values())) if woe_dict else 0
                woe_series = woe_series.fillna(default_woe)
                warnings.warn(
                    f"特征 {feature} 中存在未在训练时出现的分箱值，"
                    f"使用默认WOE值 {default_woe:.4f}"
                )
            
            woe_df[feature] = woe_series
        
        return woe_df
    
    def fit_transform(self, binned_df: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """
        拟合并转换
        
        Parameters
        ----------
        binned_df : pd.DataFrame
            分箱后的特征数据框
        y : pd.Series
            目标变量
        
        Returns
        -------
        pd.DataFrame
            WOE编码后的特征数据框
        """
        return self.fit(binned_df, y).transform(binned_df)
    
    def get_iv_table(self) -> pd.DataFrame:
        """
        获取IV值汇总表
        
        Returns
        -------
        pd.DataFrame
            包含特征名和IV值的表格，按IV降序排列
        """
        if self.iv_table_ is None:
            raise ValueError("WOE编码器尚未拟合，请先调用 fit()")
        return self.iv_table_.copy()
    
    def get_woe_mapping(self) -> Dict:
        """
        获取WOE映射字典
        
        Returns
        -------
        Dict
            嵌套字典：{特征名: {分箱值: WOE值}}
        """
        if not self.woe_mapping_:
            raise ValueError("WOE编码器尚未拟合，请先调用 fit()")
        return self.woe_mapping_.copy()


"""
评分卡建模Pipeline

整合分箱、WOE编码、模型训练、评估等完整流程。
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from typing import List, Optional, Dict, Tuple

from .binning import NumericBinner, CategoricalBinner
from .woe import WOEEncoder
from .model import ScorecardModel
from .scaling import ScoreScaler


def calculate_ks(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    计算KS值（Kolmogorov-Smirnov统计量）
    
    Parameters
    ----------
    y_true : np.ndarray
        真实标签
    y_score : np.ndarray
        预测分数（越高表示风险越高，即违约概率）
    
    Returns
    -------
    float
        KS值
    """
    # 计算好坏样本的累积分布
    good_scores = y_score[y_true == 0]
    bad_scores = y_score[y_true == 1]
    
    if len(good_scores) == 0 or len(bad_scores) == 0:
        return 0.0
    
    # 使用所有分数点作为阈值
    all_scores = np.sort(np.unique(y_score))
    
    ks_max = 0.0
    for threshold in all_scores:
        good_cdf = (good_scores <= threshold).mean()
        bad_cdf = (bad_scores <= threshold).mean()
        ks = abs(bad_cdf - good_cdf)
        if ks > ks_max:
            ks_max = ks
    
    return ks_max


class ScorecardPipeline:
    """
    评分卡建模Pipeline
    
    整合从原始数据到评分卡的完整流程。
    """
    
    def __init__(
        self,
        numeric_features: List[str],
        categorical_features: List[str],
        target_col: str = 'default',
        n_bins: int = 5,
        iv_threshold: float = 0.02,
        test_size: float = 0.3,
        random_state: int = 42,
        pdo: float = 20,
        base_score: float = 600,
        base_odds: float = 50
    ):
        """
        初始化Pipeline
        
        Parameters
        ----------
        numeric_features : List[str]
            数值型特征列表
        categorical_features : List[str]
            类别型特征列表
        target_col : str
            目标变量列名，默认'default'
        n_bins : int
            数值型特征分箱数，默认5
        iv_threshold : float
            IV阈值，低于此值的特征将被剔除，默认0.02
        test_size : float
            测试集比例，默认0.3
        random_state : int
            随机种子，默认42
        pdo : float
            分数转换参数PDO，默认20
        base_score : float
            基准分数，默认600
        base_odds : float
            基准odds，默认50
        """
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.target_col = target_col
        self.n_bins = n_bins
        self.iv_threshold = iv_threshold
        self.test_size = test_size
        self.random_state = random_state
        
        # 初始化组件
        self.numeric_binners = {}
        self.categorical_binners = {}
        self.woe_encoder = WOEEncoder()
        self.model = ScorecardModel(random_state=random_state)
        self.scaler = ScoreScaler(pdo=pdo, base_score=base_score, base_odds=base_odds)
        
        # 存储结果
        self.selected_features = []
        self.train_data = None
        self.test_data = None
        self.train_scores = None
        self.test_scores = None
        self.metrics = {}
        self.is_fitted_ = False
    
    def fit(self, df: pd.DataFrame) -> 'ScorecardPipeline':
        """
        训练完整的评分卡模型
        
        Parameters
        ----------
        df : pd.DataFrame
            包含特征和目标变量的数据框
        
        Returns
        -------
        self
        """
        # 1. 数据划分
        print("=" * 60)
        print("步骤1: 数据划分")
        print("=" * 60)
        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )
        
        self.train_data = {'X': X_train, 'y': y_train}
        self.test_data = {'X': X_test, 'y': y_test}
        
        print(f"训练集: {len(X_train)} 样本, 违约率: {y_train.mean():.4f}")
        print(f"测试集: {len(X_test)} 样本, 违约率: {y_test.mean():.4f}")
        
        # 2. 分箱
        print("\n" + "=" * 60)
        print("步骤2: 特征分箱")
        print("=" * 60)
        
        # 数值型特征分箱
        binned_train = pd.DataFrame(index=X_train.index)
        binned_test = pd.DataFrame(index=X_test.index)
        
        for feature in self.numeric_features:
            if feature not in X_train.columns:
                print(f"警告: 特征 {feature} 不在数据中，跳过")
                continue
            
            print(f"分箱特征: {feature}")
            binner = NumericBinner(n_bins=self.n_bins, method='quantile')
            binned_train[feature] = binner.fit_transform(X_train[feature], y_train)
            binned_test[feature] = binner.transform(X_test[feature])
            self.numeric_binners[feature] = binner
        
        # 类别型特征分箱
        for feature in self.categorical_features:
            if feature not in X_train.columns:
                print(f"警告: 特征 {feature} 不在数据中，跳过")
                continue
            
            print(f"处理类别特征: {feature}")
            binner = CategoricalBinner(min_freq=0.01)
            binned_train[feature] = binner.fit_transform(X_train[feature], y_train)
            binned_test[feature] = binner.transform(X_test[feature])
            self.categorical_binners[feature] = binner
        
        # 3. WOE编码和IV计算
        print("\n" + "=" * 60)
        print("步骤3: WOE编码和IV计算")
        print("=" * 60)
        
        X_train_woe = self.woe_encoder.fit_transform(binned_train, y_train)
        X_test_woe = self.woe_encoder.transform(binned_test)
        
        # 4. 基于IV的特征筛选
        print("\n" + "=" * 60)
        print("步骤4: 基于IV的特征筛选")
        print("=" * 60)
        
        iv_table = self.woe_encoder.get_iv_table()
        print("\nIV值排序表:")
        print(iv_table.to_string(index=False))
        
        # 筛选IV >= threshold的特征
        selected_iv = iv_table[iv_table['iv'] >= self.iv_threshold]
        self.selected_features = selected_iv['feature'].tolist()
        
        print(f"\nIV阈值: {self.iv_threshold}")
        print(f"筛选前特征数: {len(iv_table)}")
        print(f"筛选后特征数: {len(self.selected_features)}")
        print(f"\n保留的特征: {', '.join(self.selected_features)}")
        
        # 应用特征筛选
        X_train_woe = X_train_woe[self.selected_features]
        X_test_woe = X_test_woe[self.selected_features]
        
        # 5. 模型训练
        print("\n" + "=" * 60)
        print("步骤5: 逻辑回归模型训练")
        print("=" * 60)
        
        self.model.fit(X_train_woe, y_train)
        
        coef_df = self.model.get_coefficients()
        print("\n模型系数:")
        print(coef_df.to_string(index=False))
        
        # 6. 模型评估
        print("\n" + "=" * 60)
        print("步骤6: 模型评估")
        print("=" * 60)
        
        # 训练集评估
        train_proba = self.model.predict_proba(X_train_woe)[:, 1]
        train_auc = roc_auc_score(y_train, train_proba)
        train_ks = calculate_ks(y_train.values, train_proba)
        
        # 测试集评估
        test_proba = self.model.predict_proba(X_test_woe)[:, 1]
        test_auc = roc_auc_score(y_test, test_proba)
        test_ks = calculate_ks(y_test.values, test_proba)
        
        self.metrics = {
            'train_auc': train_auc,
            'train_ks': train_ks,
            'test_auc': test_auc,
            'test_ks': test_ks
        }
        
        print(f"\n训练集 - AUC: {train_auc:.4f}, KS: {train_ks:.4f}")
        print(f"测试集 - AUC: {test_auc:.4f}, KS: {test_ks:.4f}")
        
        # 7. 分数转换
        print("\n" + "=" * 60)
        print("步骤7: 分数转换")
        print("=" * 60)
        
        train_log_odds = self.model.get_log_odds(X_train_woe)
        test_log_odds = self.model.get_log_odds(X_test_woe)
        
        self.train_scores = self.scaler.log_odds_to_score(train_log_odds)
        self.test_scores = self.scaler.log_odds_to_score(test_log_odds)
        
        print(f"训练集分数范围: [{self.train_scores.min():.2f}, {self.train_scores.max():.2f}]")
        print(f"测试集分数范围: [{self.test_scores.min():.2f}, {self.test_scores.max():.2f}]")
        print(f"训练集分数均值: {self.train_scores.mean():.2f}")
        print(f"测试集分数均值: {self.test_scores.mean():.2f}")
        
        self.is_fitted_ = True
        
        return self
    
    def predict_score(self, df: pd.DataFrame) -> np.ndarray:
        """
        对新数据预测分数
        
        Parameters
        ----------
        df : pd.DataFrame
            包含特征的数据框（不包含目标变量）
        
        Returns
        -------
        np.ndarray
            预测分数
        """
        if not self.is_fitted_:
            raise ValueError("Pipeline尚未训练，请先调用 fit()")
        
        # 分箱
        binned = pd.DataFrame(index=df.index)
        
        for feature, binner in self.numeric_binners.items():
            if feature in df.columns:
                binned[feature] = binner.transform(df[feature])
        
        for feature, binner in self.categorical_binners.items():
            if feature in df.columns:
                binned[feature] = binner.transform(df[feature])
        
        # WOE编码
        woe_df = self.woe_encoder.transform(binned)
        
        # 只保留选中的特征
        woe_df = woe_df[self.selected_features]
        
        # 预测
        log_odds = self.model.get_log_odds(woe_df)
        scores = self.scaler.log_odds_to_score(log_odds)
        
        return scores
    
    def get_scorecard_tables(self) -> Dict[str, pd.DataFrame]:
        """
        获取评分卡表格
        
        Returns
        -------
        Dict[str, pd.DataFrame]
            每个特征的评分卡表格
        """
        if not self.is_fitted_:
            raise ValueError("Pipeline尚未训练，请先调用 fit()")
        
        return self.scaler.get_scorecard_table(
            self.model,
            self.woe_encoder,
            self.selected_features
        )
    
    def get_score_decomposition(
        self,
        df: pd.DataFrame,
        n_samples: int = 5
    ) -> pd.DataFrame:
        """
        获取样本的分数拆解
        
        Parameters
        ----------
        df : pd.DataFrame
            包含特征的数据框
        n_samples : int
            要展示的样本数量，默认5
        
        Returns
        -------
        pd.DataFrame
            分数拆解表
        """
        if not self.is_fitted_:
            raise ValueError("Pipeline尚未训练，请先调用 fit()")
        
        # 随机选择样本
        if len(df) > n_samples:
            sample_indices = np.random.choice(
                df.index,
                size=n_samples,
                replace=False
            )
        else:
            sample_indices = df.index
        
        # 分箱和WOE编码
        binned = pd.DataFrame(index=df.loc[sample_indices].index)
        
        for feature, binner in self.numeric_binners.items():
            if feature in df.columns:
                binned[feature] = binner.transform(df.loc[sample_indices, feature])
        
        for feature, binner in self.categorical_binners.items():
            if feature in df.columns:
                binned[feature] = binner.transform(df.loc[sample_indices, feature])
        
        woe_df = self.woe_encoder.transform(binned)
        woe_df = woe_df[self.selected_features]
        
        # 获取分数拆解
        decomposition = self.scaler.decompose_score(
            self.model,
            self.woe_encoder,
            woe_df,
            None  # 已经通过sample_indices筛选了
        )
        
        return decomposition


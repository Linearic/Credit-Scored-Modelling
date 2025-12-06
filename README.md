# 信用评分卡建模工程

一个完整的信用评分卡（Scorecard）建模Python工程，使用传统的 **Logistic 回归 + 分箱（Binning）+ WOE 编码 + 分数刻度转换** 方法。

## 项目结构

```
.
├── src/
│   ├── __init__.py
│   ├── main.py                    # 主入口脚本
│   ├── data_generator.py           # 合成数据生成
│   └── scorecard/
│       ├── __init__.py
│       ├── binning.py              # 分箱模块
│       ├── woe.py                  # WOE/IV计算与编码
│       ├── model.py                # Logistic回归模型
│       ├── scaling.py              # 分数刻度转换
│       └── pipeline.py            # 完整建模流程
└── README.md
```

## 环境要求

- Python 3.7+
- 主要依赖：
  - `pandas`
  - `numpy`
  - `scikit-learn`
  - `matplotlib`（可选，用于可视化）

## 安装依赖

```bash
pip install pandas numpy scikit-learn matplotlib
```

## 使用方法

### 快速开始

直接运行主脚本：

```bash
python src/main.py
```

这将执行完整的建模流程：
1. 生成合成信用数据（50,000个样本）
2. 特征分箱（数值型5箱，类别型保持原样）
3. WOE编码和IV计算
4. 基于IV的特征筛选（IV >= 0.02）
5. 逻辑回归模型训练
6. 模型评估（AUC、KS）
7. 分数转换和评分卡生成
8. 输出关键结果

### 代码示例

```python
from src.data_generator import generate_synthetic_credit_data
from src.scorecard.pipeline import ScorecardPipeline

# 1. 生成数据
df = generate_synthetic_credit_data(n_samples=50000, random_state=42)

# 2. 定义特征类型
numeric_features = ['age', 'monthly_income', 'utilization_ratio', ...]
categorical_features = ['gender', 'marital_status', 'city_tier', ...]

# 3. 构建Pipeline
pipeline = ScorecardPipeline(
    numeric_features=numeric_features,
    categorical_features=categorical_features,
    target_col='default',
    n_bins=5,
    iv_threshold=0.02
)

# 4. 训练
pipeline.fit(df)

# 5. 预测新数据
new_scores = pipeline.predict_score(new_df)

# 6. 获取评分卡表格
scorecard_tables = pipeline.get_scorecard_tables()
```

## 核心模块说明

### 1. data_generator.py
- 生成包含20+特征的合成信用数据
- 通过隐藏逻辑回归模型生成违约标签，确保特征与违约有真实相关性
- 违约率可控制在5%-20%之间

### 2. binning.py
- `NumericBinner`: 数值型变量分箱（等频/等距）
- `CategoricalBinner`: 类别型变量处理（可选合并低频类别）

### 3. woe.py
- `WOEEncoder`: WOE编码和IV计算
- 标准公式：WOE = ln(Good% / Bad%)，IV = Σ(Good% - Bad%) * WOE

### 4. model.py
- `ScorecardModel`: 基于sklearn的LogisticRegression封装
- 支持概率预测、log-odds计算、系数查看

### 5. scaling.py
- `ScoreScaler`: 分数刻度转换
- 将log-odds转换为分数：Score = offset + factor * log_odds
- 支持按特征维度拆分得分

### 6. pipeline.py
- `ScorecardPipeline`: 整合完整建模流程
- 自动完成数据划分、分箱、WOE编码、特征筛选、模型训练、评估等步骤

## 输出结果

运行 `main.py` 后会输出：

1. **IV值排序表**：各特征的信息价值（Information Value）
2. **模型系数表**：逻辑回归模型的系数
3. **模型评估指标**：训练集和测试集的AUC、KS值
4. **评分卡表格**：每个特征每个分箱对应的WOE和分数
5. **分数拆解示例**：展示样本的总分如何由各特征贡献组成
6. **分数分布统计**：好客/坏客的分数分布情况

## 参数说明

### ScorecardPipeline 主要参数

- `n_bins`: 数值型特征分箱数，默认5
- `iv_threshold`: IV阈值，低于此值的特征将被剔除，默认0.02
- `test_size`: 测试集比例，默认0.3
- `pdo`: Points to Double the Odds，默认20
- `base_score`: 基准分数，默认600
- `base_odds`: 基准odds（好:坏比例），默认50

## 扩展建议

- 引入真实数据：替换 `data_generator.py` 中的数据加载逻辑
- 改进分箱策略：在 `binning.py` 中添加卡方分箱、最优分箱等
- 特征工程：添加特征交互、多项式特征等
- 模型优化：尝试正则化、特征选择等
- 可视化：添加ROC曲线、KS曲线、分数分布图等

## 注意事项

- 本工程使用合成数据，仅用于教学和演示目的
- 实际应用中需要根据业务需求调整分箱策略、IV阈值等参数
- 建议在生产环境中添加模型监控、A/B测试等机制

## 许可证

本项目仅供学习和研究使用。


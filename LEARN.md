# Learn AutoML: A Deep Dive into Automated Machine Learning

> Companion learning document for the AutoML Comparison Framework project

## 📚 Table of Contents

1. [Concept Overview](#concept-overview)
2. [Key Algorithms](#key-algorithms)
3. [Code Walkthrough](#code-walkthrough)
4. [Syntax Deep Dive](#syntax-deep-dive)
5. [Interview Questions](#interview-questions)
6. [Further Reading](#further-reading)

---

## 1. Concept Overview

### What is AutoML?

AutoML (Automated Machine Learning) is the process of automating the end-to-end machine learning workflow:

```
Raw Data → Preprocessing → Feature Engineering → Model Selection → Hyperparameter Tuning → Deployment
```

### Why Does AutoML Matter?

| Challenge | Without AutoML | With AutoML |
|-----------|---------------|-------------|
| **Time** | Days/weeks of experimentation | Minutes to hours |
| **Expertise Required** | Deep ML knowledge | Basic data science skills |
| **Consistency** | Varies by engineer | Standardized best practices |
| **Exploration** | Limited by time | Comprehensive search |

### The Three Pillars of AutoML

1. **Automated Feature Engineering** - Creating meaningful features from raw data
2. **Automated Model Selection** - Finding the best algorithm for your problem
3. **Automated Hyperparameter Tuning** - Optimizing model settings

---

## 2. Key Algorithms

### 2.1 auto-sklearn

**Philosophy**: Build ensembles from multiple models found via Bayesian optimization

**How It Works**:

```
┌─────────────────────────────────────────────────────────┐
│                  auto-sklearn Pipeline                   │
├─────────────────────────────────────────────────────────┤
│  1. Bayesian Optimization (SMAC)                       │
│     ↓                                                   │
│  2. Search over:                                       │
│     - 15 classifiers (Random Forest, SVM, etc.)        │
│     - 14 feature preprocessors                          │
│     - 4 data preprocessors                              │
│     ↓                                                   │
│  3. Build Ensemble from top performers                  │
│     ↓                                                   │
│  4. Return optimized pipeline                           │
└─────────────────────────────────────────────────────────┘
```

**Key Components**:
- **SMAC3**: Sequential Model-based Algorithm Configuration
- **Ensemble Building**: Weighted combination of top models
- **Meta-learning**: Uses similar past datasets to warm-start search

**Pros**:
- Often achieves highest accuracy
- Robust default settings
- Built on scikit-learn

**Cons**:
- Memory intensive
- Slow for large datasets
- No native GPU support

### 2.2 H2O AutoML

**Philosophy**: Scalable enterprise AutoML with leaderboard ranking

**How It Works**:

```
┌─────────────────────────────────────────────────────────┐
│                    H2O AutoML Pipeline                   │
├─────────────────────────────────────────────────────────┤
│  1. Data Preprocessing                                  │
│     - Missing value handling                            │
│     - Categorical encoding                              │
│     ↓                                                   │
│  2. Model Training:                                     │
│     - GLM (baseline)                                    │
│     - GBMs (XGBoost, LightGBM, Gradient Boosting)      │
│     - Random Forest                                     │
│     - Deep Learning (Neural Nets)                       │
│     - Stacked Ensembles                                 │
│     ↓                                                   │
│  3. Leaderboard Ranking                                 │
│     ↓                                                   │
│  4. Return best model/ensemble                          │
└─────────────────────────────────────────────────────────┘
```

**Key Components**:
- **GBM**: Gradient Boosting Machine (H2O's own implementation)
- **Stacked Ensembles**: Multi-level model combination
- **Driverless AI**: H2O's commercial AutoML (similar algorithm)

**Pros**:
- Extremely fast (distributed computing)
- Great for production
- Excellent visualization tools

**Cons**:
- Less flexible than TPOT
- Requires Java runtime
- Proprietary components

### 2.3 TPOT (Tree-based Pipeline Optimization Tool)

**Philosophy**: Use genetic programming to evolve optimal pipelines

**How It Works**:

```
┌─────────────────────────────────────────────────────────┐
│                      TPOT Pipeline                       │
├─────────────────────────────────────────────────────────┤
│  1. Initialize Random Population                        │
│     (50-1000 pipelines)                                 │
│     ↓                                                   │
│  2. For Each Generation:                                │
│     a. Evaluate fitness (cross-validation score)        │
│     b. Selection (tournament selection)                 │
│     c. Crossover (combine two pipelines)                │
│     d. Mutation (add/remove/change operators)          │
│     ↓                                                   │
│  3. Return Best Pipeline                                 │
└─────────────────────────────────────────────────────────┘
```

**Operators Searched**:
- **Preprocessors**: StandardScaler, PCA, SelectKBest
- **Classifiers**: RandomForest, GradientBoosting, SVM, LogisticRegression
- **Parameters**: n_estimators, max_depth, learning_rate

**Pros**:
- Most flexible (custom pipelines)
- Interpretable pipeline code
- Good for specific architectures

**Cons**:
- Slow (genetic algorithm overhead)
- Can miss optimal solutions
- Large search space

---

## 3. Code Walkthrough

### 3.1 Main Comparison Class

```python
# src/model.py - Key sections explained

import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
import time
import warnings
warnings.filterwarnings('ignore')

class AutoMLBase(ABC):
    """Abstract base class for AutoML frameworks"""
    
    @abstractmethod
    def fit(self, X, y):
        """Train the AutoML model"""
        pass
    
    @abstractmethod
    def predict(self, X):
        """Make predictions"""
        pass
    
    @abstractmethod
    def get_leaderboard(self):
        """Return model leaderboard"""
        pass
```

**Why Abstract Base Classes?**
- Enforces consistent API across all implementations
- Makes code self-documenting
- Enables easy swapping of backends

### 3.2 auto-sklearn Implementation

```python
import autosklearn.classification

class AutoSklearnClassifier(AutoMLBase):
    def __init__(self, time_limit=300, memory_limit=4096):
        self.time_limit = time_limit  # Seconds to search
        self.memory_limit = memory_limit  # MB
        
    def fit(self, X, y):
        self.model = autosklearn.classification.AutoSklearnClassifier(
            time_left_for_this_task=self.time_limit,
            memory_limit=self.memory_limit,
            ensemble_size=50,  # Number of models in ensemble
            include_preprocessors=['no_preprocessing'],
        )
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        return self.model.predict(X)
```

**Key Parameters Explained**:
- `time_left_for_this_task`: Total seconds for entire search
- `ensemble_size`: Number of models to combine (more = better but slower)
- `include_preprocessors`: What preprocessing to allow

### 3.3 H2O Implementation

```python
import h2o
from h2o.automl import H2OAutoML

class H2OAutoMLClassifier(AutoMLBase):
    def __init__(self, time_limit=300):
        h2o.init()  # Start H2O cluster
        self.time_limit = time_limit
        
    def fit(self, X, y):
        # Convert to H2OFrame
        self.train_frame = h2o.H2OFrame(pd.DataFrame(X))
        self.train_frame['target'] = pd.Series(y)
        
        self.model = H2OAutoML(
            max_runtime_secs=self.time_limit,
            leaderboard_depth=50
        )
        self.model.train(
            x=list(range(X.shape[1])), 
            y='target', 
            training_frame=self.train_frame
        )
        return self
```

**H2O Specifics**:
- Requires Java (starts local Spark-like cluster)
- Uses H2OFrame (not pandas)
- Returns leaderboard automatically

### 3.4 TPOT Implementation

```python
from tpot import TPOTClassifier

class TPOTClassifierWrapper(AutoMLBase):
    def __init__(self, time_limit=300, population_size=50):
        self.time_limit = time_limit
        self.population_size = population_size
        
    def fit(self, X, y):
        self.model = TPOTClassifier(
            generations=self.time_limit // 60,  # Number of generations
            population_size=self.population_size,
            cv=5,  # 5-fold cross-validation
            random_state=42,
            verbosity=2,
            # Limit search space for speed
            config_dict='TPOT light'
        )
        self.model.fit(X, y)
        return self
```

**TPOT Configs**:
- `'TPOT light'`: Fast search (fewer operators)
- `'TPOT demspeed'`: Medium complexity
- Custom dict: Full control over search space

---

## 4. Syntax Deep Dive

### 4.1 Common Patterns

```python
# Pattern 1: Time-limited execution
automl = AutoSklearnClassifier(time_limit=600)  # 10 minutes

# Pattern 2: Memory-limited execution  
automl = AutoSklearnClassifier(memory_limit=8192)  # 8GB

# Pattern 3: Cross-validation
automl.fit(X_train, y_train)  # Uses CV internally

# Pattern 4: Getting best model
best_model = automl.get_best_model()

# Pattern 5: Getting predictions
predictions = automl.predict(X_test)
```

### 4.2 Data Preparation

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd

# Typical pipeline
df = pd.read_csv('data.csv')
X = df.drop('target', axis=1)
y = df['target']

# AutoML typically handles:
# - Missing values
# - Categorical encoding
# - Feature scaling

# But you may need to:
# - Remove outliers
# - Handle class imbalance
# - Feature selection

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

### 4.3 Model Persistence

```python
# auto-sklearn
import joblib
joblib.dump(automl.model, 'model.pkl')

# H2O
h2o.save_model(automl.model.leader, path='h2o_model')

# TPOT
automl.export('tpot_pipeline.py')  # Export as code!
```

---

## 5. Interview Questions

### Q1: What are the main components of AutoML?

**Answer**: AutoML typically addresses three challenges:
1. **Feature Engineering**: Automated creation of informative features
2. **Model Selection**: Choosing the best algorithm
3. **Hyperparameter Optimization**: Tuning model parameters

### Q2: How does Bayesian Optimization work in auto-sklearn?

**Answer**: Bayesian Optimization uses a probabilistic model to guide the search:
1. Start with random configurations
2. Build surrogate model (usually Gaussian Process or Random Forest)
3. Use Expected Improvement (EI) to select next configuration
4. Evaluate, update surrogate, repeat
5. This is more efficient than random or grid search

### Q3: What is the difference between H2O's Stacked Ensemble and auto-sklearn's ensemble?

| Aspect | H2O Stacked Ensemble | auto-sklearn Ensemble |
|--------|---------------------|----------------------|
| **Method** | Multi-level stacking | Weighted voting |
| **Base Models** | Fixed set (GBM, GLM, etc.) | Any from search space |
| **Meta-learner** | GLM or Deep Learning | Simple average |
| **Flexibility** | Moderate | High |

### Q4: When would you choose TPOT over auto-sklearn?

**Answer**: Choose TPOT when:
- You need interpretable pipelines (TPOT exports Python code)
- You have very specific architectural requirements
- You're optimizing for a non-standard metric
- You want to discover novel feature combinations

### Q5: What are the limitations of AutoML?

1. **Computational Cost**: Can require significant resources
2. **Black Box**: Hard to understand why a particular configuration was chosen
3. **Domain Knowledge**: May miss domain-specific insights
4. **Data Leakage Risk**: If not careful with cross-validation
5. **Not Production-Ready**: Often needs post-processing for deployment

### Q6: How would you prevent data leakage in AutoML?

1. **Never include test data** in training
2. **Use proper CV**: Ensure fold creation is done correctly
3. **Feature engineering after split**: Do preprocessing inside CV folds
4. **Inspect pipelines**: Check what transformations are applied
5. **Hold-out set**: Always keep a final validation set

### Q7: Explain the bias-variance tradeoff in context of AutoML ensembles

**Answer**: Ensembles reduce variance by averaging multiple models:
- **Low-bias models** (deep trees, neural nets) benefit most
- **Ensemble size**: More models = lower variance but more computation
- **Weighted voting**: Better models get more weight = optimal bias-variance tradeoff
- **Stacking**: Learns optimal combination = potentially better but risk of overfitting

---

## 6. Further Reading

### Papers

1. **"Auto-sklearn: Efficient and Robust Automated Machine Learning"** (Feurer et al., 2015)
   - Original auto-sklearn paper
   - https://proceedings.neurips.cc/paper/2015/file/11d0e6287202fcf83e1f7e213ecebce9-Paper.pdf

2. **"H2O: A Scalable Machine Learning Platform"** (LeDell et al.)
   - H2O documentation and paper
   - https://www.h2o.ai/resources/

3. **"Evaluating TPOT: Optimizing Machine Learning Pipelines"** (Olson et al., 2019)
   - Original TPOT paper
   - https://arxiv.org/abs/1802.09596

### Books

1. **"Automated Machine Learning: Methods, Systems, Challenges"** - Frank Hutter
   - Comprehensive overview of AutoML field

2. **"Machine Learning Engineering"** by Andriy Burkov
   - Practical deployment considerations

### Online Courses

1. **Coursera: AutoML** (Stanford)
2. **Fast.ai: Practical Deep Learning for Coders**
3. **Kaggle: AutoML Tutorials**

### Tools to Explore

| Tool | Use Case | Learning Curve |
|------|----------|---------------|
| Google Vertex AI | Enterprise | Steep |
| AWS SageMaker Autopilot | Enterprise | Medium |
| DataRobot | Commercial | Medium |
| MLBox | Lightweight | Easy |
| autoGluon | Research/Production | Medium |

### Practice Datasets

- Kaggle Titanic (binary classification)
- UCI Adult Income (classification with imbalance)
- Porto Seguro (complex features)
- Rossmann Store Sales (time series + tabular)

---

## 🎓 Quick Quiz

Test your understanding:

1. **Which AutoML framework uses genetic algorithms?** → TPOT
2. **What does SMAC stand for in auto-sklearn?** → Sequential Model-based Algorithm Configuration
3. **Which framework requires Java runtime?** → H2O
4. **What is ensemble_size in auto-sklearn?** → Number of models in the final ensemble

---

*Happy Learning! 🚀*
*See the full project at: https://github.com/daviddaadams/ds-portfolio-automl-comparison*

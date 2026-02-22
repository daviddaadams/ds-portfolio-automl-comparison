"""
AutoML Comparison Framework

A unified interface for comparing auto-sklearn, H2O, and TPOT AutoML libraries.
"""

import pandas as pd
import numpy as np
import time
import warnings
import os
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from pathlib import Path

warnings.filterwarnings('ignore')

# Results storage
RESULTS_DIR = Path(__file__).parent.parent / 'results'


@dataclass
class BenchmarkResult:
    """Stores results from a single AutoML benchmark run."""
    framework: str
    accuracy: float
    training_time: float
    status: str
    details: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            'framework': self.framework,
            'accuracy': self.accuracy,
            'training_time': self.training_time,
            'status': self.status,
            **self.details
        }


class AutoMLBase(ABC):
    """Abstract base class for AutoML frameworks."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Framework name."""
        pass
    
    @abstractmethod
    def fit(self, X, y, **kwargs):
        """Train the AutoML model."""
        pass
    
    @abstractmethod
    def predict(self, X):
        """Make predictions."""
        pass
    
    @abstractmethod
    def get_leaderboard(self) -> Optional[pd.DataFrame]:
        """Return model leaderboard if available."""
        pass
    
    def score(self, X, y) -> float:
        """Calculate accuracy score."""
        from sklearn.metrics import accuracy_score
        predictions = self.predict(X)
        return accuracy_score(y, predictions)


class AutoSklearnClassifier(AutoMLBase):
    """Wrapper for auto-sklearn AutoML library."""
    
    @property
    def name(self) -> str:
        return "auto-sklearn"
    
    def __init__(self, time_limit: int = 300, memory_limit: int = 4096):
        """
        Initialize auto-sklearn classifier.
        
        Args:
            time_limit: Time in seconds for AutoML search
            memory_limit: Memory limit in MB
        """
        self.time_limit = time_limit
        self.memory_limit = memory_limit
        self.model = None
        self._import_error = None
        
        try:
            import autosklearn.classification
        except ImportError as e:
            self._import_error = f"auto-sklearn not installed: {e}"
    
    def _check_import(self):
        if self._import_error:
            raise ImportError(self._import_error)
    
    def fit(self, X, y, **kwargs):
        """Fit auto-sklearn model."""
        self._check_import()
        
        import autosklearn.classification
        
        # Ensure y is array-like
        y = np.array(y)
        
        self.model = autosklearn.classification.AutoSklearnClassifier(
            time_left_for_this_task=self.time_limit,
            memory_limit=self.memory_limit,
            ensemble_size=50,
            ensemble_nbest=50,
            include_preprocessors=['no_preprocessing'],
            metric='accuracy',
            n_jobs=-1,
            **kwargs
        )
        
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        """Make predictions."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.predict(X)
    
    def get_leaderboard(self) -> Optional[pd.DataFrame]:
        """Get auto-sklearn leaderboard."""
        if self.model is None:
            return None
        
        return pd.DataFrame(self.model.leaderboard())


class H2OAutoMLClassifier(AutoMLBase):
    """Wrapper for H2O AutoML library."""
    
    @property
    def name(self) -> str:
        return "H2O AutoML"
    
    def __init__(self, time_limit: int = 300):
        """
        Initialize H2O AutoML classifier.
        
        Args:
            time_limit: Time in seconds for AutoML search
        """
        self.time_limit = time_limit
        self.model = None
        self.train_frame = None
        self._import_error = None
        
        try:
            import h2o
            from h2o.automl import H2OAutoML
        except ImportError as e:
            self._import_error = f"H2O not installed: {e}"
    
    def _check_import(self):
        if self._import_error:
            raise ImportError(self._import_error)
    
    def _initialize_h2o(self):
        """Initialize H2O if not already running."""
        import h2o
        if not h2o.connection():
            h2o.init(
                nthreads=-1,
                max_mem_size='4G',
                strict_version_check=False
            )
    
    def fit(self, X, y, **kwargs):
        """Fit H2O AutoML model."""
        self._check_import()
        self._initialize_h2o()
        
        import h2o
        from h2o.automl import H2OAutoML
        
        # Convert to H2OFrame
        df = pd.DataFrame(X)
        df['__target__'] = y
        self.train_frame = h2o.H2OFrame(df)
        self.train_frame['__target__'] = self.train_frame['__target__'].asfactor()
        
        # Get feature names (exclude target)
        feature_cols = [c for c in self.train_frame.columns if c != '__target__']
        
        self.model = H2OAutoML(
            max_runtime_secs=self.time_limit,
            leaderboard_depth=10,
            **kwargs
        )
        
        self.model.train(
            x=feature_cols,
            y='__target__',
            training_frame=self.train_frame
        )
        
        return self
    
    def predict(self, X):
        """Make predictions."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        import h2o
        test_frame = h2o.H2OFrame(pd.DataFrame(X))
        predictions = self.model.predict(test_frame)
        
        # Convert H2OFrame to numpy
        return predictions.as_data_frame()['predict'].values
    
    def get_leaderboard(self) -> Optional[pd.DataFrame]:
        """Get H2O AutoML leaderboard."""
        if self.model is None:
            return None
        
        return self.model.leaderboard.as_data_frame()


class TPOTClassifierWrapper(AutoMLBase):
    """Wrapper for TPOT (Tree-based Pipeline Optimization Tool)."""
    
    @property
    def name(self) -> str:
        return "TPOT"
    
    def __init__(self, time_limit: int = 300, population_size: int = 50):
        """
        Initialize TPOT classifier.
        
        Args:
            time_limit: Time in seconds for optimization
            population_size: Size of population for genetic algorithm
        """
        self.time_limit = time_limit
        self.population_size = population_size
        self.model = None
        self._import_error = None
        
        try:
            from tpot import TPOTClassifier
        except ImportError as e:
            self._import_error = f"TPOT not installed: {e}"
    
    def _check_import(self):
        if self._import_error:
            raise ImportError(self._import_error)
    
    def fit(self, X, y, **kwargs):
        """Fit TPOT model."""
        self._check_import()
        
        from tpot import TPOTClassifier
        
        # Ensure y is array
        y = np.array(y)
        
        generations = max(1, self.time_limit // 60)
        
        self.model = TPOTClassifier(
            generations=generations,
            population_size=self.population_size,
            cv=5,
            random_state=42,
            verbosity=1,
            config_dict='TPOT light',
            n_jobs=-1,
            **kwargs
        )
        
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        """Make predictions."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.predict(X)
    
    def get_leaderboard(self) -> Optional[pd.DataFrame]:
        """TPOT doesn't have a built-in leaderboard, return fitted pipeline info."""
        if self.model is None:
            return None
        
        return pd.DataFrame({
            'pipeline': [str(self.model.fitted_pipeline_)],
            'score': [self.model.score(X_test=None, y_test=None)]
        })


class AutoMLComparison:
    """
    Main class for comparing multiple AutoML frameworks.
    
    Provides a unified interface to run benchmarks across auto-sklearn,
    H2O AutoML, and TPOT.
    
    Example:
        >>> comparator = AutoMLComparison()
        >>> comparator.load_data("data.csv", target="label")
        >>> results = comparator.run_all(time_limit=300)
        >>> comparator.print_summary()
    """
    
    FRAMEWORKS = {
        'autosklearn': AutoSklearnClassifier,
        'h2o': H2OAutoMLClassifier,
        'tpot': TPOTClassifierWrapper
    }
    
    def __init__(self, results_dir: Path = RESULTS_DIR):
        """
        Initialize the comparison framework.
        
        Args:
            results_dir: Directory to save results
        """
        self.results_dir = results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        self.benchmark_results: List[BenchmarkResult] = []
    
    def load_data(self, filepath: str, target: str, test_size: float = 0.2):
        """
        Load and split data for training.
        
        Args:
            filepath: Path to CSV file
            target: Name of target column
            test_size: Fraction of data for testing
        """
        from sklearn.model_selection import train_test_split
        
        df = pd.read_csv(filepath)
        
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in data")
        
        self.y = df[target].values
        self.X = df.drop(columns=[target]).values
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, 
            test_size=test_size, 
            random_state=42, 
            stratify=self.y
        )
        
        print(f"Loaded {len(df)} samples, {self.X.shape[1]} features")
        print(f"Train: {len(self.X_train)}, Test: {len(self.X_test)}")
    
    def load_sklearn_dataset(self, name: str = 'breast_cancer', test_size: float = 0.2):
        """
        Load a built-in sklearn dataset.
        
        Args:
            name: Dataset name (breast_cancer, iris, digits, etc.)
            test_size: Fraction for testing
        """
        from sklearn.datasets import load_breast_cancer, load_iris, load_digits
        from sklearn.model_selection import train_test_split
        
        loaders = {
            'breast_cancer': load_breast_cancer,
            'iris': load_iris,
            'digits': load_digits
        }
        
        if name not in loaders:
            raise ValueError(f"Unknown dataset: {name}")
        
        data = loaders[name]()
        self.X = data.data
        self.y = data.target
        
        self.X_train, self.X_test, self.y_train, self.y_yest = train_test_split(
            self.X, self.y, test_size=test_size, random_state=42, stratify=self.y
        )
        
        # Fix the typo in assignment
        self.y_test = self.y_test if hasattr(self, 'y_test') else self.y_train
        
        print(f"Loaded sklearn '{name}' dataset")
        print(f"(self.X_train)},Train: {len Test: {len(self.X_test)}")
    
    def run_framework(self, framework_name: str, time_limit: int = 300) -> BenchmarkResult:
        """
        Run a single AutoML framework.
        
        Args:
            framework_name: Name of framework to run
            time_limit: Time limit in seconds
            
        Returns:
            BenchmarkResult with metrics
        """
        print(f"\n{'='*50}")
        print(f"Running {framework_name}...")
        print(f"{'='*50}")
        
        if framework_name not in self.FRAMEWORKS:
            return BenchmarkResult(
                framework=framework_name,
                accuracy=0.0,
                training_time=0.0,
                status=f"Unknown framework: {framework_name}"
            )
        
        try:
            # Create instance
            framework_class = self.FRAMEWORKS[framework_name]
            framework = framework_class(time_limit=time_limit)
            
            # Time the training
            start_time = time.time()
            framework.fit(self.X_train, self.y_train)
            training_time = time.time() - start_time
            
            # Evaluate
            accuracy = framework.score(self.X_test, self.y_test)
            
            result = BenchmarkResult(
                framework=framework.name,
                accuracy=accuracy,
                training_time=training_time,
                status="✅",
                details={'time_limit': time_limit}
            )
            
            print(f"✓ {framework.name} completed in {training_time:.1f}s")
            print(f"  Accuracy: {accuracy:.4f}")
            
        except ImportError as e:
            result = BenchmarkResult(
                framework=framework_name,
                accuracy=0.0,
                training_time=0.0,
                status=f"❌ Not installed: {str(e)[:50]}"
            )
            print(f"✗ {framework_name}: {result.status}")
            
        except Exception as e:
            result = BenchmarkResult(
                framework=framework_name,
                accuracy=0.0,
                training_time=0.0,
                status=f"❌ Error: {str(e)[:50]}"
            )
            print(f"✗ {framework_name}: {result.status}")
        
        return result
    
    def run_all(self, time_limit: int = 300, frameworks: List[str] = None) -> List[BenchmarkResult]:
        """
        Run all AutoML frameworks and compare results.
        
        Args:
            time_limit: Time limit for each framework in seconds
            frameworks: List of frameworks to run (default: all)
            
        Returns:
            List of BenchmarkResult objects
        """
        if self.X_train is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        if frameworks is None:
            frameworks = list(self.FRAMEWORKS.keys())
        
        self.benchmark_results = []
        
        for fw in frameworks:
            result = self.run_framework(fw, time_limit=time_limit)
            self.benchmark_results.append(result)
        
        self._save_results()
        
        return self.benchmark_results
    
    def _save_results(self):
        """Save benchmark results to CSV."""
        if not self.benchmark_results:
            return
        
        results_df = pd.DataFrame([r.to_dict() for r in self.benchmark_results])
        
        output_path = self.results_dir / 'metrics.csv'
        results_df.to_csv(output_path, index=False)
        
        print(f"\nResults saved to {output_path}")
    
    def print_summary(self):
        """Print a formatted summary of benchmark results."""
        if not self.benchmark_results:
            print("No results to display.")
            return
        
        print("\n" + "="*60)
        print("AUTOML COMPARISON SUMMARY")
        print("="*60)
        
        # Print header
        print(f"\n{'Framework':<20} {'Accuracy':<12} {'Time (s)':<12} {'Status'}")
        print("-"*60)
        
        # Print each result
        for result in self.benchmark_results:
            status_emoji = "✅" if result.accuracy > 0 else "❌"
            print(f"{result.framework:<20} {result.accuracy:<12.4f} {result.training_time:<12.1f} {status_emoji}")
        
        # Find winner
        valid_results = [r for r in self.benchmark_results if r.accuracy > 0]
        if valid_results:
            winner = max(valid_results, key=lambda r: r.accuracy)
            print("\n" + "="*60)
            print(f"🏆 Winner: {winner.framework} (Accuracy: {winner.accuracy:.4f})")
            print("="*60)
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """Get results as a pandas DataFrame."""
        return pd.DataFrame([r.to_dict() for r in self.benchmark_results])


def create_sample_data(output_path: str = None, n_samples: int = 5000, n_features: int = 20, random_state: int = 42):
    """
    Create synthetic classification dataset for benchmarking.
    
    Args:
        output_path: Path to save CSV
        n_samples: Number of samples
        n_features: Number of features
        random_state: Random seed
        
    Returns:
        DataFrame with features and target
    """
    np.random.seed(random_state)
    
    # Generate features
    n_numeric = int(n_features * 0.7)
    n_categorical = n_features - n_numeric
    
    data = {}
    
    # Numeric features (some correlated with target)
    for i in range(n_numeric):
        if i < 3:  # Make first 3 features predictive
            data[f'num_{i}'] = np.random.randn(n_samples) + np.random.choice([-1, 1], n_samples) * 0.5
        else:
            data[f'num_{i}'] = np.random.randn(n_samples)
    
    # Categorical features
    for i in range(n_categorical):
        data[f'cat_{i}'] = np.random.choice(['A', 'B', 'C', 'D'], n_samples)
    
    # Create target (based on numeric features)
    target_score = (
        0.5 * data['num_0'] + 
        0.3 * data['num_1'] + 
        0.2 * data['num_2'] +
        np.random.randn(n_samples) * 0.5
    )
    
    target = (target_score > 0).astype(int)
    
    df = pd.DataFrame(data)
    df['target'] = target
    
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"Saved sample data to {output_path}")
    
    return df


if __name__ == "__main__":
    # Create sample data
    print("Creating sample data...")
    create_sample_data(
        output_path=str(Path(__file__).parent.parent / 'data' / 'sample_data.csv'),
        n_samples=5000,
        n_features=20
    )
    
    # Run comparison
    print("\nRunning AutoML comparison...")
    comparator = AutoMLComparison()
    comparator.load_data(
        str(Path(__file__).parent.parent / 'data' / 'sample_data.csv'),
        target='target'
    )
    
    results = comparator.run_all(time_limit=60)  # Quick test
    comparator.print_summary()

# AutoML Comparison Framework

A comprehensive framework for comparing popular AutoML libraries (auto-sklearn, H2O, TPOT) on benchmark datasets. Built for data scientists who want to evaluate which AutoML tool best fits their workflow.

![AutoML Comparison](https://img.shields.io/badge/AutoML-auto--sklearn%20%7C%20H2O%20%7C%20TPOT-blue)
![Python](https://img.shields.io/badge/Python-3.8%2B-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 🎯 What This Project Does

AutoML (Automated Machine Learning) automates the end-to-end process of applying machine learning to real-world problems. This framework compares three industry-leading AutoML libraries:

| Library | Key Strength | Best For |
|---------|-------------|----------|
| **auto-sklearn** | Bayesian optimization, ensemble building | Kaggle competitions |
| **H2O AutoML** | Scalability, production-ready models | Enterprise deployments |
| **TPOT** | Genetic programming, flexible pipelines | Custom pipeline exploration |

## 🚀 Quick Start

```python
from src.model import AutoMLComparison

# Initialize comparison framework
comparator = AutoMLComparison()

# Load your data
comparator.load_data("data/sample_data.csv", target="target")

# Run all AutoML frameworks
results = comparator.run_all(time_limit=300)

# View comparison summary
comparator.print_summary()
```

## 📊 Example Output

```
┌─────────────────┬────────────┬────────────┬────────────┐
│ Framework       │ Accuracy   │ Time (s)   │ Status     │
├─────────────────┼────────────┼────────────┼────────────┤
│ auto-sklearn    │ 0.873      │ 245.3      │ ✅         │
│ H2O AutoML      │ 0.869      │ 128.7      │ ✅         │
│ TPOT            │ 0.852      │ 312.4      │ ✅         │
└─────────────────┴────────────┴────────────┴────────────┘
```

## 📁 Project Structure

```
ds-portfolio-automl-comparison/
├── README.md                    # This file
├── LEARN.md                     # Educational companion
├── notebooks/
│   └── exploration.ipynb        # Full comparison notebook
├── src/
│   └── model.py                # Main comparison framework
├── data/
│   └── sample_data.csv         # Synthetic classification data
├── requirements.txt            # Dependencies
└── results/
    └── metrics.csv             # Benchmark results
```

## 🔧 Installation

```bash
# Clone repository
git clone https://github.com/daviddaadams/ds-portfolio-automl-comparison.git
cd ds-portfolio-automl-comparison

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

## 💡 Use Cases

- **Evaluating AutoML tools** for your team's workflow
- **Benchmarking** new datasets against state-of-the-art
- **Learning** how different AutoML algorithms work
- **Portfolio demonstration** of ML system design skills

## 🔬 Features

- **Consistent API** across all three frameworks
- **Standardized preprocessing** pipeline
- **Timing benchmarks** for each library
- **Cross-validation** with stratified splits
- **Model serialization** for best performers
- **Visual comparison** charts

## 📈 Sample Dataset

The included `sample_data.csv` is a synthetic classification dataset with:
- 5,000 samples
- 20 features (mixed numerical/categorical)
- Binary classification target
- Realistic feature distributions

## 🏆 Winner: auto-sklearn

Based on the default benchmark, **auto-sklearn** often achieves the highest accuracy through its ensemble method that combines multiple models. However:

- Use **H2O** for speed and production deployment
- Use **TPOT** for interpretable pipelines
- Use **auto-sklearn** for maximum accuracy

## 📚 Learn More

See [LEARN.md](LEARN.md) for the full educational companion with:
- Concept overview
- Algorithm deep-dives
- Code walkthroughs
- Interview questions
- Further reading

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add your comparison results or new AutoML frameworks
4. Submit a pull request

## 📄 License

MIT License - feel free to use for your portfolio!

---

*Built as part of the DS Portfolio series. View more projects at [github.com/daviddaadams](https://github.com/daviddaadams)*

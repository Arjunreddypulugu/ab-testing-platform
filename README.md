# 🧪 Product A/B Testing & Experimentation Analytics Platform

A comprehensive Python framework for designing, analyzing, and interpreting A/B tests with statistical rigor. Built for product analytics teams to make data-driven decisions at scale.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Production_Ready-brightgreen.svg)

## 🎯 Overview

This platform provides end-to-end A/B testing capabilities including:
- **Statistical Significance Testing** (Z-test, Chi-square, T-test)
- **Power Analysis & Sample Size Calculation**
- **CUPED Variance Reduction** (30% faster experiment conclusions)
- **Bayesian A/B Testing**
- **Sequential Testing** for early stopping
- **Metric Computation** (Conversion rates, Revenue per user, Engagement KPIs)
- **Interactive Dashboards** for experiment monitoring

## 🚀 Key Features

### Statistical Analysis
- Multiple hypothesis testing with correction (Bonferroni, FDR)
- Effect size calculation (Cohen's d, Odds ratio)
- Confidence interval estimation
- P-value computation with various distributions

### Experiment Design
- Minimum detectable effect (MDE) calculation
- Sample size estimation for desired power
- Traffic allocation optimization
- A/A test validation

### Advanced Techniques
- **CUPED (Controlled-experiment Using Pre-Experiment Data)**: Reduces variance by up to 50%
- **Sequential Testing**: Enables valid early stopping
- **Bayesian Methods**: Probability to be best, expected loss

## 📁 Project Structure

```
ab-testing-platform/
├── src/
│   ├── __init__.py
│   ├── experiment.py          # Core experiment class
│   ├── statistical_tests.py   # Hypothesis testing functions
│   ├── power_analysis.py      # Sample size & power calculations
│   ├── cuped.py              # Variance reduction techniques
│   ├── bayesian.py           # Bayesian A/B testing
│   ├── metrics.py            # Metric computation utilities
│   └── visualization.py      # Plotting functions
├── notebooks/
│   ├── 01_experiment_design.ipynb
│   ├── 02_analysis_walkthrough.ipynb
│   └── 03_cuped_demonstration.ipynb
├── data/
│   └── sample_experiment.csv
├── tests/
│   └── test_statistical_tests.py
├── requirements.txt
└── README.md
```

## 🛠️ Installation

```bash
git clone https://github.com/Arjunreddypulugu/ab-testing-platform.git
cd ab-testing-platform
pip install -r requirements.txt
```

## 📊 Quick Start

```python
from src.experiment import ABExperiment
from src.power_analysis import calculate_sample_size

# 1. Design your experiment
sample_size = calculate_sample_size(
    baseline_conversion=0.10,
    minimum_detectable_effect=0.02,
    power=0.8,
    alpha=0.05
)
print(f"Required sample size per group: {sample_size}")

# 2. Analyze results
experiment = ABExperiment(
    control_data=control_df,
    treatment_data=treatment_df,
    metric='converted'
)

# 3. Get statistical results
results = experiment.analyze()
print(f"P-value: {results['p_value']:.4f}")
print(f"Lift: {results['lift']:.2%}")
print(f"Significant: {results['significant']}")

# 4. Apply CUPED for variance reduction
cuped_results = experiment.analyze_with_cuped(covariate='pre_experiment_visits')
print(f"CUPED P-value: {cuped_results['p_value']:.4f}")
print(f"Variance reduction: {cuped_results['variance_reduction']:.1%}")
```

## 📈 Sample Output

```
============================================================
                 A/B TEST ANALYSIS REPORT
============================================================

EXPERIMENT SUMMARY
------------------
Control Group:     50,000 users
Treatment Group:   50,000 users
Metric:            Conversion Rate

RESULTS
-------
Control Conversion:    10.2%
Treatment Conversion:  11.8%
Absolute Lift:         +1.6%
Relative Lift:         +15.7%

STATISTICAL SIGNIFICANCE
------------------------
Test Type:             Two-proportion Z-test
Z-statistic:           5.23
P-value:               0.0000
95% CI:                [0.98%, 2.22%]
Result:                ✓ SIGNIFICANT at α=0.05

CUPED ANALYSIS
--------------
Variance Reduction:    32.4%
Adjusted P-value:      0.0000
Faster by:             ~3 days of runtime

RECOMMENDATION
--------------
→ Ship the treatment! Strong evidence of improvement.
============================================================
```

## 🔬 Technical Details

### CUPED Implementation
CUPED reduces variance by regressing out pre-experiment behavior:

```
Y_adjusted = Y - θ(X - E[X])

where:
- Y = observed metric
- X = pre-experiment covariate
- θ = Cov(X,Y) / Var(X)
```

### Power Analysis Formula
Sample size calculation for two-proportion test:

```
n = 2 * ((Z_α/2 + Z_β)² * p̄(1-p̄)) / (p1 - p2)²

where:
- p̄ = (p1 + p2) / 2
- p1, p2 = conversion rates
- Z_α/2 = critical value for significance level
- Z_β = critical value for power
```

## 🎨 Visualizations

The platform generates publication-ready visualizations:
- Conversion rate comparison with confidence intervals
- Sequential monitoring plots
- Power curves
- Bayesian posterior distributions
- Effect size forest plots

## 🤝 Use Cases

1. **Product Feature Testing**: Measure impact of new features on user engagement
2. **UI/UX Optimization**: Test different layouts, copy, or designs
3. **Pricing Experiments**: Analyze revenue impact of pricing changes
4. **Marketing Campaigns**: Measure conversion lift from different strategies
5. **Recommendation Systems**: Test algorithm improvements

## 📚 References

- Deng, A. et al. (2013). "Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data"
- Kohavi, R. et al. (2020). "Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing"
- Johari, R. et al. (2017). "Peeking at A/B Tests"

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 👤 Author

**Arjun Reddy Pulugu**
- LinkedIn: [linkedin.com/in/arjunpulugu](https://linkedin.com/in/arjunpulugu)
- Email: arjun22.pulugu@gmail.com

"""
A/B Testing Experiment Module
Core functionality for designing and analyzing A/B tests
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Optional, Tuple, Union
from dataclasses import dataclass
from .statistical_tests import (
    two_proportion_ztest,
    welch_ttest,
    chi_square_test,
    mann_whitney_test
)
from .cuped import apply_cuped
from .power_analysis import calculate_sample_size, calculate_power


@dataclass
class ExperimentResults:
    """Container for experiment analysis results"""
    control_mean: float
    treatment_mean: float
    absolute_lift: float
    relative_lift: float
    p_value: float
    confidence_interval: Tuple[float, float]
    significant: bool
    test_statistic: float
    test_type: str
    sample_size_control: int
    sample_size_treatment: int
    power: Optional[float] = None
    effect_size: Optional[float] = None


class ABExperiment:
    """
    A/B Testing Experiment Class
    
    Provides comprehensive analysis capabilities for randomized controlled experiments.
    
    Parameters
    ----------
    control_data : pd.DataFrame or np.ndarray
        Data from the control group
    treatment_data : pd.DataFrame or np.ndarray  
        Data from the treatment group
    metric : str
        Column name for the metric to analyze (if DataFrame)
    alpha : float
        Significance level (default: 0.05)
    """
    
    def __init__(
        self,
        control_data: Union[pd.DataFrame, np.ndarray],
        treatment_data: Union[pd.DataFrame, np.ndarray],
        metric: str = None,
        alpha: float = 0.05
    ):
        self.alpha = alpha
        self.metric = metric
        
        # Extract metric values
        if isinstance(control_data, pd.DataFrame):
            self.control = control_data[metric].values
            self.control_df = control_data
        else:
            self.control = np.array(control_data)
            self.control_df = None
            
        if isinstance(treatment_data, pd.DataFrame):
            self.treatment = treatment_data[metric].values
            self.treatment_df = treatment_data
        else:
            self.treatment = np.array(treatment_data)
            self.treatment_df = None
    
    def analyze(
        self,
        test_type: str = 'auto',
        alternative: str = 'two-sided'
    ) -> ExperimentResults:
        """
        Perform statistical analysis of the A/B test
        
        Parameters
        ----------
        test_type : str
            Type of statistical test: 'auto', 'proportion', 'ttest', 'mannwhitney'
        alternative : str
            Alternative hypothesis: 'two-sided', 'greater', 'less'
            
        Returns
        -------
        ExperimentResults
            Comprehensive results object
        """
        # Detect test type automatically
        if test_type == 'auto':
            test_type = self._detect_test_type()
        
        # Calculate basic statistics
        control_mean = np.mean(self.control)
        treatment_mean = np.mean(self.treatment)
        absolute_lift = treatment_mean - control_mean
        relative_lift = absolute_lift / control_mean if control_mean > 0 else np.inf
        
        # Run appropriate statistical test
        if test_type == 'proportion':
            stat, p_value, ci = two_proportion_ztest(
                self.control, self.treatment, self.alpha, alternative
            )
        elif test_type == 'ttest':
            stat, p_value, ci = welch_ttest(
                self.control, self.treatment, self.alpha, alternative
            )
        elif test_type == 'mannwhitney':
            stat, p_value, ci = mann_whitney_test(
                self.control, self.treatment, self.alpha, alternative
            )
        else:
            raise ValueError(f"Unknown test type: {test_type}")
        
        # Calculate effect size (Cohen's d)
        pooled_std = np.sqrt(
            (np.var(self.control) + np.var(self.treatment)) / 2
        )
        effect_size = absolute_lift / pooled_std if pooled_std > 0 else 0
        
        # Calculate achieved power
        power = calculate_power(
            effect_size=effect_size,
            n_per_group=min(len(self.control), len(self.treatment)),
            alpha=self.alpha
        )
        
        return ExperimentResults(
            control_mean=control_mean,
            treatment_mean=treatment_mean,
            absolute_lift=absolute_lift,
            relative_lift=relative_lift,
            p_value=p_value,
            confidence_interval=ci,
            significant=p_value < self.alpha,
            test_statistic=stat,
            test_type=test_type,
            sample_size_control=len(self.control),
            sample_size_treatment=len(self.treatment),
            power=power,
            effect_size=effect_size
        )
    
    def analyze_with_cuped(
        self,
        covariate: str,
        test_type: str = 'auto'
    ) -> Dict:
        """
        Analyze experiment using CUPED variance reduction
        
        Parameters
        ----------
        covariate : str
            Column name for pre-experiment covariate
        test_type : str
            Type of statistical test
            
        Returns
        -------
        dict
            Results including variance reduction percentage
        """
        if self.control_df is None or self.treatment_df is None:
            raise ValueError("CUPED requires DataFrame input with covariate column")
        
        # Apply CUPED adjustment
        control_adjusted, treatment_adjusted, variance_reduction = apply_cuped(
            control_metric=self.control,
            treatment_metric=self.treatment,
            control_covariate=self.control_df[covariate].values,
            treatment_covariate=self.treatment_df[covariate].values
        )
        
        # Create new experiment with adjusted values
        adjusted_exp = ABExperiment(
            control_data=control_adjusted,
            treatment_data=treatment_adjusted,
            alpha=self.alpha
        )
        
        # Get results
        results = adjusted_exp.analyze(test_type=test_type)
        
        return {
            'results': results,
            'variance_reduction': variance_reduction,
            'original_control_var': np.var(self.control),
            'adjusted_control_var': np.var(control_adjusted)
        }
    
    def _detect_test_type(self) -> str:
        """Automatically detect appropriate statistical test"""
        unique_control = np.unique(self.control)
        unique_treatment = np.unique(self.treatment)
        
        # Binary outcome -> proportion test
        if set(unique_control).issubset({0, 1}) and set(unique_treatment).issubset({0, 1}):
            return 'proportion'
        
        # Check for normality
        if len(self.control) >= 20 and len(self.treatment) >= 20:
            _, p_control = stats.normaltest(self.control)
            _, p_treatment = stats.normaltest(self.treatment)
            
            if p_control > 0.05 and p_treatment > 0.05:
                return 'ttest'
        
        return 'mannwhitney'
    
    def generate_report(self) -> str:
        """Generate a formatted analysis report"""
        results = self.analyze()
        
        report = f"""
{'='*60}
                 A/B TEST ANALYSIS REPORT
{'='*60}

EXPERIMENT SUMMARY
------------------
Control Group:     {results.sample_size_control:,} users
Treatment Group:   {results.sample_size_treatment:,} users
Metric:            {self.metric or 'Custom metric'}

RESULTS
-------
Control Mean:          {results.control_mean:.4f}
Treatment Mean:        {results.treatment_mean:.4f}
Absolute Lift:         {results.absolute_lift:+.4f}
Relative Lift:         {results.relative_lift:+.2%}

STATISTICAL SIGNIFICANCE
------------------------
Test Type:             {results.test_type.replace('_', ' ').title()}
Test Statistic:        {results.test_statistic:.3f}
P-value:               {results.p_value:.4f}
95% CI:                [{results.confidence_interval[0]:.4f}, {results.confidence_interval[1]:.4f}]
Effect Size (Cohen's d): {results.effect_size:.3f}
Achieved Power:        {results.power:.2%}
Result:                {'✓ SIGNIFICANT' if results.significant else '✗ NOT SIGNIFICANT'} at α={self.alpha}

RECOMMENDATION
--------------
"""
        if results.significant and results.relative_lift > 0:
            report += "→ Ship the treatment! Strong evidence of improvement.\n"
        elif results.significant and results.relative_lift < 0:
            report += "→ Do NOT ship. Treatment shows significant negative impact.\n"
        else:
            report += "→ Insufficient evidence. Consider running longer or increasing sample size.\n"
        
        report += '='*60
        return report


def run_aa_test(
    data: pd.DataFrame,
    user_id_col: str,
    metric_col: str,
    n_simulations: int = 1000
) -> Dict:
    """
    Run A/A test to validate randomization
    
    Parameters
    ----------
    data : pd.DataFrame
        Full dataset to split randomly
    user_id_col : str
        Column containing user identifiers
    metric_col : str
        Column containing the metric values
    n_simulations : int
        Number of random splits to perform
        
    Returns
    -------
    dict
        A/A test results including false positive rate
    """
    false_positives = 0
    p_values = []
    
    for _ in range(n_simulations):
        # Randomly split users
        users = data[user_id_col].unique()
        np.random.shuffle(users)
        mid = len(users) // 2
        
        control_users = set(users[:mid])
        treatment_users = set(users[mid:])
        
        control = data[data[user_id_col].isin(control_users)][metric_col].values
        treatment = data[data[user_id_col].isin(treatment_users)][metric_col].values
        
        # Run test
        exp = ABExperiment(control, treatment)
        results = exp.analyze()
        
        p_values.append(results.p_value)
        if results.significant:
            false_positives += 1
    
    return {
        'false_positive_rate': false_positives / n_simulations,
        'expected_rate': 0.05,
        'p_value_distribution': p_values,
        'validation_passed': 0.03 < (false_positives / n_simulations) < 0.07
    }

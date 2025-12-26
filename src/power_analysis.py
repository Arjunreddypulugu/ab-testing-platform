"""
Power Analysis Module
Sample size calculation and statistical power functions
"""

import numpy as np
from scipy import stats
from typing import Optional, Dict


def calculate_sample_size(
    baseline_conversion: float = None,
    minimum_detectable_effect: float = None,
    baseline_mean: float = None,
    baseline_std: float = None,
    power: float = 0.8,
    alpha: float = 0.05,
    ratio: float = 1.0,
    test_type: str = 'two-sided'
) -> int:
    """
    Calculate required sample size per group for A/B test
    
    Parameters
    ----------
    baseline_conversion : float
        Baseline conversion rate (for proportion tests)
    minimum_detectable_effect : float
        Minimum effect size to detect (absolute for proportions)
    baseline_mean : float
        Baseline mean (for continuous metrics)
    baseline_std : float
        Baseline standard deviation (for continuous metrics)
    power : float
        Desired statistical power (default: 0.8)
    alpha : float
        Significance level (default: 0.05)
    ratio : float
        Treatment/Control size ratio (default: 1.0)
    test_type : str
        'two-sided' or 'one-sided'
        
    Returns
    -------
    int
        Required sample size per group (control group size)
    """
    # Z-scores for alpha and power
    if test_type == 'two-sided':
        z_alpha = stats.norm.ppf(1 - alpha / 2)
    else:
        z_alpha = stats.norm.ppf(1 - alpha)
    z_beta = stats.norm.ppf(power)
    
    if baseline_conversion is not None:
        # Proportion test
        p1 = baseline_conversion
        p2 = baseline_conversion + minimum_detectable_effect
        
        # Pooled proportion
        p_bar = (p1 + ratio * p2) / (1 + ratio)
        
        # Sample size formula
        numerator = (z_alpha * np.sqrt(p_bar * (1 - p_bar) * (1 + 1/ratio)) + 
                    z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / ratio)) ** 2
        denominator = (p2 - p1) ** 2
        
        n = numerator / denominator
        
    else:
        # Continuous metric test
        effect_size = minimum_detectable_effect / baseline_std
        
        # Sample size formula for t-test
        n = (1 + 1/ratio) * ((z_alpha + z_beta) / effect_size) ** 2
    
    return int(np.ceil(n))


def calculate_power(
    effect_size: float,
    n_per_group: int,
    alpha: float = 0.05,
    ratio: float = 1.0,
    test_type: str = 'two-sided'
) -> float:
    """
    Calculate statistical power for given parameters
    
    Parameters
    ----------
    effect_size : float
        Standardized effect size (Cohen's d)
    n_per_group : int
        Sample size per group
    alpha : float
        Significance level
    ratio : float
        Treatment/Control ratio
    test_type : str
        'two-sided' or 'one-sided'
        
    Returns
    -------
    float
        Statistical power (probability of detecting effect)
    """
    if test_type == 'two-sided':
        z_alpha = stats.norm.ppf(1 - alpha / 2)
    else:
        z_alpha = stats.norm.ppf(1 - alpha)
    
    # Noncentrality parameter
    se = np.sqrt((1 + 1/ratio) / n_per_group)
    ncp = effect_size / se
    
    # Power calculation
    power = 1 - stats.norm.cdf(z_alpha - ncp) + stats.norm.cdf(-z_alpha - ncp)
    
    return power


def calculate_mde(
    n_per_group: int,
    baseline_conversion: float = None,
    baseline_std: float = None,
    power: float = 0.8,
    alpha: float = 0.05,
    ratio: float = 1.0,
    test_type: str = 'two-sided'
) -> float:
    """
    Calculate Minimum Detectable Effect for given sample size
    
    Parameters
    ----------
    n_per_group : int
        Available sample size per group
    baseline_conversion : float
        Baseline conversion rate (for proportions)
    baseline_std : float
        Baseline standard deviation (for continuous)
    power : float
        Desired statistical power
    alpha : float
        Significance level
    ratio : float
        Treatment/Control ratio
    test_type : str
        'two-sided' or 'one-sided'
        
    Returns
    -------
    float
        Minimum detectable effect size
    """
    if test_type == 'two-sided':
        z_alpha = stats.norm.ppf(1 - alpha / 2)
    else:
        z_alpha = stats.norm.ppf(1 - alpha)
    z_beta = stats.norm.ppf(power)
    
    if baseline_conversion is not None:
        # For proportions - iterative solution
        p1 = baseline_conversion
        
        # Initial estimate
        se_approx = np.sqrt(2 * p1 * (1 - p1) * (1 + 1/ratio) / n_per_group)
        mde = (z_alpha + z_beta) * se_approx
        
        # Refine with iteration
        for _ in range(10):
            p2 = p1 + mde
            p_bar = (p1 + ratio * p2) / (1 + ratio)
            se = np.sqrt(p_bar * (1 - p_bar) * (1 + 1/ratio) / n_per_group)
            mde = (z_alpha + z_beta) * se
            
        return mde
    
    else:
        # For continuous metrics
        se = baseline_std * np.sqrt((1 + 1/ratio) / n_per_group)
        mde = (z_alpha + z_beta) * se
        return mde


def runtime_estimation(
    required_sample_size: int,
    daily_traffic: int,
    allocation_fraction: float = 1.0
) -> Dict:
    """
    Estimate experiment runtime
    
    Parameters
    ----------
    required_sample_size : int
        Total required sample size (both groups)
    daily_traffic : int
        Daily eligible traffic
    allocation_fraction : float
        Fraction of traffic allocated to experiment
        
    Returns
    -------
    dict
        Runtime estimates
    """
    daily_allocation = daily_traffic * allocation_fraction
    days_needed = np.ceil(required_sample_size / daily_allocation)
    
    return {
        'days_needed': int(days_needed),
        'weeks_needed': days_needed / 7,
        'daily_enrollment': daily_allocation,
        'total_sample': required_sample_size,
        'recommendation': _runtime_recommendation(days_needed)
    }


def _runtime_recommendation(days: float) -> str:
    """Generate runtime recommendation"""
    if days < 7:
        return "Short experiment - ensure at least 1 full week to capture weekly patterns"
    elif days < 14:
        return "Standard duration - consider running 2 weeks for robustness"
    elif days < 30:
        return "Moderate duration - good for most experiments"
    else:
        return "Long experiment - consider increasing traffic allocation or relaxing MDE"


def power_curve(
    baseline_conversion: float = None,
    baseline_std: float = None,
    effect_sizes: list = None,
    sample_sizes: list = None,
    alpha: float = 0.05
) -> Dict:
    """
    Generate power curves for visualization
    
    Parameters
    ----------
    baseline_conversion : float
        Baseline rate for proportion tests
    baseline_std : float
        Baseline std for continuous tests
    effect_sizes : list
        List of effect sizes to evaluate
    sample_sizes : list
        List of sample sizes to evaluate
    alpha : float
        Significance level
        
    Returns
    -------
    dict
        Power values for each combination
    """
    if effect_sizes is None:
        if baseline_conversion:
            effect_sizes = np.linspace(0.01, 0.1, 20)
        else:
            effect_sizes = np.linspace(0.1, 1.0, 20)
    
    if sample_sizes is None:
        sample_sizes = [100, 500, 1000, 5000, 10000, 50000]
    
    results = {}
    for n in sample_sizes:
        powers = []
        for effect in effect_sizes:
            if baseline_conversion:
                std_effect = effect / np.sqrt(baseline_conversion * (1 - baseline_conversion))
            else:
                std_effect = effect / baseline_std
            
            power = calculate_power(std_effect, n, alpha)
            powers.append(power)
        results[n] = powers
    
    return {
        'effect_sizes': list(effect_sizes),
        'sample_sizes': sample_sizes,
        'power_values': results
    }

"""
Statistical Tests Module
Hypothesis testing functions for A/B experiments
"""

import numpy as np
from scipy import stats
from typing import Tuple


def two_proportion_ztest(
    control: np.ndarray,
    treatment: np.ndarray,
    alpha: float = 0.05,
    alternative: str = 'two-sided'
) -> Tuple[float, float, Tuple[float, float]]:
    """
    Two-proportion Z-test for conversion rate comparisons
    
    Parameters
    ----------
    control : np.ndarray
        Binary outcomes for control group (0/1)
    treatment : np.ndarray
        Binary outcomes for treatment group (0/1)
    alpha : float
        Significance level
    alternative : str
        'two-sided', 'greater', or 'less'
        
    Returns
    -------
    tuple
        (z_statistic, p_value, confidence_interval)
    """
    n1, n2 = len(control), len(treatment)
    p1 = np.mean(control)
    p2 = np.mean(treatment)
    
    # Pooled proportion under null hypothesis
    p_pooled = (np.sum(control) + np.sum(treatment)) / (n1 + n2)
    
    # Standard error
    se = np.sqrt(p_pooled * (1 - p_pooled) * (1/n1 + 1/n2))
    
    # Z-statistic
    z_stat = (p2 - p1) / se if se > 0 else 0
    
    # P-value
    if alternative == 'two-sided':
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    elif alternative == 'greater':
        p_value = 1 - stats.norm.cdf(z_stat)
    else:  # less
        p_value = stats.norm.cdf(z_stat)
    
    # Confidence interval for difference
    se_diff = np.sqrt(p1*(1-p1)/n1 + p2*(1-p2)/n2)
    z_crit = stats.norm.ppf(1 - alpha/2)
    diff = p2 - p1
    ci = (diff - z_crit * se_diff, diff + z_crit * se_diff)
    
    return z_stat, p_value, ci


def welch_ttest(
    control: np.ndarray,
    treatment: np.ndarray,
    alpha: float = 0.05,
    alternative: str = 'two-sided'
) -> Tuple[float, float, Tuple[float, float]]:
    """
    Welch's t-test for comparing means with unequal variances
    
    Parameters
    ----------
    control : np.ndarray
        Metric values for control group
    treatment : np.ndarray
        Metric values for treatment group
    alpha : float
        Significance level
    alternative : str
        'two-sided', 'greater', or 'less'
        
    Returns
    -------
    tuple
        (t_statistic, p_value, confidence_interval)
    """
    # Perform Welch's t-test
    t_stat, p_value = stats.ttest_ind(treatment, control, equal_var=False)
    
    # Adjust p-value for one-sided tests
    if alternative == 'greater':
        p_value = p_value / 2 if t_stat > 0 else 1 - p_value / 2
    elif alternative == 'less':
        p_value = p_value / 2 if t_stat < 0 else 1 - p_value / 2
    
    # Confidence interval
    mean_diff = np.mean(treatment) - np.mean(control)
    se = np.sqrt(np.var(control)/len(control) + np.var(treatment)/len(treatment))
    
    # Degrees of freedom (Welch-Satterthwaite)
    v1, v2 = np.var(control)/len(control), np.var(treatment)/len(treatment)
    df = (v1 + v2)**2 / (v1**2/(len(control)-1) + v2**2/(len(treatment)-1))
    
    t_crit = stats.t.ppf(1 - alpha/2, df)
    ci = (mean_diff - t_crit * se, mean_diff + t_crit * se)
    
    return t_stat, p_value, ci


def chi_square_test(
    control: np.ndarray,
    treatment: np.ndarray,
    alpha: float = 0.05,
    alternative: str = 'two-sided'
) -> Tuple[float, float, Tuple[float, float]]:
    """
    Chi-square test for categorical outcomes
    
    Parameters
    ----------
    control : np.ndarray
        Categorical outcomes for control
    treatment : np.ndarray
        Categorical outcomes for treatment
    alpha : float
        Significance level
    alternative : str
        Only 'two-sided' is valid for chi-square
        
    Returns
    -------
    tuple
        (chi2_statistic, p_value, confidence_interval)
    """
    # Create contingency table
    conversions_control = np.sum(control)
    conversions_treatment = np.sum(treatment)
    non_conversions_control = len(control) - conversions_control
    non_conversions_treatment = len(treatment) - conversions_treatment
    
    contingency = np.array([
        [conversions_control, conversions_treatment],
        [non_conversions_control, non_conversions_treatment]
    ])
    
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
    
    # Confidence interval (using proportion z-test CI)
    p1 = np.mean(control)
    p2 = np.mean(treatment)
    se = np.sqrt(p1*(1-p1)/len(control) + p2*(1-p2)/len(treatment))
    z_crit = stats.norm.ppf(1 - alpha/2)
    diff = p2 - p1
    ci = (diff - z_crit * se, diff + z_crit * se)
    
    return chi2, p_value, ci


def mann_whitney_test(
    control: np.ndarray,
    treatment: np.ndarray,
    alpha: float = 0.05,
    alternative: str = 'two-sided'
) -> Tuple[float, float, Tuple[float, float]]:
    """
    Mann-Whitney U test for non-parametric comparison
    
    Parameters
    ----------
    control : np.ndarray
        Metric values for control group
    treatment : np.ndarray
        Metric values for treatment group
    alpha : float
        Significance level
    alternative : str
        'two-sided', 'greater', or 'less'
        
    Returns
    -------
    tuple
        (u_statistic, p_value, confidence_interval)
    """
    stat, p_value = stats.mannwhitneyu(
        treatment, control, 
        alternative=alternative
    )
    
    # Bootstrap confidence interval for median difference
    n_bootstrap = 1000
    diffs = []
    for _ in range(n_bootstrap):
        control_sample = np.random.choice(control, len(control), replace=True)
        treatment_sample = np.random.choice(treatment, len(treatment), replace=True)
        diffs.append(np.median(treatment_sample) - np.median(control_sample))
    
    ci = (np.percentile(diffs, 100*alpha/2), np.percentile(diffs, 100*(1-alpha/2)))
    
    return stat, p_value, ci


def multiple_testing_correction(
    p_values: list,
    method: str = 'bonferroni'
) -> np.ndarray:
    """
    Correct for multiple hypothesis testing
    
    Parameters
    ----------
    p_values : list
        List of p-values from multiple tests
    method : str
        'bonferroni', 'holm', or 'fdr' (Benjamini-Hochberg)
        
    Returns
    -------
    np.ndarray
        Corrected p-values
    """
    p_values = np.array(p_values)
    n = len(p_values)
    
    if method == 'bonferroni':
        return np.minimum(p_values * n, 1.0)
    
    elif method == 'holm':
        sorted_idx = np.argsort(p_values)
        sorted_p = p_values[sorted_idx]
        corrected = np.zeros(n)
        
        cummax = 0
        for i, (idx, p) in enumerate(zip(sorted_idx, sorted_p)):
            adjusted = p * (n - i)
            cummax = max(cummax, adjusted)
            corrected[idx] = min(cummax, 1.0)
        
        return corrected
    
    elif method == 'fdr':  # Benjamini-Hochberg
        sorted_idx = np.argsort(p_values)
        sorted_p = p_values[sorted_idx]
        corrected = np.zeros(n)
        
        cummin = 1.0
        for i in range(n-1, -1, -1):
            adjusted = sorted_p[i] * n / (i + 1)
            cummin = min(cummin, adjusted)
            corrected[sorted_idx[i]] = min(cummin, 1.0)
        
        return corrected
    
    else:
        raise ValueError(f"Unknown correction method: {method}")


def calculate_srm(
    control_size: int,
    treatment_size: int,
    expected_ratio: float = 0.5
) -> Tuple[float, bool]:
    """
    Sample Ratio Mismatch test to detect randomization issues
    
    Parameters
    ----------
    control_size : int
        Number of users in control
    treatment_size : int
        Number of users in treatment
    expected_ratio : float
        Expected proportion in treatment (default 50/50)
        
    Returns
    -------
    tuple
        (p_value, has_srm_issue)
    """
    total = control_size + treatment_size
    observed_ratio = treatment_size / total
    
    # Binomial test
    p_value = stats.binom_test(
        treatment_size, 
        total, 
        expected_ratio,
        alternative='two-sided'
    )
    
    # SRM detected if p < 0.001 (very strict threshold)
    has_srm = p_value < 0.001
    
    return p_value, has_srm

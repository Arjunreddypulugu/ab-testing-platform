"""
CUPED (Controlled-experiment Using Pre-Experiment Data) Module
Variance reduction techniques for A/B experiments
"""

import numpy as np
from typing import Tuple, Optional
from scipy import stats


def apply_cuped(
    control_metric: np.ndarray,
    treatment_metric: np.ndarray,
    control_covariate: np.ndarray,
    treatment_covariate: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Apply CUPED adjustment to reduce variance
    
    CUPED formula: Y_adjusted = Y - θ(X - E[X])
    where θ = Cov(Y, X) / Var(X)
    
    Parameters
    ----------
    control_metric : np.ndarray
        Outcome metric for control group
    treatment_metric : np.ndarray
        Outcome metric for treatment group
    control_covariate : np.ndarray
        Pre-experiment covariate for control
    treatment_covariate : np.ndarray
        Pre-experiment covariate for treatment
        
    Returns
    -------
    tuple
        (adjusted_control, adjusted_treatment, variance_reduction)
    """
    # Combine all data for theta estimation
    all_metric = np.concatenate([control_metric, treatment_metric])
    all_covariate = np.concatenate([control_covariate, treatment_covariate])
    
    # Calculate theta (regression coefficient)
    covariance = np.cov(all_metric, all_covariate)[0, 1]
    variance_x = np.var(all_covariate)
    
    if variance_x > 0:
        theta = covariance / variance_x
    else:
        theta = 0
    
    # Global mean of covariate
    mean_covariate = np.mean(all_covariate)
    
    # Apply CUPED adjustment
    control_adjusted = control_metric - theta * (control_covariate - mean_covariate)
    treatment_adjusted = treatment_metric - theta * (treatment_covariate - mean_covariate)
    
    # Calculate variance reduction
    original_variance = np.var(all_metric)
    adjusted_variance = np.var(np.concatenate([control_adjusted, treatment_adjusted]))
    
    variance_reduction = 1 - (adjusted_variance / original_variance)
    
    return control_adjusted, treatment_adjusted, variance_reduction


def multi_covariate_cuped(
    control_metric: np.ndarray,
    treatment_metric: np.ndarray,
    control_covariates: np.ndarray,
    treatment_covariates: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    CUPED with multiple covariates using multivariate regression
    
    Parameters
    ----------
    control_metric : np.ndarray
        Outcome metric for control group
    treatment_metric : np.ndarray
        Outcome metric for treatment group
    control_covariates : np.ndarray
        Pre-experiment covariates for control (n_samples, n_features)
    treatment_covariates : np.ndarray
        Pre-experiment covariates for treatment (n_samples, n_features)
        
    Returns
    -------
    tuple
        (adjusted_control, adjusted_treatment, variance_reduction)
    """
    # Combine data
    all_metric = np.concatenate([control_metric, treatment_metric])
    all_covariates = np.vstack([control_covariates, treatment_covariates])
    
    # Fit linear regression
    # Y = X @ beta + residual
    # beta = (X'X)^-1 X'Y
    X = all_covariates - np.mean(all_covariates, axis=0)
    y = all_metric - np.mean(all_metric)
    
    try:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        # Fallback to pseudoinverse
        beta = np.linalg.pinv(X.T @ X) @ X.T @ y
    
    # Calculate means
    mean_covariates = np.mean(all_covariates, axis=0)
    
    # Apply adjustment
    control_adjusted = control_metric - (control_covariates - mean_covariates) @ beta
    treatment_adjusted = treatment_metric - (treatment_covariates - mean_covariates) @ beta
    
    # Variance reduction
    original_variance = np.var(all_metric)
    adjusted_variance = np.var(np.concatenate([control_adjusted, treatment_adjusted]))
    variance_reduction = 1 - (adjusted_variance / original_variance)
    
    return control_adjusted, treatment_adjusted, variance_reduction


def stratified_cuped(
    control_metric: np.ndarray,
    treatment_metric: np.ndarray,
    control_covariate: np.ndarray,
    treatment_covariate: np.ndarray,
    control_strata: np.ndarray,
    treatment_strata: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Apply CUPED within strata for additional variance reduction
    
    Parameters
    ----------
    control_metric : np.ndarray
        Outcome metric for control group
    treatment_metric : np.ndarray
        Outcome metric for treatment group
    control_covariate : np.ndarray
        Pre-experiment covariate for control
    treatment_covariate : np.ndarray
        Pre-experiment covariate for treatment
    control_strata : np.ndarray
        Stratum assignments for control
    treatment_strata : np.ndarray
        Stratum assignments for treatment
        
    Returns
    -------
    tuple
        (adjusted_control, adjusted_treatment, variance_reduction)
    """
    all_strata = np.unique(np.concatenate([control_strata, treatment_strata]))
    
    control_adjusted = np.zeros_like(control_metric)
    treatment_adjusted = np.zeros_like(treatment_metric)
    
    for stratum in all_strata:
        # Get indices for this stratum
        ctrl_mask = control_strata == stratum
        treat_mask = treatment_strata == stratum
        
        if not np.any(ctrl_mask) or not np.any(treat_mask):
            continue
        
        # Apply CUPED within stratum
        ctrl_adj, treat_adj, _ = apply_cuped(
            control_metric[ctrl_mask],
            treatment_metric[treat_mask],
            control_covariate[ctrl_mask],
            treatment_covariate[treat_mask]
        )
        
        control_adjusted[ctrl_mask] = ctrl_adj
        treatment_adjusted[treat_mask] = treat_adj
    
    # Calculate overall variance reduction
    all_original = np.concatenate([control_metric, treatment_metric])
    all_adjusted = np.concatenate([control_adjusted, treatment_adjusted])
    variance_reduction = 1 - (np.var(all_adjusted) / np.var(all_original))
    
    return control_adjusted, treatment_adjusted, variance_reduction


def estimate_cuped_benefit(
    metric: np.ndarray,
    covariate: np.ndarray
) -> dict:
    """
    Estimate potential benefit from CUPED before running experiment
    
    Parameters
    ----------
    metric : np.ndarray
        Historical outcome metric
    covariate : np.ndarray
        Potential pre-experiment covariate
        
    Returns
    -------
    dict
        Estimated variance reduction and correlation
    """
    correlation = np.corrcoef(metric, covariate)[0, 1]
    
    # Theoretical variance reduction = r^2
    theoretical_reduction = correlation ** 2
    
    # Effective sample size multiplier
    effective_multiplier = 1 / (1 - theoretical_reduction)
    
    return {
        'correlation': correlation,
        'theoretical_variance_reduction': theoretical_reduction,
        'effective_sample_multiplier': effective_multiplier,
        'recommendation': _cuped_recommendation(correlation)
    }


def _cuped_recommendation(correlation: float) -> str:
    """Generate recommendation based on correlation strength"""
    abs_corr = abs(correlation)
    
    if abs_corr < 0.1:
        return "Weak correlation - CUPED benefit minimal (<1% variance reduction)"
    elif abs_corr < 0.3:
        return "Moderate correlation - CUPED provides ~5-10% variance reduction"
    elif abs_corr < 0.5:
        return "Good correlation - CUPED provides ~10-25% variance reduction"
    elif abs_corr < 0.7:
        return "Strong correlation - CUPED provides ~25-50% variance reduction. Highly recommended!"
    else:
        return "Very strong correlation - CUPED provides >50% variance reduction. Essential to use!"


def select_best_covariate(
    metric: np.ndarray,
    covariates: dict
) -> dict:
    """
    Select the best covariate for CUPED from multiple candidates
    
    Parameters
    ----------
    metric : np.ndarray
        Historical outcome metric
    covariates : dict
        Dictionary of covariate_name: covariate_values
        
    Returns
    -------
    dict
        Ranking of covariates by expected variance reduction
    """
    results = []
    
    for name, values in covariates.items():
        benefit = estimate_cuped_benefit(metric, values)
        results.append({
            'covariate': name,
            'correlation': benefit['correlation'],
            'variance_reduction': benefit['theoretical_variance_reduction'],
            'effective_multiplier': benefit['effective_sample_multiplier']
        })
    
    # Sort by variance reduction
    results.sort(key=lambda x: x['variance_reduction'], reverse=True)
    
    return {
        'ranking': results,
        'best_covariate': results[0]['covariate'] if results else None,
        'max_variance_reduction': results[0]['variance_reduction'] if results else 0
    }

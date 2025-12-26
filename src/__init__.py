"""
A/B Testing Platform
A comprehensive framework for product experimentation analytics
"""

from .experiment import ABExperiment, ExperimentResults, run_aa_test
from .statistical_tests import (
    two_proportion_ztest,
    welch_ttest,
    chi_square_test,
    mann_whitney_test,
    multiple_testing_correction,
    calculate_srm
)
from .power_analysis import (
    calculate_sample_size,
    calculate_power,
    calculate_mde,
    runtime_estimation,
    power_curve
)
from .cuped import (
    apply_cuped,
    multi_covariate_cuped,
    stratified_cuped,
    estimate_cuped_benefit,
    select_best_covariate
)

__version__ = '1.0.0'
__author__ = 'Arjun Reddy Pulugu'

__all__ = [
    'ABExperiment',
    'ExperimentResults',
    'run_aa_test',
    'two_proportion_ztest',
    'welch_ttest',
    'chi_square_test',
    'mann_whitney_test',
    'multiple_testing_correction',
    'calculate_srm',
    'calculate_sample_size',
    'calculate_power',
    'calculate_mde',
    'runtime_estimation',
    'power_curve',
    'apply_cuped',
    'multi_covariate_cuped',
    'stratified_cuped',
    'estimate_cuped_benefit',
    'select_best_covariate'
]

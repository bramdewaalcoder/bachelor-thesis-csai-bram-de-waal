"""
Evaluation metrics for time-series model comparison.

Provides RMSE, R^2, and delta metrics for comparing AR vs VAR performance.
"""

import numpy as np
from scipy import stats


def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))


def r_squared(actual, predicted):
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def evaluate_ar_results(ar_results):
    "Compute per performer RMSE, R^2, and lag from AR results"

    metrics = {}
    for performer_key, result in ar_results.items():
        test_rmse = rmse(result['test_actual'], result['test_pred'])
        test_r2 = r_squared(result['test_actual'], result['test_pred'])
        metrics[performer_key] = {
            'rmse': test_rmse,
            'r2': test_r2,
            'best_lag': result['best_lag'],
        }
    return metrics


def evaluate_var_results(var_result):
    "Compute per-performer evaluation metrics for VAR model results."

    performers = var_result['performers']
    metrics = {}

    for i, performer_key in enumerate(performers):
        actual = var_result['test_actual'][:, i]
        predicted = var_result['test_pred'][:, i]
        metrics[performer_key] = {
            'rmse': rmse(actual, predicted),
            'r2': r_squared(actual, predicted),
        }
    return metrics


def compute_deltas(ar_metrics, var_metrics):
    "Compute delta RMSE and delta R^2 between AR and VAR models per performer."

    common_performers = set(ar_metrics.keys()) & set(var_metrics.keys())
    deltas = {}

    for performer_key in sorted(common_performers):
        ar = ar_metrics[performer_key]
        var = var_metrics[performer_key]
        deltas[performer_key] = {
            'delta_rmse': var['rmse'] - ar['rmse'],
            'delta_r2': var['r2'] - ar['r2'],
            'ar_rmse': ar['rmse'],
            'var_rmse': var['rmse'],
            'ar_r2': ar['r2'],
            'var_r2': var['r2'],
        }
    return deltas


def cohens_d(group1, group2):
    "Compute Cohen's d effect size for two independent samples."
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return (np.mean(group1) - np.mean(group2)) / pooled_std


def compare_real_vs_surrogate(real_deltas, surrogate_deltas, alpha=0.05):
    "Compare delta R^2 between real and surrogate ensembles using independent t-test."

    t_stat, p_value = stats.ttest_ind(real_deltas, surrogate_deltas)
    d = cohens_d(real_deltas, surrogate_deltas)

    return {
        'real_mean': np.mean(real_deltas),
        'real_std': np.std(real_deltas, ddof=1),
        'surrogate_mean': np.mean(surrogate_deltas),
        'surrogate_std': np.std(surrogate_deltas, ddof=1),
        't_statistic': t_stat,
        'p_value': p_value,
        'cohens_d': d,
        'significant': p_value < alpha,
        'n_real': len(real_deltas),
        'n_surrogate': len(surrogate_deltas),
    }

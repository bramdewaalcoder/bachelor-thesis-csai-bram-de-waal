"""
AR (univariate) and VAR (multivariate) models
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.api import VAR


def fit_ar_model(ioi_array, max_lag=20, train_ratio=0.8):
    "Fits AR model to a single performer's IOI sequence with AIC lag selection."
    n = len(ioi_array)
    split_idx = int(n * train_ratio)

    # Cap max lag to avoid overfitting, need at leats 5 training observations per parameter estimated, otherwise AR overfits short pieces
    effective_max_lag = min(max_lag, split_idx // 5)
    if effective_max_lag < 1:
        raise ValueError(f"Not enough data to fit AR model: {n} observations, "
                        f"split at {split_idx}, max feasible lag < 1")

    train_data = ioi_array[:split_idx]
    aic_values = {}

    # AIC because the goal is predictive accuracy
    for lag in range(1, effective_max_lag + 1):
        try:
            model = AutoReg(train_data, lags=lag, old_names=False)
            result = model.fit()
            aic_values[lag] = result.aic
        except Exception:
            continue
        
    if not aic_values:
        raise ValueError("Could not fit any AR model")

    best_lag = min(aic_values, key=aic_values.get)

    final_model = AutoReg(train_data, lags=best_lag, old_names=False)
    fitted = final_model.fit()

    train_pred = fitted.fittedvalues
    train_actual = train_data[best_lag:]

    test_pred = fitted.predict(start=split_idx, end=n - 1)
    test_actual = ioi_array[split_idx:]

    return {
        'model': fitted,
        'best_lag': best_lag,
        'aic_values': aic_values,
        'train_pred': np.array(train_pred),
        'test_pred': np.array(test_pred),
        'train_actual': np.array(train_actual),
        'test_actual': np.array(test_actual),
        'split_index': split_idx,
    }


def fit_ar_all_performers(ioi_dict, max_lag=20, train_ratio=0.8):
    "Fit AR models for all performers in a piece."
    results = {}
    for performer_key, ioi_array in ioi_dict.items():
        try:
            results[performer_key] = fit_ar_model(
                ioi_array, max_lag=max_lag, train_ratio=train_ratio
            )
        except ValueError as e:
            print(f"  Skipping {performer_key}: {e}")
    return results


def fit_var_model(ioi_dict, max_lag=20, train_ratio=0.8):
    "Fit a VAR model to all performers in a piece simultaneously."
    performers = sorted(ioi_dict.keys())
    lengths = [len(ioi_dict[p]) for p in performers]

    if len(set(lengths)) > 1:
        raise ValueError(f"All IOI sequences must have the same length. "
                        f"Got lengths: {dict(zip(performers, lengths))}. "
                        f"Apply normalize_ioi_sequences first.")

    data = np.column_stack([ioi_dict[p] for p in performers])
    n = len(data)
    split_idx = int(n * train_ratio)

    # stricter cap than AR: VAR(p) with k performers estimates k*p parameters
    # per equation, so we need n_train / (k * p) >= 5. This is why 10 pieces
    # get excluded, they do not have enough data to fit a stable VAR.
    k = len(performers)
    effective_max_lag = min(max_lag, split_idx // (5 * k))
    if effective_max_lag < 1:
        raise ValueError(f"Not enough data to fit VAR model: {n} observations, "
                        f"{k} performers, max feasible lag < 1")

    train_data = data[:split_idx]

    var_model = VAR(train_data)
    aic_values = {}

    for lag in range(1, effective_max_lag + 1):
        try:
            result = var_model.fit(lag)
            aic_values[lag] = result.aic
        except Exception:
            continue

    if not aic_values:
        raise ValueError("Could not fit any VAR model")

    best_lag = min(aic_values, key=aic_values.get)

    fitted = var_model.fit(best_lag)

    n_test = n - split_idx
    test_pred = fitted.forecast(train_data[-best_lag:], steps=n_test)
    test_actual = data[split_idx:]

    return {
        'model': fitted,
        'best_lag': best_lag,
        'aic_values': aic_values,
        'performers': performers,
        'test_pred': test_pred,
        'test_actual': test_actual,
        'split_index': split_idx,
    }


def create_surrogate_ensembles(all_pieces, n_surrogates=50, seed=42):
    "Create surrogate ensembles by pairing performers from different pieces of the same ensemble size."
    rng = np.random.default_rng(seed)

    by_size = {}
    for piece_name, performers in all_pieces.items():
        size = len(performers)
        if size not in by_size:
            by_size[size] = []
        by_size[size].append((piece_name, performers))

    surrogates = []

    # pair performers from different pieces of the same ensemble size:
    # preserves individual timing structure and ensemble-size effects, but removes any actual coordination between players. If VAR's advantage
    # is just shared score structure, surrogates should show the same advantage.
    for size, pieces in by_size.items():
        if len(pieces) < 2:
            continue

        pool = []
        for piece_name, performers in pieces:
            for perf_key, ioi_array in performers.items():
                pool.append((piece_name, perf_key, ioi_array))

        for _ in range(n_surrogates):
            selected = []
            used_pieces = set()
            shuffled_indices = rng.permutation(len(pool))

            for idx in shuffled_indices:
                piece_name, perf_key, ioi_array = pool[idx]
                if piece_name not in used_pieces:
                    selected.append((perf_key, ioi_array))
                    used_pieces.add(piece_name)
                if len(selected) == size:
                    break

            # If we couldn't get enough from different pieces, allow repeats
            if len(selected) < size:
                shuffled_indices = rng.permutation(len(pool))
                for idx in shuffled_indices:
                    piece_name, perf_key, ioi_array = pool[idx]
                    selected.append((perf_key, ioi_array))
                    if len(selected) == size:
                        break

            surrogate = {}
            for i, (perf_key, ioi_array) in enumerate(selected):
                surrogate[f"surr_{i+1}"] = ioi_array

            surrogates.append(surrogate)

    return surrogates


def granger_causality_test(ioi_dict, max_lag=20, alpha=0.05):
    "Test pairwise Granger causality between all performers in a piece."
    performers = sorted(ioi_dict.keys())
    # Use DataFrame so statsmodels knows column names for test_causality
    data = pd.DataFrame({p: ioi_dict[p] for p in performers})
    n = len(data)

    # Cap lag same as VAR
    k = len(performers)
    effective_max_lag = min(max_lag, int(n * 0.8) // (5 * k))
    if effective_max_lag < 1:
        raise ValueError(f"Not enough data for Granger test: {n} obs, {k} performers")

    var_model = VAR(data)
    aic_values = {}
    for lag in range(1, effective_max_lag + 1):
        try:
            result = var_model.fit(lag)
            aic_values[lag] = result.aic
        except Exception:
            continue

    if not aic_values:
        raise ValueError("Could not fit VAR model for Granger test")

    best_lag = min(aic_values, key=aic_values.get)
    fitted = var_model.fit(best_lag)

    results = {}
    for i, caused in enumerate(performers):
        for j, causing in enumerate(performers):
            if i == j:
                continue
            try:
                # F-test is more conservative for small samples, which matters here because some pieces have short sequences
                test = fitted.test_causality(caused, [causing], kind='f')
                results[(caused, causing)] = {
                    'f_stat': test.test_statistic,
                    'p_value': test.pvalue,
                    'significant': test.pvalue < alpha,
                    'lag': best_lag,
                }
            except Exception as e:
                results[(caused, causing)] = {
                    'f_stat': np.nan,
                    'p_value': np.nan,
                    'significant': False,
                    'lag': best_lag,
                    'error': str(e),
                }

    return results

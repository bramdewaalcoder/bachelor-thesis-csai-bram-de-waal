"""
Parses note annotation files, computes inter-onset intervals (IOIs),
and handles outliers.
"""

import re
from pathlib import Path
import numpy as np


def parse_notes_filename(filename):
    "Extracts (track_number, instrument, piece_number, piece_name) from a URMP Notes filename."
    filename = Path(filename).name

    # Pattern: Notes_{track_n}_{instrument}_{piece_N}_{piece_name}.txt
    pattern = r'Notes_(\d+)_([a-z]+)_(\d+)_(.+)\.txt'
    match = re.match(pattern, filename, re.IGNORECASE)

    if not match:
        raise ValueError(f"Unexpected Notes filename format: {filename}")

    track_number = int(match.group(1))
    instrument_abbr = match.group(2)
    piece_number = int(match.group(3))
    piece_name = match.group(4)

    return track_number, instrument_abbr, piece_number, piece_name


def load_piece_iois(piece_dir, outlier_threshold=3.0):
    "Loads IOIs for all performers in a piece, outlier replacement above mean + 3*SD."
    piece_path = Path(piece_dir)
    notes_files = sorted(piece_path.glob('Notes_*.txt'))

    iois_by_instrument = {}

    for notes_file in notes_files:
        try:
            track_number, instrument, _, _ = parse_notes_filename(notes_file.name)

            data = np.loadtxt(notes_file)

            # Handle single-note case
            if data.ndim == 1:
                data = data.reshape(1, -1)

            onset_times = data[:, 0]

            if len(onset_times) < 2:
                continue

            iois = np.diff(onset_times)

            # 3 SD is standard, one sided because large IOIs are rests between phrases, not anomalies. Replacing with the mean keeps sequence length
            # and the alignment between performers intact
            mean_ioi = np.mean(iois)
            std_ioi = np.std(iois)
            threshold = mean_ioi + outlier_threshold * std_ioi

            iois_cleaned = iois.copy()
            iois_cleaned[iois > threshold] = mean_ioi

            # Composite key for multiple performers of same instrument
            performer_key = f"{instrument}_{track_number}"
            iois_by_instrument[performer_key] = iois_cleaned

        except (ValueError, OSError) as e:
            print(f"Skipping {notes_file.name}: {e}")
            continue

    return iois_by_instrument


def load_all_pieces(dataset_dir):
    "Loads IOIs for all pieces in the URMP dataset."
    dataset_path = Path(dataset_dir)

    if not dataset_path.exists():
        raise ValueError(f"Dataset directory not found: {dataset_dir}")

    all_pieces = {}

    for piece_dir in sorted(dataset_path.iterdir()):
        if not piece_dir.is_dir():
            continue

        # Skip hidden directories
        if piece_dir.name.startswith('.'):
            continue

        piece_name = piece_dir.name
        iois = load_piece_iois(piece_dir, outlier_threshold=3.0)

        # Only include pieces that have at least one valid performer
        if iois:
            all_pieces[piece_name] = iois

    return all_pieces   


def tempo_normalize_iois(ioi_dict):
    "Divides each performer's IOIs by their mean to remove absolute tempo differences."
    normalized = {}
    # dividing by each performer's mean strips absolute tempo so the model captures relative timing fluctuation, not who plays faster
    for performer_key, ioi_array in ioi_dict.items():
        mean_ioi = np.mean(ioi_array)
        if mean_ioi > 0:
            normalized[performer_key] = ioi_array / mean_ioi
        else:
            normalized[performer_key] = ioi_array.copy()
    return normalized


def normalize_ioi_sequences(ioi_dict, method='resample', target_length=None):
    "Aligns IOI sequences to a common length via 'resample' (linear interpolation) or 'truncate'."
    if not ioi_dict:
        raise ValueError("ioi_dict cannot be empty")

    if method not in ['resample', 'truncate']:
        raise ValueError(f"method must be 'resample' or 'truncate', got '{method}'")

    normalized_dict = {}

    # resample is the default, preserves the full temporal sequence of each part, truncate would drop the back half of longer sequences, which
    # would lose timing behavior at end of phrases. truncate is is only kept as alternative method for preprocesssing robustness check in notebook 05
    if method == 'resample':
        if target_length is None:
            lengths = [len(ioi_array) for ioi_array in ioi_dict.values()]
            target_length = int(round(np.mean(lengths)))

        for performer_key, ioi_array in ioi_dict.items():
            original_length = len(ioi_array)

            if original_length == target_length:
                # No resampling needed
                normalized_dict[performer_key] = ioi_array.copy()
            else:
                original_indices = np.arange(original_length)
                target_indices = np.linspace(0, original_length - 1, target_length)
                resampled = np.interp(target_indices, original_indices, ioi_array)
                normalized_dict[performer_key] = resampled

    elif method == 'truncate':
        min_length = min(len(ioi_array) for ioi_array in ioi_dict.values())
        for performer_key, ioi_array in ioi_dict.items():
            normalized_dict[performer_key] = ioi_array[:min_length].copy()

    return normalized_dict


def compute_autocorrelation(ioi_array, max_lag=20):
    "Computes autocorrelation of an IOI sequence at lags 1..max_lag (NaN for lags >= sequence length)."
    ioi_array = np.asarray(ioi_array)

    if len(ioi_array) < 2:
        raise ValueError("ioi_array must have at least 2 elements")

    mean = np.mean(ioi_array)
    centered = ioi_array - mean
    variance = np.var(ioi_array)

    # Handle zero variance case
    if variance == 0:
        return np.zeros(max_lag)

    autocorr = np.zeros(max_lag)

    for lag in range(1, max_lag + 1):
        if lag >= len(ioi_array):
     
            autocorr[lag - 1] = np.nan
        else:
            covariance = np.mean(centered[:-lag] * centered[lag:])
            autocorr[lag - 1] = covariance / variance

    return autocorr

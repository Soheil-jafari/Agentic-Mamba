"""
Preprocessing module.

Handles RUL label generation, sliding-window creation, Min-Max scaling,
and train/validation/test splitting.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.preprocessing import MinMaxScaler

from src.data.ingestion import get_feature_columns


def add_rul_labels(df: pd.DataFrame, max_rul: int = 125) -> pd.DataFrame:
    """
    Compute piece-wise linear RUL labels for each unit in the training set.

    RUL is clipped to *max_rul* (early-degradation plateau).

    Args:
        df: Raw CMAPSS DataFrame with 'unit_id' and 'cycle' columns.
        max_rul: Maximum RUL ceiling value.

    Returns:
        DataFrame with an added 'RUL' column.
    """
    df = df.copy()
    max_cycle_per_unit = df.groupby("unit_id")["cycle"].max()
    df["max_cycle"] = df["unit_id"].map(max_cycle_per_unit)
    df["RUL"] = (df["max_cycle"] - df["cycle"]).clip(upper=max_rul)
    df.drop(columns=["max_cycle"], inplace=True)
    return df


def fit_scaler(df: pd.DataFrame, feature_cols: List[str]) -> MinMaxScaler:
    """Fit a MinMaxScaler on training data features."""
    scaler = MinMaxScaler()
    scaler.fit(df[feature_cols].values)
    return scaler


def apply_scaler(df: pd.DataFrame, feature_cols: List[str], scaler: MinMaxScaler) -> pd.DataFrame:
    """Apply a fitted scaler to feature columns in-place."""
    df = df.copy()
    df[feature_cols] = scaler.transform(df[feature_cols].values)
    return df


def create_windows(
    df: pd.DataFrame,
    feature_cols: List[str],
    window_size: int = 30,
    label_col: str = "RUL",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build sliding windows of shape (N, window_size, n_features) over each unit's time series.

    Args:
        df: DataFrame sorted by unit_id and cycle.
        feature_cols: List of feature column names.
        window_size: Number of time steps per window.
        label_col: Target column name.

    Returns:
        X: np.ndarray of shape (N, window_size, n_features)
        y: np.ndarray of shape (N,)
    """
    X_list, y_list = [], []
    for _, unit_df in df.groupby("unit_id"):
        unit_df = unit_df.sort_values("cycle")
        features = unit_df[feature_cols].values
        labels = unit_df[label_col].values
        n = len(features)
        if n < window_size:
            continue
        for i in range(n - window_size + 1):
            X_list.append(features[i : i + window_size])
            y_list.append(labels[i + window_size - 1])

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    logger.debug(f"Created {len(X)} windows of shape {X.shape[1:]}")
    return X, y


def create_test_windows(
    df: pd.DataFrame,
    feature_cols: List[str],
    window_size: int = 30,
) -> np.ndarray:
    """
    Build the last window for each unit in the test set.

    Args:
        df: Test DataFrame.
        feature_cols: Feature column names.
        window_size: Number of time steps per window.

    Returns:
        X: np.ndarray of shape (n_units, window_size, n_features)
    """
    X_list = []
    for _, unit_df in df.groupby("unit_id"):
        unit_df = unit_df.sort_values("cycle")
        features = unit_df[feature_cols].values
        n = len(features)
        if n >= window_size:
            X_list.append(features[-window_size:])
        else:
            # Pad with first row if series shorter than window
            pad = np.tile(features[0], (window_size - n, 1))
            X_list.append(np.vstack([pad, features]))
    return np.array(X_list, dtype=np.float32)


def train_val_split(
    X: np.ndarray,
    y: np.ndarray,
    val_size: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Random train/validation split (window-level). Kept for backwards compat."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    split = int(len(X) * (1 - val_size))
    train_idx, val_idx = idx[:split], idx[split:]
    return X[train_idx], X[val_idx], y[train_idx], y[val_idx]


def unit_holdout_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    window_size: int = 30,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Unit-level holdout validation split that mirrors the test setup.

    Holds out val_fraction of training units entirely.
    - Training:   all sliding windows from the remaining units.
    - Validation: for each held-out unit, a single window taken at a random
                  cutoff between 50–80% of its life (NOT the last cycle).
                  This mirrors exactly how test units are evaluated, so
                  val loss is a reliable proxy for test loss.

    Why NOT the last window:
        Training units run to full failure → last cycle RUL = 0 for every unit.
        Using the last window makes all val labels = 0, the model learns to
        predict 0 everywhere, and train MSE collapses to mean(y²) ≈ 75² = 5625.
    """
    rng = np.random.default_rng(seed)
    unit_ids = df["unit_id"].unique()
    n_val = max(2, int(len(unit_ids) * val_fraction))
    val_unit_ids = set(rng.choice(unit_ids, size=n_val, replace=False))
    train_unit_ids = [u for u in unit_ids if u not in val_unit_ids]

    train_sub = df[df["unit_id"].isin(train_unit_ids)]
    val_sub   = df[df["unit_id"].isin(val_unit_ids)]

    X_train, y_train = create_windows(train_sub, feature_cols, window_size)

    # Val: one mid-life window per held-out unit (cutoff at 50–80% of life)
    X_val_list, y_val_list = [], []
    for uid in sorted(val_unit_ids):
        unit = val_sub[val_sub["unit_id"] == uid].sort_values("cycle")
        n = len(unit)
        cutoff = int(rng.integers(int(n * 0.50), int(n * 0.80) + 1))
        cutoff = max(window_size, cutoff)

        rows = unit.iloc[cutoff - window_size : cutoff]
        features = rows[feature_cols].values.astype(np.float32)
        if len(features) < window_size:
            pad = np.tile(features[0:1], (window_size - len(features), 1))
            features = np.vstack([pad, features])

        X_val_list.append(features)
        y_val_list.append(float(unit["RUL"].iloc[cutoff - 1]))

    X_val = np.array(X_val_list, dtype=np.float32)
    y_val = np.array(y_val_list, dtype=np.float32)

    logger.info(
        f"Unit-holdout split: {len(train_unit_ids)} train units "
        f"({len(X_train)} windows) | {len(val_unit_ids)} val units, "
        f"val RUL range [{y_val.min():.0f}, {y_val.max():.0f}]"
    )
    return X_train, X_val, y_train, y_val


def run_preprocessing(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rul_series: pd.Series,
    processed_path: str | Path,
    window_size: int = 30,
    max_rul: int = 125,
    val_size: float = 0.1,
) -> Dict[str, np.ndarray]:
    """
    Full preprocessing pipeline: label → scale → window → split → save.

    Args:
        train_df: Raw training DataFrame.
        test_df: Raw test DataFrame.
        rul_series: Ground-truth RUL for test units.
        processed_path: Directory to save numpy arrays and scaler.
        window_size: Sliding window size.
        max_rul: RUL clip ceiling.
        val_size: Fraction of training data reserved for validation.

    Returns:
        Dictionary with keys 'X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test'.
    """
    processed_path = Path(processed_path)
    processed_path.mkdir(parents=True, exist_ok=True)

    feature_cols = get_feature_columns()

    # Labels
    train_df = add_rul_labels(train_df, max_rul=max_rul)

    # Scaler fitted on training features only
    scaler = fit_scaler(train_df, feature_cols)
    train_df = apply_scaler(train_df, feature_cols, scaler)
    test_df = apply_scaler(test_df, feature_cols, scaler)

    # Unit-holdout split: val uses last-window-of-new-unit (same structure as test)
    X_train, X_val, y_train, y_val = unit_holdout_split(
        train_df, feature_cols, window_size=window_size, val_fraction=val_size
    )

    X_test = create_test_windows(test_df, feature_cols, window_size=window_size)
    y_test = rul_series.values.astype(np.float32)

    arrays = {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }

    for name, arr in arrays.items():
        np.save(processed_path / f"{name}.npy", arr)
        logger.info(f"Saved {name}: {arr.shape}")

    # Save scaler
    with open(processed_path / "scaler.pkl", "wb") as fh:
        pickle.dump(scaler, fh)
    logger.success(f"Preprocessing complete. Files saved to {processed_path}")

    return arrays


def load_processed(processed_path: str | Path) -> Dict[str, np.ndarray]:
    """Load preprocessed arrays from disk."""
    processed_path = Path(processed_path)
    keys = ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]
    arrays = {}
    for key in keys:
        fp = processed_path / f"{key}.npy"
        if not fp.exists():
            raise FileNotFoundError(f"{fp} not found. Run setup_data.py first.")
        arrays[key] = np.load(fp)
    return arrays

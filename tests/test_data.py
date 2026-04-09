"""
Tests for the data ingestion and preprocessing modules.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.ingestion import (
    CMAPSS_COLUMNS,
    _generate_synthetic_cmapss,
    get_feature_columns,
    load_cmapss_raw,
)
from src.data.preprocessing import (
    add_rul_labels,
    create_test_windows,
    create_windows,
    fit_scaler,
    run_preprocessing,
    train_val_split,
)


# ── Ingestion tests ───────────────────────────────────────────────────

def test_generate_synthetic_cmapss(tmp_path):
    """Synthetic data generation produces expected files."""
    _generate_synthetic_cmapss(tmp_path)
    assert (tmp_path / "train_FD001.txt").exists()
    assert (tmp_path / "test_FD001.txt").exists()
    assert (tmp_path / "RUL_FD001.txt").exists()


def test_load_cmapss_raw(tmp_path):
    """load_cmapss_raw returns correctly shaped DataFrames."""
    _generate_synthetic_cmapss(tmp_path)
    train_df, test_df, rul = load_cmapss_raw(tmp_path, subset="FD001")
    assert isinstance(train_df, pd.DataFrame)
    assert "unit_id" in train_df.columns
    assert "cycle" in train_df.columns
    assert len(rul) == test_df["unit_id"].nunique()


def test_get_feature_columns():
    """Feature columns list has expected size and no dropped sensors."""
    cols = get_feature_columns()
    assert len(cols) > 0
    assert "sensor_1" not in cols  # should be dropped
    assert "op_1" in cols


# ── Preprocessing tests ───────────────────────────────────────────────

def _make_toy_df(n_units: int = 5, max_cycles: int = 50) -> pd.DataFrame:
    """Create a tiny DataFrame for preprocessing tests."""
    rng = np.random.default_rng(0)
    rows = []
    for uid in range(1, n_units + 1):
        for cycle in range(1, max_cycles + 1):
            row = [uid, cycle] + [0.0] * 3 + rng.random(21).tolist()
            rows.append(row)
    return pd.DataFrame(rows, columns=CMAPSS_COLUMNS)


def test_add_rul_labels():
    df = _make_toy_df()
    df_rul = add_rul_labels(df, max_rul=125)
    assert "RUL" in df_rul.columns
    assert df_rul["RUL"].min() >= 0
    assert df_rul["RUL"].max() <= 125


def test_create_windows():
    df = _make_toy_df(n_units=3, max_cycles=60)
    df = add_rul_labels(df)
    feature_cols = get_feature_columns()
    X, y = create_windows(df, feature_cols, window_size=30)
    assert X.ndim == 3
    assert X.shape[1] == 30
    assert X.shape[2] == len(feature_cols)
    assert len(X) == len(y)


def test_create_test_windows_short_series():
    """Units with fewer cycles than window_size should be padded."""
    df = _make_toy_df(n_units=2, max_cycles=10)
    feature_cols = get_feature_columns()
    X = create_test_windows(df, feature_cols, window_size=30)
    assert X.shape == (2, 30, len(feature_cols))


def test_train_val_split_proportions():
    X = np.zeros((100, 30, 5))
    y = np.zeros(100)
    X_tr, X_v, y_tr, y_v = train_val_split(X, y, val_size=0.2)
    assert len(X_tr) == 80
    assert len(X_v) == 20


def test_run_preprocessing(tmp_path):
    """Full preprocessing pipeline produces expected array shapes."""
    _generate_synthetic_cmapss(tmp_path)
    train_df, test_df, rul = load_cmapss_raw(tmp_path, "FD001")
    arrays = run_preprocessing(
        train_df, test_df, rul,
        processed_path=tmp_path / "processed",
        window_size=20, max_rul=125, val_size=0.1,
    )
    for key in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]:
        assert key in arrays
    assert arrays["X_train"].shape[1] == 20  # window_size

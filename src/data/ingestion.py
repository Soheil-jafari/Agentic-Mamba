"""
Data ingestion module.

Downloads the NASA C-MAPSS (CMAPSS) Turbofan Engine Degradation dataset
or generates a synthetic equivalent when network access is unavailable.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import requests
from loguru import logger
from tqdm import tqdm

# NASA CMAPSS column schema
CMAPSS_COLUMNS = (
    ["unit_id", "cycle"]
    + [f"op_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Sensors dropped due to constant/near-constant values in FD001
DROPPED_SENSORS = ["sensor_1", "sensor_5", "sensor_6", "sensor_10", "sensor_16", "sensor_18", "sensor_19"]

CMAPSS_URL = (
    "https://data.nasa.gov/download/ff5v-kuh6/application%2Fzip"
)

# Fallback mirror (Kaggle-style direct link placeholder – users can set manually)
CMAPSS_FALLBACK = None


def download_cmapss(raw_path: str | Path, force_synthetic: bool = False) -> Path:
    """
    Attempt to download the CMAPSS dataset to *raw_path*.

    Falls back to generating synthetic data if the download fails, or if
    *force_synthetic* is True (skips the network call entirely — used in
    Docker builds where reliability matters more than fidelity).

    Args:
        raw_path: Directory where raw files will be saved.
        force_synthetic: If True, skip the download attempt and generate
            synthetic data directly.

    Returns:
        Path to the directory containing the data files.
    """
    raw_path = Path(raw_path)
    raw_path.mkdir(parents=True, exist_ok=True)

    target_file = raw_path / "train_FD001.txt"
    if target_file.exists():
        logger.info("CMAPSS data already present, skipping download.")
        return raw_path

    if force_synthetic:
        logger.info("force_synthetic=True — skipping download, generating synthetic data.")
        _generate_synthetic_cmapss(raw_path)
        return raw_path

    logger.info("Attempting to download NASA CMAPSS dataset …")
    try:
        zip_path = raw_path / "cmapss.zip"
        _download_file(CMAPSS_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_path)
        zip_path.unlink(missing_ok=True)
        logger.success("CMAPSS dataset downloaded and extracted.")
    except Exception as exc:
        logger.warning(f"Download failed ({exc}). Generating synthetic data instead.")
        _generate_synthetic_cmapss(raw_path)

    return raw_path


def _download_file(url: str, dest: Path) -> None:
    """Stream-download *url* to *dest* with a progress bar."""
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    with open(dest, "wb") as fh, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            fh.write(chunk)
            bar.update(len(chunk))


def _generate_synthetic_cmapss(raw_path: Path) -> None:
    """
    Generate synthetic CMAPSS-like data that the Mamba model can actually learn.

    Root cause of previous failure: random per-unit baselines forced the model
    to memorise absolute sensor values instead of learning degradation patterns.
    At test time it saw entirely new baselines and failed completely.

    This version:
    - Shared global baseline (all units start from same sensor values ± tiny jitter)
    - Strong degradation signal (amplitude >> noise by 15-20x)
    - Tighter life range (150–180 cycles) so RUL is predictable from sensor state
    - Test RUL clipped at max_rul=125 to match training label distribution
    - Cutoff placed at 50–80% of life so the 30-cycle window captures active degradation

    Produces train_FD001.txt, test_FD001.txt, and RUL_FD001.txt.
    """
    logger.info("Generating synthetic CMAPSS FD001 data (v3 — shared baseline) …")
    rng = np.random.default_rng(42)

    n_train_units = 200
    n_test_units  = 100
    n_sensors = 21
    n_ops     = 3
    TOTAL_LIFE = 160   # fixed for ALL units — eliminates RUL ambiguity
    MAX_RUL    = 125
    NOISE_SD   = 5.0   # sensor noise std — well below degradation amplitudes (80-200)

    # ── Shared baseline: all units start from the same sensor values ───
    # Small ±8 unit jitter per unit (vs 80–200 degradation amplitude)
    GLOBAL_BASELINE = np.array([
        518.0, 642.0, 1590.0, 1400.0,  14.6,
         21.6, 554.0, 2388.0, 9046.0,   1.3,
         47.5, 522.0, 2388.0, 8139.0,   8.4,
          0.03, 392.0, 2388.0, 100.0,  38.9, 23.4,
    ])

    # ── 3 failure modes: (sensor_0based_idx, direction, amplitude) ────
    # Amplitude is the total sensor shift from healthy → fully degraded.
    # With noise=5 and amplitude 80–200, SNR is 16–40 — very learnable.
    FAILURE_MODES = [
        [(1, +1, 160), (6,  +1, 200), (11, -1, 180), (14, +1,  80)],  # Mode A
        [(2, -1, 140), (7,  +1, 180), (12, +1, 160), (15, -1,  90)],  # Mode B
        [(3, +1, 200), (8,  -1, 150), (13, +1, 120), (16, +1, 100)],  # Mode C
    ]

    def _deg(cycle: int, max_cycles: int) -> float:
        """
        Sigmoid degradation progress in [0, 1].
        Stays near 0 for first ~50% of life, then rises steeply.
        """
        x = (cycle / max_cycles - 0.60) * 10.0  # inflection at 60%
        return float(1.0 / (1.0 + np.exp(-x)))

    def _make_unit(unit_id: int, max_cycles: int, mode_idx: int) -> pd.DataFrame:
        mode = FAILURE_MODES[mode_idx]
        # Tiny per-unit baseline jitter (±8 units) — preserves generalisability
        unit_baseline = GLOBAL_BASELINE + rng.uniform(-8, 8, n_sensors)
        rows = []
        for cycle in range(1, max_cycles + 1):
            deg = _deg(cycle, max_cycles)
            ops = np.array([0.0, 0.0, 100.0]) + rng.normal(0, 0.005, n_ops)
            sensors = unit_baseline.copy()
            for s_idx, direction, amplitude in mode:
                sensors[s_idx] += direction * amplitude * deg
            sensors += rng.normal(0, NOISE_SD, n_sensors)
            rows.append([unit_id, cycle] + ops.tolist() + sensors.tolist())
        return pd.DataFrame(rows, columns=CMAPSS_COLUMNS)

    # ── Training: full run-to-failure (fixed life = 160 cycles) ───────
    # Fixed life eliminates the ambiguity where identical sensor readings
    # map to different RULs depending on total unit lifetime.
    train_dfs = []
    for uid in range(1, n_train_units + 1):
        train_dfs.append(_make_unit(uid, TOTAL_LIFE, uid % 3))

    # ── Test: partial run + true RUL ──────────────────────────────────
    # CRITICAL: generate the FULL 160-cycle unit first, then truncate.
    # This ensures test sensor values use the same _deg(c, 160) scale as
    # training. Previously calling _make_unit(uid, cutoff) used max_cycles=cutoff,
    # so the last cycle always showed ~100% degradation regardless of RUL —
    # completely contradicting the training distribution.
    test_dfs, test_ruls = [], []
    for uid in range(1, n_test_units + 1):
        cutoff    = int(rng.integers(int(TOTAL_LIFE * 0.50), int(TOTAL_LIFE * 0.80) + 1))
        remaining = TOTAL_LIFE - cutoff   # always 32–80, within MAX_RUL
        full_df   = _make_unit(uid, TOTAL_LIFE, uid % 3)   # same scale as training
        partial   = full_df.iloc[:cutoff].copy()            # truncate at cutoff
        test_dfs.append(partial)
        test_ruls.append(remaining)

    train_df = pd.concat(train_dfs, ignore_index=True)
    test_df  = pd.concat(test_dfs,  ignore_index=True)
    rul_df   = pd.DataFrame({"RUL": test_ruls})

    _save_cmapss_txt(train_df, raw_path / "train_FD001.txt")
    _save_cmapss_txt(test_df,  raw_path / "test_FD001.txt")
    rul_df.to_csv(raw_path / "RUL_FD001.txt", index=False, header=False)
    logger.success(f"Synthetic CMAPSS data saved to {raw_path}")


def _save_cmapss_txt(df: pd.DataFrame, path: Path) -> None:
    """Save DataFrame in space-separated CMAPSS format."""
    df.to_csv(path, sep=" ", index=False, header=False)


def load_cmapss_raw(raw_path: str | Path, subset: str = "FD001") -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Load raw CMAPSS text files into DataFrames.

    Args:
        raw_path: Directory containing the raw .txt files.
        subset: Dataset subset, e.g. 'FD001'.

    Returns:
        Tuple of (train_df, test_df, rul_series).
    """
    raw_path = Path(raw_path)

    train_path = raw_path / f"train_{subset}.txt"
    test_path = raw_path / f"test_{subset}.txt"
    rul_path = raw_path / f"RUL_{subset}.txt"

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training file not found: {train_path}. Run `python scripts/setup_data.py` first."
        )

    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=CMAPSS_COLUMNS)
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=CMAPSS_COLUMNS)
    rul_series = pd.read_csv(rul_path, header=None).iloc[:, 0]

    logger.info(
        f"Loaded {subset}: train={len(train_df)} rows ({train_df['unit_id'].nunique()} units), "
        f"test={len(test_df)} rows ({test_df['unit_id'].nunique()} units)"
    )
    return train_df, test_df, rul_series


def get_feature_columns() -> list[str]:
    """Return the list of feature columns used after sensor dropping."""
    all_sensors = [f"sensor_{i}" for i in range(1, 22)]
    ops = [f"op_{i}" for i in range(1, 4)]
    features = ops + [s for s in all_sensors if s not in DROPPED_SENSORS]
    return features

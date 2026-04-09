"""
Pytest configuration and shared fixtures.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Ensure project root on path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.data.database import Base, init_db
from src.models.mamba_model import MambaRegressor


# ── Constants ──────────────────────────────────────────────────────────
N_FEATURES = 17  # 3 ops + 14 sensors after dropping
WINDOW_SIZE = 30
BATCH_SIZE = 8


# ── Fixtures ───────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def n_features() -> int:
    return N_FEATURES


@pytest.fixture(scope="session")
def window_size() -> int:
    return WINDOW_SIZE


@pytest.fixture
def small_model() -> MambaRegressor:
    """A small MambaRegressor for fast unit tests."""
    return MambaRegressor(
        n_features=N_FEATURES,
        d_model=16,
        d_state=4,
        d_conv=2,
        n_layers=2,
        dropout=0.0,
    )


@pytest.fixture
def random_batch() -> tuple:
    """Random (X, y) batch for model tests."""
    X = torch.randn(BATCH_SIZE, WINDOW_SIZE, N_FEATURES)
    y = torch.abs(torch.randn(BATCH_SIZE)) * 50
    return X, y


@pytest.fixture
def synthetic_arrays() -> dict:
    """Small synthetic train/val/test numpy arrays."""
    rng = np.random.default_rng(42)
    return {
        "X_train": rng.random((200, WINDOW_SIZE, N_FEATURES)).astype(np.float32),
        "y_train": (rng.random(200) * 125).astype(np.float32),
        "X_val": rng.random((40, WINDOW_SIZE, N_FEATURES)).astype(np.float32),
        "y_val": (rng.random(40) * 125).astype(np.float32),
        "X_test": rng.random((20, WINDOW_SIZE, N_FEATURES)).astype(np.float32),
        "y_test": (rng.random(20) * 125).astype(np.float32),
    }


@pytest.fixture
def temp_db(tmp_path) -> str:
    """Initialise a temporary SQLite database for testing."""
    db_url = f"sqlite:///{tmp_path}/test.db"
    init_db(db_url=db_url)
    return db_url


@pytest.fixture
def test_client(temp_db):
    """FastAPI TestClient with a temporary database."""
    import os
    os.environ["DB_URL"] = temp_db

    from fastapi.testclient import TestClient
    from src.api.main import create_app

    application = create_app()
    with TestClient(application) as client:
        yield client

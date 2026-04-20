"""
ONE-COMMAND setup script.

Downloads (or generates) the NASA CMAPSS dataset, runs the full
preprocessing pipeline, seeds the SQLite database, and saves
processed numpy arrays ready for training.

Usage:
    python scripts/setup_data.py
    python scripts/setup_data.py --dataset synthetic  # force synthetic
    python scripts/setup_data.py --subset FD001
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root on path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import typer
import yaml
from loguru import logger
from rich.console import Console
from rich.panel import Panel

from src.data.database import init_db, seed_assets, seed_sensor_readings
from src.data.ingestion import download_cmapss, get_feature_columns, load_cmapss_raw
from src.data.preprocessing import run_preprocessing

console = Console()
app = typer.Typer(help="Agentic-Mamba data setup script.")


@app.command()
def main(
    dataset: str = typer.Option("CMAPSS", help="Dataset type: CMAPSS or synthetic"),
    subset: str = typer.Option("FD001", help="CMAPSS subset: FD001, FD002, FD003, FD004"),
    config_path: str = typer.Option("config/config.yaml", help="Path to config file"),
    seed_db: bool = typer.Option(True, help="Whether to seed the database"),
) -> None:
    """Download/generate data, preprocess, and seed the database."""
    console.print(Panel.fit("🚀 Agentic-Mamba — Data Setup", style="bold blue"))

    # Load config
    with open(ROOT / config_path) as fh:
        cfg = yaml.safe_load(fh)

    data_cfg = cfg["data"]
    raw_path = ROOT / data_cfg["raw_path"]
    processed_path = ROOT / data_cfg["processed_path"]
    window_size = data_cfg["window_size"]
    max_rul = data_cfg["max_rul"]
    val_size = data_cfg["val_size"]

    # Step 1: Download / generate data
    force_synthetic = dataset.lower() == "synthetic"
    console.print(
        f"\n[bold cyan]Step 1/4:[/] "
        f"{'Generating synthetic dataset (offline)' if force_synthetic else 'Downloading / generating dataset'} …"
    )
    download_cmapss(raw_path, force_synthetic=force_synthetic)

    # Step 2: Load raw data
    console.print("[bold cyan]Step 2/4:[/] Loading raw data …")
    train_df, test_df, rul_series = load_cmapss_raw(raw_path, subset=subset)

    # Step 3: Preprocess
    console.print("[bold cyan]Step 3/4:[/] Preprocessing (windowing, scaling, splitting) …")
    arrays = run_preprocessing(
        train_df=train_df,
        test_df=test_df,
        rul_series=rul_series,
        processed_path=processed_path,
        window_size=window_size,
        max_rul=max_rul,
        val_size=val_size,
    )

    # Step 4: Seed database
    if seed_db:
        console.print("[bold cyan]Step 4/4:[/] Seeding database …")
        init_db()
        unit_ids = sorted(train_df["unit_id"].unique().tolist())
        seed_assets(unit_ids)
        feature_cols = get_feature_columns()
        seed_sensor_readings(train_df, feature_cols)
    else:
        console.print("[bold cyan]Step 4/4:[/] Skipping database seeding (--no-seed-db).")

    # Summary
    console.print(
        Panel.fit(
            f"[bold green]✅ Setup complete![/]\n\n"
            f"  X_train: {arrays['X_train'].shape}\n"
            f"  X_val:   {arrays['X_val'].shape}\n"
            f"  X_test:  {arrays['X_test'].shape}\n\n"
            f"  Processed files → {processed_path}\n"
            f"  Database seeded with {train_df['unit_id'].nunique()} assets\n\n"
            f"[bold]Next step:[/] python scripts/train_model.py",
            style="bold green",
        )
    )


if __name__ == "__main__":
    app()

"""
ONE-COMMAND training script.

Loads preprocessed arrays, trains the Mamba SSM regressor with early stopping,
evaluates on the test set, and saves the checkpoint.

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --epochs 30 --batch-size 32
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import typer
import yaml
from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.data.ingestion import get_feature_columns
from src.data.preprocessing import load_processed
from src.models.evaluator import evaluate
from src.models.mamba_model import MambaRegressor
from src.models.trainer import load_checkpoint, train

console = Console()
app = typer.Typer(help="Agentic-Mamba model training script.")


@app.command()
def main(
    config_path: str = typer.Option("config/config.yaml", help="Path to config file"),
    epochs: int = typer.Option(None, help="Override training epochs"),
    batch_size: int = typer.Option(None, help="Override batch size"),
    lr: float = typer.Option(None, help="Override learning rate"),
) -> None:
    """Train the Mamba RUL regressor and save checkpoint."""
    console.print(Panel.fit("🧠 Agentic-Mamba — Model Training", style="bold magenta"))

    with open(ROOT / config_path) as fh:
        cfg = yaml.safe_load(fh)

    model_cfg = cfg["model"]
    train_cfg = cfg["training"].copy()
    data_cfg = cfg["data"]

    # CLI overrides
    if epochs is not None:
        train_cfg["epochs"] = epochs
    if batch_size is not None:
        train_cfg["batch_size"] = batch_size
    if lr is not None:
        train_cfg["learning_rate"] = lr

    # Load data
    processed_path = ROOT / data_cfg["processed_path"]
    console.print(f"[cyan]Loading preprocessed arrays from {processed_path} …[/]")
    arrays = load_processed(processed_path)

    X_train = arrays["X_train"]
    y_train = arrays["y_train"]
    X_val = arrays["X_val"]
    y_val = arrays["y_val"]
    X_test = arrays["X_test"]
    y_test = arrays["y_test"]

    console.print(
        f"  Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}"
    )

    # Build model
    feature_cols = get_feature_columns()
    n_features = len(feature_cols)
    model = MambaRegressor.from_config(model_cfg, n_features=n_features)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    console.print(f"\n[bold]Model:[/] MambaRegressor | Params: {n_params:,}")

    # Train
    checkpoint_path = ROOT / model_cfg["checkpoint_path"]
    console.print(f"\n[bold cyan]Training for {train_cfg['epochs']} epochs …[/]")
    history = train(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        cfg=train_cfg,
        checkpoint_path=checkpoint_path,
    )

    # Evaluate
    console.print("\n[bold cyan]Evaluating on test set …[/]")
    best_model = load_checkpoint(checkpoint_path, model)
    metrics, y_pred = evaluate(best_model, X_test, y_test)

    table = Table(title="Test Set Metrics", show_header=True, header_style="bold")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("RMSE", f"{metrics['rmse']:.4f}")
    table.add_row("MAE", f"{metrics['mae']:.4f}")
    table.add_row("R²", f"{metrics['r2']:.4f}")
    table.add_row("Inference (ms)", f"{metrics['inference_ms']:.1f}")
    console.print(table)

    console.print(
        Panel.fit(
            f"[bold green]✅ Training complete![/]\n\n"
            f"  Checkpoint saved to: {checkpoint_path}\n"
            f"  Best Val MSE: {min(history['val_loss']):.4f}\n"
            f"  Test RMSE: {metrics['rmse']:.4f} | MAE: {metrics['mae']:.4f} | R²: {metrics['r2']:.4f}\n\n"
            f"[bold]Next step:[/] python scripts/run_agent_demo.py",
            style="bold green",
        )
    )


if __name__ == "__main__":
    app()

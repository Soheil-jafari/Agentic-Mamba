"""
ONE-COMMAND agent demo script.

Runs the full LangChain ReAct risk agent on a sample asset and prints
the intervention plan to the terminal.

Usage:
    python scripts/run_agent_demo.py
    python scripts/run_agent_demo.py --unit-id 5
    python scripts/run_agent_demo.py --no-llm  # uses mock output (no API key needed)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

console = Console()
app = typer.Typer(help="Agentic-Mamba agent demo.")


def _run_mock_demo(unit_id: int) -> None:
    """Run a mock demo without the LLM (for testing without an API key)."""
    from src.agents.tools.db_query_tool import _query_asset_history
    from src.agents.tools.model_inference_tool import _run_model_inference
    from src.agents.tools.shap_explainer_tool import _run_shap_explanation
    from src.agents.tools.intervention_tool import _generate_intervention_plan
    from src.data.database import init_db

    console.print(Panel.fit("[bold yellow]Running in MOCK mode (no LLM)[/]"))

    init_db()

    # Step 1: DB query
    console.print("\n[bold cyan]Step 1:[/] Querying asset history …")
    history_raw = _query_asset_history(str(unit_id))
    history = json.loads(history_raw)
    if "error" in history:
        console.print(f"[red]Error: {history['error']}[/]")
        console.print("[yellow]Tip: Run `python scripts/setup_data.py` first.[/]")
        return
    console.print(f"  ✓ Found {history['summary']['n_readings']} readings for {history['asset']['name']}")

    # Step 2: Model inference
    console.print("\n[bold cyan]Step 2:[/] Running Mamba inference …")
    infer_raw = _run_model_inference(str(unit_id))
    infer = json.loads(infer_raw)
    if "error" in infer:
        console.print(f"[red]Error: {infer['error']}[/]")
        console.print("[yellow]Tip: Run `python scripts/train_model.py` first.[/]")
        return
    console.print(
        f"  ✓ RUL={infer['predicted_rul']:.1f} | Risk={infer['risk_score']:.3f} | Level={infer['risk_level']}"
    )

    # Step 3: SHAP
    console.print("\n[bold cyan]Step 3:[/] Computing SHAP feature importance …")
    shap_raw = _run_shap_explanation(str(unit_id))
    shap_result = json.loads(shap_raw)
    if "error" not in shap_result:
        top_feats = shap_result.get("top_features", [])[:3]
        console.print(
            "  ✓ Top features: " + ", ".join(f"{f['feature']}" for f in top_feats)
        )
    else:
        top_feats = []
        console.print(f"  [yellow]SHAP warning: {shap_result['error']}[/]")

    # Step 4: Intervention plan
    console.print("\n[bold cyan]Step 4:[/] Generating intervention plan …")
    plan_input = json.dumps({
        "unit_id": unit_id,
        "cycle": infer.get("current_cycle", 0),
        "predicted_rul": infer["predicted_rul"],
        "risk_score": infer["risk_score"],
        "risk_level": infer["risk_level"],
        "top_features": top_feats,
    })
    plan = _generate_intervention_plan(plan_input)

    console.print("\n")
    console.print(Panel(Markdown(plan), title=f"🔧 Intervention Plan — Unit {unit_id}", border_style="green"))


def _run_llm_demo(unit_id: int) -> None:
    """Run the full LangChain agent demo with an LLM."""
    import os
    if not os.getenv("OPENAI_API_KEY"):
        console.print(
            "[red]OPENAI_API_KEY not set.[/]\n"
            "Either set it in .env or use --no-llm for a mock run."
        )
        raise typer.Exit(1)

    from src.agents.risk_agent import run_risk_assessment
    result = run_risk_assessment(unit_id=unit_id)

    console.print("\n")
    console.print(Panel(Markdown(result["output"]), title=f"🤖 Agent Output — Unit {unit_id}", border_style="blue"))
    console.print(f"\n[dim]Agent used {len(result.get('intermediate_steps', []))} tool calls.[/]")


@app.command()
def main(
    unit_id: int = typer.Option(1, help="Asset unit_id to assess"),
    no_llm: bool = typer.Option(False, "--no-llm", help="Run mock demo without LLM (no API key needed)"),
) -> None:
    """Run the Agentic-Mamba risk assessment demo."""
    console.print(Panel.fit("🤖 Agentic-Mamba — Agent Demo", style="bold blue"))

    if no_llm:
        _run_mock_demo(unit_id)
    else:
        _run_llm_demo(unit_id)

    console.print(
        "\n[bold green]Demo complete![/] "
        "Start the API with [bold]make run[/] and open [bold]http://localhost:8501[/] for the dashboard."
    )


if __name__ == "__main__":
    app()

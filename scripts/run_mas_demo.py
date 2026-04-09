"""
Multi-Agent System Demo Script.

Simulates a fleet of N engines competing for the single maintenance crew.
Demonstrates the full MAS cycle:

  Phase 1 — SENSING     : Each engine agent reads its local sensor data
  Phase 2 — INFERENCE   : Each agent runs Mamba-SSM locally (edge intelligence)
  Phase 3 — BIDDING     : Each agent composes a bid and submits to the blackboard
  Phase 4 — NEGOTIATION : Coordinator reads all bids and ranks them
  Phase 5 — DECISION    : Coordinator selects winner, defers others, posts plan

Usage:
    python scripts/run_mas_demo.py                      # 5 engines, no LLM
    python scripts/run_mas_demo.py --n-engines 10       # 10 engines
    python scripts/run_mas_demo.py --use-llm            # with GPT-4o rationale
    python scripts/run_mas_demo.py --unit-ids 1 3 5 7   # specific engines
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import typer
from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from src.data.database import init_db
from src.mas.agent_fleet import build_fleet, run_fleet_cycle
from src.mas.communication_bus import get_global_bus
from src.mas.coordinator import CoordinatorAgent

console = Console()
app = typer.Typer(help="Agentic-Mamba — MAS negotiation demo")


def _print_bids_table(bids) -> None:
    table = Table(title="Engine Bids (Blackboard)", box=box.ROUNDED, show_header=True, header_style="bold cyan")
    table.add_column("Engine", justify="center")
    table.add_column("RUL", justify="right")
    table.add_column("Risk Score", justify="right")
    table.add_column("Level", justify="center")
    table.add_column("Failure Cost $k", justify="right")
    table.add_column("SHAP Urgency", justify="right")
    table.add_column("Top Features", justify="left")

    level_colors = {"CRITICAL": "red", "HIGH": "orange3", "MEDIUM": "yellow", "LOW": "green", "MINIMAL": "dim"}

    for bid in sorted(bids, key=lambda b: b.risk_score, reverse=True):
        color = level_colors.get(bid.risk_level, "white")
        table.add_row(
            f"[bold]{bid.unit_id}[/]",
            f"{bid.predicted_rul:.1f}",
            f"{bid.risk_score:.4f}",
            f"[{color}]{bid.risk_level}[/]",
            f"{bid.cost_of_failure:.0f}",
            f"{bid.shap_urgency:.4f}",
            ", ".join(bid.top_features[:3]),
        )
    console.print(table)


def _print_decision(decision) -> None:
    console.print(
        Panel.fit(
            f"[bold green]Winner: Engine {decision.winning_unit_id}[/]\n"
            f"[dim]{decision.rationale}[/]\n\n"
            f"[bold]Runner-ups:[/] {decision.runner_up_ids}\n"
            f"[bold]Deferred:[/] {decision.deferred_units}",
            title="🏆 Coordinator Decision",
            border_style="green",
        )
    )

    score_table = Table(title="Priority Scores", box=box.SIMPLE, show_header=True)
    score_table.add_column("Engine", justify="center")
    score_table.add_column("Priority Score", justify="right")
    score_table.add_column("Status", justify="center")

    sorted_scores = sorted(decision.priority_scores.items(), key=lambda x: x[1], reverse=True)
    for rank, (uid, score) in enumerate(sorted_scores):
        status = "[bold green]SELECTED[/]" if uid == decision.winning_unit_id else "[dim]deferred[/]"
        score_table.add_row(str(uid), f"{score:.6f}", status)
    console.print(score_table)

    console.print(Panel(Markdown(decision.coordinator_plan), title="📋 Coordinator Plan", border_style="blue"))


@app.command()
def main(
    n_engines: int = typer.Option(5, help="Number of engines in the fleet"),
    unit_ids: list[int] = typer.Option(None, help="Specific unit IDs (overrides --n-engines)"),
    cycle: int = typer.Option(100, help="Current operational cycle to simulate"),
    use_llm: bool = typer.Option(False, "--use-llm", help="Use GPT-4o for coordinator rationale"),
) -> None:
    """Run the MAS negotiation demo."""
    console.print(Panel.fit(
        "⚙️  [bold blue]Agentic-Mamba[/] — [bold]Multi-Agent Negotiation Demo[/]\n"
        "[dim]Fleet of engine agents competing for 1 maintenance crew[/]",
        border_style="blue",
    ))

    # ── Setup ─────────────────────────────────────────────────────────
    init_db()
    bus = get_global_bus()
    bus.reset(cycle)

    ids = unit_ids if unit_ids else list(range(1, n_engines + 1))
    console.print(f"\n[cyan]Fleet:[/] {len(ids)} engines | Unit IDs: {ids}")
    console.print(f"[cyan]Cycle:[/] {cycle} | [cyan]LLM:[/] {'GPT-4o' if use_llm else 'Rule-based (no API key needed)'}\n")

    # ── Build fleet ────────────────────────────────────────────────────
    try:
        fleet = build_fleet(unit_ids=ids, bus=bus)
    except FileNotFoundError as exc:
        console.print(f"[red]Error: {exc}[/]")
        console.print("[yellow]Run setup_data.py and train_model.py first.[/]")
        raise typer.Exit(1)

    # ── Phase 1-3: Fleet sensing, inference, bidding (parallel) ───────
    console.print("[bold cyan]Phase 1–3:[/] Fleet agents sensing → inference → bidding …")
    with console.status("[cyan]Engines running local Mamba inference …[/]"):
        results = run_fleet_cycle(fleet, current_cycle=cycle, n_workers=min(4, len(ids)))

    bids = bus.get_all_bids()
    successful = sum(1 for b in results.values() if b is not None)
    console.print(f"  ✓ {successful}/{len(ids)} engines submitted bids\n")

    if not bids:
        console.print("[yellow]No sensor data found. Run setup_data.py first.[/]")
        raise typer.Exit(1)

    # ── Phase 3 display: show bids table ──────────────────────────────
    console.print("[bold cyan]Phase 3:[/] Blackboard state — all bids received\n")
    _print_bids_table(bids)

    # Show partial observability note
    console.print(
        Panel.fit(
            "[dim]Partial Observability: Coordinator sees ONLY the metadata above.\n"
            "Raw sensor tensors remain at the edge (engine devices).[/]",
            border_style="dim",
        )
    )

    # ── Phase 4-5: Coordinator negotiation & decision ─────────────────
    console.print("\n[bold cyan]Phase 4–5:[/] Coordinator running negotiation …\n")
    with console.status("[cyan]Scoring bids + generating decision …[/]"):
        coordinator = CoordinatorAgent(bus=bus, use_llm=use_llm)
        decision = coordinator.decide(cycle=cycle)

    if decision is None:
        console.print("[yellow]No engines above risk threshold. No maintenance needed.[/]")
        raise typer.Exit(0)

    # ── Print final decision ──────────────────────────────────────────
    console.print()
    _print_decision(decision)

    # ── Summary ───────────────────────────────────────────────────────
    console.print(
        Panel.fit(
            f"[bold green]✅ Negotiation complete![/]\n\n"
            f"  Cycle: {cycle}\n"
            f"  Fleet size: {len(ids)} engines\n"
            f"  Bids received: {len(bids)}\n"
            f"  Winner: Engine {decision.winning_unit_id}\n"
            f"  Deferred: {decision.deferred_units}\n\n"
            f"[bold]Start the API[/] with [bold]make run[/] and call "
            f"[bold]POST /mas/simulate[/] for the HTTP version.",
            style="bold green",
        )
    )


if __name__ == "__main__":
    app()

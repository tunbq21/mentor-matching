"""
cli.py — Command-line interface for the Mentor–Student Matching Agent.

Usage:
    uv run mentor-match run
    uv run mentor-match run --config custom.yaml --no-llm
    uv run mentor-match run --simulate-rejection --pause-at-override
    uv run mentor-match report
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

import click
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

load_dotenv()
console = Console(force_jupyter=False, highlight=False, legacy_windows=False)


def _load_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _run_pipeline(
    config: dict,
    overrides: dict,
    pause_at_override: bool = False,
) -> dict:
    from workflow import build_graph

    graph = build_graph(pause_at_override=pause_at_override)
    thread_id = str(uuid.uuid4())

    initial_state = {
        "config": config,
        "overrides": overrides,
        "messages": [],
        "errors": [],
        "phase": "init",
    }

    config_obj = {"configurable": {"thread_id": thread_id}}

    if pause_at_override:
        console.print("\n[yellow]⏸  Pipeline paused at Override checkpoint.[/yellow]")
        console.print(
            "Edit [bold]overrides.yaml[/bold] then press [bold green]Enter[/bold green] to continue...\n"
        )
        # Stream up to interrupt
        for chunk in graph.stream(initial_state, config=config_obj):
            for node, out_state in chunk.items():
                msgs = out_state.get("messages", [])
                if msgs:
                    console.print(f"  [dim]{msgs[-1]}[/dim]")

        input()  # Wait for human
        # Reload overrides after human edit
        overrides_reloaded = _load_yaml("overrides.yaml")
        # Resume with updated overrides
        for chunk in graph.stream(
            {"overrides": overrides_reloaded},
            config=config_obj,
        ):
            for node, out_state in chunk.items():
                msgs = out_state.get("messages", [])
                if msgs:
                    console.print(f"  [dim]{msgs[-1]}[/dim]")

        final_state = graph.get_state(config=config_obj).values
    else:
        with Progress(
            SpinnerColumn(spinner_name="line"),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task("Running matching pipeline...", total=None)
            final_state = None
            for chunk in graph.stream(initial_state, config=config_obj):
                for node, out_state in chunk.items():
                    msgs = out_state.get("messages", [])
                    if msgs:
                        progress.update(task, description=msgs[-1])
                    final_state = out_state
            progress.update(task, description="[green]Done![/green]", completed=True)

    return final_state or {}


@click.group()
def main():
    """[AI] Mentor-Student Matching Agent (AI-powered)"""
    pass


@main.command()
@click.option("--config",  "-c", default="config.yaml",    help="Config file path")
@click.option("--overrides", "-o", default="overrides.yaml", help="Overrides file path")
@click.option("--no-llm",  is_flag=True, help="Offline mode: disable LLM calls")
@click.option("--simulate-rejection", "reject", is_flag=True, help="Enable Q4 rejection simulation")
@click.option("--pause-at-override",  "pause",  is_flag=True, help="Pause for human-in-the-loop override")
def run(config: str, overrides: str, no_llm: bool, reject: bool, pause: bool):
    """Run the full matching pipeline."""
    console.print(Panel.fit(
        "[bold cyan]Mentor-Student Matching Agent[/bold cyan]\n"
        f"Config: {config} | Overrides: {overrides}",
        border_style="cyan",
    ))

    cfg = _load_yaml(config)
    ovr = _load_yaml(overrides)

    # CLI flags override config
    if no_llm:
        cfg.setdefault("llm", {})["provider"] = "none"
        console.print("[yellow]>> Offline mode: LLM disabled, using regex + rule-based fallbacks[/yellow]")
    if reject:
        cfg.setdefault("pipeline", {})["simulate_rejection"] = True
        console.print("[blue]>> Rejection simulation enabled (Q4)[/blue]")

    final_state = _run_pipeline(cfg, ovr, pause_at_override=pause)

    # ── Print summary ─────────────────────────────────────────────────────────
    assignments = final_state.get("final_assignments") or final_state.get("assignments", [])
    unassigned = final_state.get("final_unassigned") or final_state.get("unassigned", [])

    total = len(final_state.get("students", []))
    assigned = len(assignments)
    avg_score = round(sum(a["score"] for a in assignments) / assigned, 3) if assigned else 0

    table = Table(title="Matching Results", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Total students", str(total))
    table.add_row("Assigned", f"{assigned} ({round(assigned/total*100,1)}%)" if total else str(assigned))
    table.add_row("Unassigned", str(len(unassigned)))
    table.add_row("Avg AI score", f"{avg_score:.3f}")
    table.add_row("Baseline score", f"{final_state.get('baseline_score', 0):.3f}")
    console.print(table)

    cfg_out = cfg.get("output", {})
    console.print(f"\nOutput files written to [bold]{cfg_out.get('dir', 'output/')}[/bold]")
    console.print(f"  > {cfg_out.get('assignments', 'output/assignments.csv')}")
    console.print(f"  > {cfg_out.get('unassigned', 'output/unassigned.csv')}")
    console.print(f"  > {cfg_out.get('report', 'output/report.md')}")

    # Print any errors
    for err in final_state.get("errors", []):
        console.print(f"[red]⚠ {err}[/red]")


@main.command()
@click.option("--report", "-r", default="output/report.md", help="Report file to display")
def report(report: str):
    """Display the last generated report."""
    path = Path(report)
    if not path.exists():
        console.print(f"[red]Report not found: {report}. Run `mentor-match run` first.[/red]")
        return
    console.print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

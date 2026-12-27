"""InferTSA CLI — typer entrypoint for search, evaluation, sandbox, and visualization."""

import asyncio
import logging
import sys
from pathlib import Path
from typing import Optional

# Ensure standard output supports UTF-8 on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import typer
from rich.console import Console

from infertsa.config import settings

app = typer.Typer(
    name="infertsa",
    help="MCTS inference-time search agent over LLM tool-call actions.",
    no_args_is_help=True,
)
console = Console(highlight=False)

# ── sandbox ──────────────────────────────────────────────────────────────

sandbox_app = typer.Typer(help="Manage the Docker sandbox workspaces.")
app.add_typer(sandbox_app, name="sandbox")


@sandbox_app.command("build")
def sandbox_build() -> None:
    """Build the infertsa-sandbox Docker image."""
    import subprocess

    script = Path("scripts/build_sandbox.sh")
    if not script.exists():
        # Use Dockerfile directly
        console.print("[yellow]build_sandbox.sh not found, using docker build directly...[/yellow]")
        cmd = ["docker", "build", "-t", settings.DOCKER_IMAGE, "."]
    else:
        cmd = ["bash", str(script)]

    console.print(f"[bold]Building sandbox image: {settings.DOCKER_IMAGE}[/bold]")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        console.print(f"[green][OK] Image built: {settings.DOCKER_IMAGE}[/green]")
    else:
        console.print(f"[red][FAIL] Build failed:[/red]\n{result.stderr}")
        raise typer.Exit(1)


# ── search ───────────────────────────────────────────────────────────────

@app.command("search")
def cmd_search(
    task: str = typer.Option("seed-1", help="Task ID to solve"),
    budget: int = typer.Option(150000, help="Max flash token budget"),
    viz: bool = typer.Option(False, help="Export and open tree.html"),
    live: bool = typer.Option(False, help="Show Rich live panel during search"),
) -> None:
    """Run a single MCTS search on a task."""
    from infertsa.envs.toy import ToyEnv
    from infertsa.llm.budget import TokenBudget
    from infertsa.mcts.search import search

    env = ToyEnv()
    if not task.startswith("seed-"):
        try:
            from infertsa.envs.coding import load_task
            from infertsa.envs.tasks import get_task_by_id
            task_obj = get_task_by_id(task)
            env = load_task(task_obj)
        except Exception as e:
            console.print(f"[red]Failed to load task '{task}': {e}[/red]")
            console.print("[yellow]Falling back to ToyEnv.[/yellow]")
            env = ToyEnv()

    token_budget = TokenBudget(max_flash_tokens=budget)

    console.print(f"[bold]Starting MCTS search on task '{task}' (budget={budget:,} tokens)[/bold]")

    result = asyncio.run(search(
        env=env,
        budget=token_budget,
        task_id=task,
        enable_live=live,
        export_viz=viz,
    ))

    console.print(f"\n[bold]Search Complete[/bold]")
    console.print(f"  Run ID:     {result.run_id}")
    console.print(f"  Solved:     {'[green]Yes[/green]' if result.solved else '[red]No[/red]'}")
    console.print(f"  Reward:     {result.reward:.3f}")
    console.print(f"  Nodes:      {result.total_nodes}")
    console.print(f"  Tokens:     {result.budget.total_tokens:,}")
    console.print(f"  Cost:       ${result.budget.dollars:.4f}")
    console.print(f"  Time:       {result.elapsed_seconds:.1f}s")

    if viz:
        html_path = settings.RUNS_DIR / result.run_id / "tree.html"
        if html_path.exists():
            console.print(f"  Tree HTML:  [link=file://{html_path}]{html_path}[/link]")


# ── eval ─────────────────────────────────────────────────────────────────

@app.command("eval")
def cmd_eval(
    suite: str = typer.Option("swe-bench-lite", help="Evaluation suite: swe-bench-lite or toy"),
    n: int = typer.Option(20, help="Number of tasks to evaluate"),
    algo: str = typer.Option("mcts", help="Algorithm: mcts, react, or both"),
    concurrency: int = typer.Option(2, help="Max concurrent tasks"),
) -> None:
    """Run evaluation suite and generate report."""
    from infertsa.eval.report import write_report
    from infertsa.eval.runner import run_eval

    mcts_summary = None
    react_summary = None

    if algo in ("mcts", "both"):
        console.print(f"[bold]Running MCTS eval on {suite} (n={n})...[/bold]")
        mcts_summary = asyncio.run(run_eval(suite=suite, n=n, algo="mcts", concurrency=concurrency))
        console.print(f"  MCTS: {mcts_summary.n_solved}/{mcts_summary.n_tasks} solved, "
                       f"${mcts_summary.total_dollars:.4f}")

    if algo in ("react", "both"):
        console.print(f"[bold]Running ReAct eval on {suite} (n={n})...[/bold]")
        react_summary = asyncio.run(run_eval(suite=suite, n=n, algo="react", concurrency=concurrency))
        console.print(f"  ReAct: {react_summary.n_solved}/{react_summary.n_tasks} solved, "
                       f"${react_summary.total_dollars:.4f}")

    report_path = write_report(mcts_summary, react_summary)
    console.print(f"\n[green]Report written to {report_path}[/green]")


# ── viz ──────────────────────────────────────────────────────────────────

@app.command("viz")
def cmd_viz(
    run: str = typer.Argument(..., help="Run ID to visualize"),
) -> None:
    """Regenerate tree HTML from SQLite for a given run."""
    from infertsa.viz.tree import export_html

    try:
        html_path = export_html(run)
        console.print(f"[green]Tree HTML written to {html_path}[/green]")
    except Exception as e:
        console.print(f"[red]Failed to generate visualization: {e}[/red]")
        raise typer.Exit(1)


# ── verify-models ────────────────────────────────────────────────────────

@app.command("verify-models")
def cmd_verify_models() -> None:
    """Check which model IDs are reachable with the current API key."""
    import httpx

    base_url = settings.base_url
    api_key = settings.api_key

    if not api_key:
        console.print("[red]No API key configured. Set ZAI_API_KEY in .env[/red]")
        raise typer.Exit(1)

    console.print(f"[bold]Querying models at {base_url}/models ...[/bold]")
    try:
        resp = httpx.get(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        models = data.get("data", data.get("models", []))
        if not models:
            console.print("[yellow]No models returned.[/yellow]")
            return

        console.print(f"\n[green]{len(models)} models found:[/green]")
        for m in models:
            mid = m.get("id", m.get("name", "?"))
            console.print(f"  • {mid}")

        console.print(f"\n  Expand model:   {settings.EXPAND_MODEL}")
        console.print(f"  Finalize model: {settings.FINALIZE_MODEL}")
    except Exception as e:
        console.print(f"[red]Failed to query models: {e}[/red]")
        raise typer.Exit(1)


# ── entrypoint ───────────────────────────────────────────────────────────

def main() -> None:
    """Main CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app()


if __name__ == "__main__":
    main()

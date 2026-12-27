"""Report generation: Markdown comparison table + CSV Pareto data."""

import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional

from infertsa.config import settings
from infertsa.eval.metrics import ComparisonMetrics, _summarize, pareto_rows
from infertsa.eval.runner import EvalSummary, TaskResult

logger = logging.getLogger(__name__)


def write_report(
    mcts_summary: Optional[EvalSummary],
    react_summary: Optional[EvalSummary],
    output_dir: Optional[Path] = None,
) -> Path:
    """Generate a Markdown report comparing MCTS vs ReAct.

    Args:
        mcts_summary: MCTS evaluation results (may be None).
        react_summary: ReAct evaluation results (may be None).
        output_dir: Directory to write report files. Defaults to data/.

    Returns:
        Path to the generated report.md file.
    """
    out = output_dir or Path("data")
    out.mkdir(parents=True, exist_ok=True)

    report_path = out / "report.md"
    csv_path = out / "pareto.csv"

    lines = [
        "# InferTSA Evaluation Report",
        "",
        "## Summary",
        "",
        "| Metric | MCTS | ReAct |",
        "|--------|------|-------|",
    ]

    mcts_m = _summarize(mcts_summary) if mcts_summary else _empty_metrics()
    react_m = _summarize(react_summary) if react_summary else _empty_metrics()

    metric_labels = [
        ("Tasks", "n_tasks"),
        ("Solved", "n_solved"),
        ("Solve Rate", "solve_rate"),
        ("Mean Tokens/Solved", "mean_tokens_per_solved"),
        ("Mean $/Solved", "mean_dollars_per_solved"),
        ("Mean Wall(s)/Solved", "mean_wall_per_solved"),
        ("Total Tokens", "total_tokens"),
        ("Total $", "total_dollars"),
        ("Elapsed (s)", "elapsed"),
    ]

    for label, key in metric_labels:
        mv = mcts_m.get(key, "—")
        rv = react_m.get(key, "—")
        lines.append(f"| {label} | {mv} | {rv} |")

    lines.extend([
        "",
        "## Per-Task Results",
        "",
    ])

    # Collect all results
    all_results: List[TaskResult] = []
    if mcts_summary:
        all_results.extend(mcts_summary.results)
    if react_summary:
        all_results.extend(react_summary.results)

    if all_results:
        lines.extend([
            "| Task | Algo | Solved | Reward | Tokens | $ | Wall(s) | Steps/Nodes |",
            "|------|------|--------|--------|--------|---|---------|-------------|",
        ])
        for r in sorted(all_results, key=lambda x: (x.task_id, x.algo)):
            lines.append(
                f"| {r.task_id} | {r.algo} | {'✓' if r.solved else '✗'} | "
                f"{r.reward:.3f} | {r.total_tokens} | ${r.dollars:.4f} | "
                f"{r.elapsed_seconds:.1f} | {r.steps_or_nodes} |"
            )
    else:
        lines.append("_No task results recorded._")

    lines.extend(["", "## Cost Model", ""])
    lines.extend([
        "Cost per run is bounded by hard token caps:",
        f"- Flash model: max {settings.MAX_FLASH_TOKENS:,} tokens "
        f"(${settings.FLASH_IN_RATE}/in, ${settings.FLASH_OUT_RATE}/out)",
        f"- Flagship model: max {settings.MAX_FLAGSHIP_TOKENS:,} tokens "
        f"(${settings.FLAGSHIP_IN_RATE}/in, ${settings.FLAGSHIP_OUT_RATE}/out)",
        f"- Max tree nodes: {settings.MAX_TREE_NODES}",
        f"- Max wall clock: {settings.MAX_WALL_SECONDS}s",
        "",
        "The budget governor kills runs at the cap — cost is predictable.",
    ])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Report written to {report_path}")

    # Write Pareto CSV
    if all_results:
        rows = pareto_rows(all_results)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        logger.info(f"Pareto CSV written to {csv_path}")

    return report_path


def _empty_metrics() -> Dict[str, float]:
    """Return placeholder metrics when summary is unavailable."""
    return {
        "n_tasks": 0,
        "n_solved": 0,
        "solve_rate": 0.0,
        "mean_tokens_per_solved": 0.0,
        "mean_dollars_per_solved": 0.0,
        "mean_wall_per_solved": 0.0,
        "total_tokens": 0,
        "total_dollars": 0.0,
        "elapsed": 0.0,
    }

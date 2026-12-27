"""Evaluation metrics: solved/total, tokens/solved, $/solved, wall/solved."""

from dataclasses import dataclass
from typing import Dict, List

from infertsa.eval.runner import EvalSummary, TaskResult


@dataclass
class ComparisonMetrics:
    """Side-by-side metrics for MCTS vs ReAct."""

    mcts: EvalSummary
    react: EvalSummary

    def to_dict(self) -> Dict[str, Dict[str, float]]:
        """Return comparison as nested dict for reporting."""
        return {
            "mcts": _summarize(self.mcts),
            "react": _summarize(self.react),
        }


def _summarize(s: EvalSummary) -> Dict[str, float]:
    """Extract key metrics from an EvalSummary."""
    return {
        "n_tasks": s.n_tasks,
        "n_solved": s.n_solved,
        "solve_rate": round(s.solve_rate, 4),
        "mean_tokens_per_solved": round(s.mean_tokens_per_solved, 1),
        "mean_dollars_per_solved": round(s.mean_dollars_per_solved, 6),
        "mean_wall_per_solved": round(s.mean_wall_per_solved, 2),
        "total_tokens": s.total_tokens,
        "total_dollars": round(s.total_dollars, 6),
        "elapsed": round(s.finished - s.started, 2) if s.finished else 0.0,
    }


def pareto_rows(results: List[TaskResult]) -> List[Dict[str, float]]:
    """Build per-task rows for Pareto CSV output.

    Args:
        results: Flat list of TaskResult from one or more algorithms.

    Returns:
        List of dicts with task_id, algo, solved, tokens, dollars, wall.
    """
    rows = []
    for r in results:
        rows.append({
            "task_id": r.task_id,
            "algo": r.algo,
            "solved": 1 if r.solved else 0,
            "reward": round(r.reward, 4),
            "total_tokens": r.total_tokens,
            "flash_tokens": r.flash_tokens,
            "flagship_tokens": r.flagship_tokens,
            "dollars": round(r.dollars, 6),
            "wall_seconds": round(r.elapsed_seconds, 2),
            "steps_or_nodes": r.steps_or_nodes,
            "error": r.error or "",
        })
    return rows

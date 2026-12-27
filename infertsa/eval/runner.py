"""Evaluation runner: runs N tasks in parallel under MCTS or ReAct."""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from infertsa.config import settings
from infertsa.envs.base import Environment
from infertsa.envs.toy import ToyEnv
from infertsa.llm.budget import TokenBudget
from infertsa.tools.schema import Action

logger = logging.getLogger(__name__)


@dataclass
class TaskResult:
    """Result for a single task evaluation."""

    task_id: str
    algo: str
    run_id: str
    solved: bool
    reward: float
    total_tokens: int
    flash_tokens: int
    flagship_tokens: int
    dollars: float
    steps_or_nodes: int
    elapsed_seconds: float
    error: Optional[str] = None


@dataclass
class EvalSummary:
    """Aggregate evaluation summary."""

    algo: str
    suite: str
    n_tasks: int
    results: List[TaskResult] = field(default_factory=list)
    started: float = field(default_factory=time.time)
    finished: float = 0.0

    @property
    def n_solved(self) -> int:
        return sum(1 for r in self.results if r.solved)

    @property
    def solve_rate(self) -> float:
        return self.n_solved / max(1, self.n_tasks)

    @property
    def mean_tokens_per_solved(self) -> float:
        solved = [r for r in self.results if r.solved]
        if not solved:
            return 0.0
        return sum(r.total_tokens for r in solved) / len(solved)

    @property
    def mean_dollars_per_solved(self) -> float:
        solved = [r for r in self.results if r.solved]
        if not solved:
            return 0.0
        return sum(r.dollars for r in solved) / len(solved)

    @property
    def mean_wall_per_solved(self) -> float:
        solved = [r for r in self.results if r.solved]
        if not solved:
            return 0.0
        return sum(r.elapsed_seconds for r in solved) / len(solved)

    @property
    def total_dollars(self) -> float:
        return sum(r.dollars for r in self.results)

    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self.results)


async def run_mcts_task(task_id: str, env: Environment) -> TaskResult:
    """Run a single task under MCTS search."""
    from infertsa.mcts.search import search

    run_id = str(uuid.uuid4())
    budget = TokenBudget()

    try:
        result = await search(
            env=env,
            budget=budget,
            run_id=run_id,
            task_id=task_id,
            enable_live=False,
            export_viz=False,
        )
        return TaskResult(
            task_id=task_id,
            algo="mcts",
            run_id=result.run_id,
            solved=result.solved,
            reward=result.reward,
            total_tokens=result.budget.total_tokens,
            flash_tokens=result.budget.total_flash_tokens,
            flagship_tokens=result.budget.total_flagship_tokens,
            dollars=result.budget.dollars,
            steps_or_nodes=result.total_nodes,
            elapsed_seconds=result.elapsed_seconds,
        )
    except Exception as e:
        logger.error(f"MCTS task {task_id} failed: {e}")
        return TaskResult(
            task_id=task_id,
            algo="mcts",
            run_id=run_id,
            solved=False,
            reward=0.0,
            total_tokens=budget.total_tokens,
            flash_tokens=budget.total_flash_tokens,
            flagship_tokens=budget.total_flagship_tokens,
            dollars=budget.dollars,
            steps_or_nodes=0,
            elapsed_seconds=time.time() - budget.start_time,
            error=str(e),
        )


async def run_react_task(task_id: str, env: Environment) -> TaskResult:
    """Run a single task under ReAct baseline."""
    from infertsa.baselines.react import react_loop

    run_id = str(uuid.uuid4())
    budget = TokenBudget()

    try:
        result = await react_loop(
            env=env,
            budget=budget,
            run_id=run_id,
            task_id=task_id,
        )
        return TaskResult(
            task_id=task_id,
            algo="react",
            run_id=result.run_id,
            solved=result.solved,
            reward=result.reward,
            total_tokens=result.budget.total_tokens,
            flash_tokens=result.budget.total_flash_tokens,
            flagship_tokens=result.budget.total_flagship_tokens,
            dollars=result.budget.dollars,
            steps_or_nodes=result.total_steps,
            elapsed_seconds=result.elapsed_seconds,
        )
    except Exception as e:
        logger.error(f"ReAct task {task_id} failed: {e}")
        return TaskResult(
            task_id=task_id,
            algo="react",
            run_id=run_id,
            solved=False,
            reward=0.0,
            total_tokens=budget.total_tokens,
            flash_tokens=budget.total_flash_tokens,
            flagship_tokens=budget.total_flagship_tokens,
            dollars=budget.dollars,
            steps_or_nodes=0,
            elapsed_seconds=time.time() - budget.start_time,
            error=str(e),
        )


def create_env_for_task(task_data: Any) -> Environment:
    """Create the appropriate Environment for a task descriptor.

    Args:
        task_data: Either a string task_id or a Task object from tasks.py.

    Returns:
        Environment instance ready for search.
    """
    if isinstance(task_data, str) and task_data.startswith("seed-"):
        return ToyEnv()

    # For SWE-bench tasks, import and create CodingEnv
    from infertsa.envs.coding import load_task as load_coding_task
    return load_coding_task(task_data)


async def run_eval(
    suite: str = "swe-bench-lite",
    n: int = 20,
    algo: str = "mcts",
    concurrency: int = 2,
    task_timeout: float = 600.0,
) -> EvalSummary:
    """Run the full evaluation suite.

    Args:
        suite: Suite name ('swe-bench-lite' or 'toy').
        n: Number of tasks to evaluate.
        algo: Algorithm to use ('mcts' or 'react').
        concurrency: Max concurrent tasks.
        task_timeout: Per-task timeout in seconds.

    Returns:
        EvalSummary with per-task results.
    """
    summary = EvalSummary(algo=algo, suite=suite, n_tasks=n)

    # Load tasks
    if suite == "toy":
        tasks = [(f"seed-{i}", f"seed-{i}") for i in range(1, n + 1)]
    else:
        from infertsa.envs.tasks import load_swebench_lite
        swebench_tasks = load_swebench_lite(n=n)
        tasks = [(t.task_id, t) for t in swebench_tasks]

    sem = asyncio.Semaphore(concurrency)

    async def run_bounded(task_id: str, task_data: Any) -> TaskResult:
        async with sem:
            try:
                env = create_env_for_task(task_data)
            except Exception as e:
                logger.error(f"Failed to create env for {task_id}: {e}")
                return TaskResult(
                    task_id=task_id, algo=algo, run_id="", solved=False, reward=0.0,
                    total_tokens=0, flash_tokens=0, flagship_tokens=0, dollars=0.0,
                    steps_or_nodes=0, elapsed_seconds=0.0, error=str(e),
                )

            runner = run_mcts_task if algo == "mcts" else run_react_task
            try:
                return await asyncio.wait_for(runner(task_id, env), timeout=task_timeout)
            except asyncio.TimeoutError:
                logger.error(f"Task {task_id} timed out after {task_timeout}s")
                return TaskResult(
                    task_id=task_id, algo=algo, run_id="", solved=False, reward=0.0,
                    total_tokens=0, flash_tokens=0, flagship_tokens=0, dollars=0.0,
                    steps_or_nodes=0, elapsed_seconds=task_timeout, error="timeout",
                )

    coros = [run_bounded(tid, tdata) for tid, tdata in tasks]
    results = await asyncio.gather(*coros, return_exceptions=True)

    for r in results:
        if isinstance(r, Exception):
            logger.error(f"Task raised unhandled exception: {r}")
            summary.results.append(TaskResult(
                task_id="unknown", algo=algo, run_id="", solved=False, reward=0.0,
                total_tokens=0, flash_tokens=0, flagship_tokens=0, dollars=0.0,
                steps_or_nodes=0, elapsed_seconds=0.0, error=str(r),
            ))
        else:
            summary.results.append(r)

    summary.finished = time.time()
    return summary

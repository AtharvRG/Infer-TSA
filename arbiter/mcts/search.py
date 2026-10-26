"""Main budget-gated MCTS search loop over LLM tool-call actions."""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Callable, List, Optional

from arbiter.config import settings
from arbiter.envs.base import Environment
from arbiter.llm.budget import BudgetExhausted, Ledger, TokenBudget
from arbiter.llm.client import LLMClient
from arbiter.mcts.backprop import backprop
from arbiter.mcts.expansion import expand
from arbiter.mcts.node import SearchNode
from arbiter.mcts.selection import select
from arbiter.mcts.simulation import simulate
from arbiter.mcts.tree import SearchTree
from arbiter.tools.schema import Action

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    """Outcome of an MCTS search run."""

    run_id: str
    solved: bool
    reward: float
    path: List[SearchNode]
    final_action: Action
    rationale: str
    budget: TokenBudget
    tree: SearchTree
    total_nodes: int
    elapsed_seconds: float


async def search(
    env: Environment,
    budget: Optional[TokenBudget] = None,
    client: Optional[LLMClient] = None,
    run_id: Optional[str] = None,
    event_callback: Optional[Callable[[str, dict], None]] = None,
    concurrency_limit: int = 4,
) -> RunResult:
    """Execute MCTS search over tool actions subject to hard token and node caps.

    Args:
        env: The initial environment instance.
        budget: TokenBudget tracking object.
        client: LLMClient instance.
        run_id: Unique identifier for this search run.
        event_callback: Optional hook called on search events.
        concurrency_limit: Max concurrent expansion calls.

    Returns:
        RunResult summarizing best path, solution state, and token expenditure.
    """
    active_run_id = run_id or str(uuid.uuid4())
    active_budget = budget or TokenBudget()
    ledger = Ledger(run_id=active_run_id, budget=active_budget)
    active_client = client or LLMClient(ledger=ledger)

    start_time = time.time()
    sem = asyncio.Semaphore(concurrency_limit)

    # Initialize root node
    root_node = SearchNode(
        state=env.state,
        depth=0,
        state_hash=env.state_hash(),
    )
    tree = SearchTree(root=root_node, root_env=env)

    if event_callback:
        event_callback("search_started", {"run_id": active_run_id, "root_state": env.state_hash()})

    solved = False
    best_reward = env.reward(root_node.state)

    while (
        not ledger.exhausted()
        and len(tree) < settings.MAX_TREE_NODES
        and not solved
    ):
        try:
            # 1. Selection
            selected_node = select(
                root=root_node,
                tree=tree,
                ucb_c=settings.UCB_C,
                progressive_c=settings.PROGRESSIVE_WIDENING_C,
                alpha=settings.ALPHA,
            )

            # 2. Expansion
            # If node is not terminal and needs expansion
            selected_env = tree.get_env(selected_node)
            if not selected_env.done(selected_node.state):
                try:
                    expanded_child = await expand(
                        node=selected_node,
                        tree=tree,
                        client=active_client,
                        semaphore=sem,
                    )
                    eval_node = expanded_child
                    eval_env = tree.get_env(expanded_child)
                except BudgetExhausted:
                    logger.warning("Flash token budget exhausted during expansion.")
                    break
            else:
                eval_node = selected_node
                eval_env = selected_env

            # 3. Simulation
            reward = await simulate(
                node=eval_node,
                env=eval_env,
                client=active_client,
            )

            # 4. Backpropagation
            backprop(eval_node, reward, gamma=settings.DISCOUNT_GAMMA)

            # Track best reward and solve status
            if reward > best_reward:
                best_reward = reward

            if eval_env.solved(eval_node.state) or reward >= 1.0:
                solved = True
                if event_callback:
                    event_callback("task_solved", {"node_id": eval_node.id, "reward": reward})
                break

            if event_callback:
                event_callback(
                    "node_evaluated",
                    {
                        "total_nodes": len(tree),
                        "node_id": eval_node.id,
                        "reward": reward,
                        "best_reward": best_reward,
                        "total_tokens": active_budget.total_tokens,
                    },
                )

        except BudgetExhausted:
            logger.info("Budget exhausted mid-search; proceeding to finalization.")
            break
        except Exception as e:
            logger.error(f"Error during search iteration: {e}")
            break

    # 5. Finalization: Flagship model reviews top path and rationalizes final action
    best_path_nodes = tree.best_path(root_node)
    best_leaf_node = best_path_nodes[-1]
    best_env = tree.get_env(best_leaf_node)

    final_action = Action(name="submit", args={"summary": "Search completed."})
    rationale = "Completed search trajectory."

    if not ledger.exhausted():
        try:
            finalize_messages = [
                {
                    "role": "system",
                    "content": "You are a principal engineer verifying the final patch and outcome of a search trajectory.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Review the trajectory of {len(best_path_nodes)} steps:\n"
                        f"{best_env.render()}\n"
                        "Provide a 1-paragraph summary rationale and confirm final submission action."
                    ),
                },
            ]
            final_action, rationale = await active_client.finalize(
                messages=finalize_messages,
                tools=best_env.tools(),
                node_id=best_leaf_node.id,
            )
        except Exception as e:
            logger.warning(f"Finalize call failed or skipped ({e}). Using best path leaf state.")

    elapsed = time.time() - start_time
    final_reward = best_env.reward(best_leaf_node.state)
    is_solved = solved or final_reward >= 1.0

    return RunResult(
        run_id=active_run_id,
        solved=is_solved,
        reward=final_reward,
        path=best_path_nodes,
        final_action=final_action,
        rationale=rationale,
        budget=active_budget,
        tree=tree,
        total_nodes=len(tree),
        elapsed_seconds=elapsed,
    )

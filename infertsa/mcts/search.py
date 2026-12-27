"""Main budget-gated MCTS search loop over LLM tool-call actions."""

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Callable, List, Optional

from infertsa.config import settings
from infertsa.envs.base import Environment
from infertsa.llm.budget import BudgetExhausted, Ledger, TokenBudget
from infertsa.llm.client import LLMClient
from infertsa.mcts.backprop import backprop
from infertsa.mcts.expansion import expand
from infertsa.mcts.node import SearchNode
from infertsa.mcts.selection import select
from infertsa.mcts.simulation import simulate
from infertsa.mcts.tree import SearchTree
from infertsa.storage.db import save_nodes, save_run
from infertsa.storage.log import default_event_logger
from infertsa.tools.schema import Action
from infertsa.viz.live import LiveSearchPanel
from infertsa.viz.tree import export_tree_to_html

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
    task_id: str = "default",
    event_callback: Optional[Callable[[str, dict], None]] = None,
    concurrency_limit: int = 4,
    enable_live: bool = False,
    export_viz: bool = True,
) -> RunResult:
    """Execute MCTS search over tool actions subject to hard token and node caps.

    Args:
        env: The initial environment instance.
        budget: TokenBudget tracking object.
        client: LLMClient instance.
        run_id: Unique identifier for this search run.
        task_id: Identifier of the task being solved.
        event_callback: Optional hook called on search events.
        concurrency_limit: Max concurrent expansion calls.
        enable_live: Whether to render the Rich live terminal panel.
        export_viz: Whether to export pyvis interactive HTML.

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

    def emit_event(kind: str, payload: dict) -> None:
        default_event_logger.log(run_id=active_run_id, kind=kind, payload=payload)
        if event_callback:
            event_callback(kind, payload)

    emit_event("search_started", {"run_id": active_run_id, "task_id": task_id, "root_state": env.state_hash()})

    solved = False
    best_reward = env.reward(root_node.state)
    budget_exhausted = False

    with LiveSearchPanel(
        run_id=active_run_id,
        task_id=task_id,
        enabled=enable_live,
        max_wall_seconds=float(active_budget.max_wall_seconds),
    ) as live_panel:
        while (
            not ledger.flash_exhausted()
            and not budget_exhausted
            and len(tree) < settings.MAX_TREE_NODES
            and not solved
        ):
            try:
                live_panel.update(
                    nodes=len(tree),
                    depth=max(n.depth for n in tree.nodes.values()),
                    flash_tokens=active_budget.total_flash_tokens,
                    flagship_tokens=active_budget.total_flagship_tokens,
                    dollars=active_budget.dollars,
                    best_reward=best_reward,
                    phase="Selection",
                )

                # 1. Selection
                selected_node = select(
                    root=root_node,
                    tree=tree,
                    ucb_c=settings.UCB_C,
                    progressive_c=settings.PROGRESSIVE_WIDENING_C,
                    alpha=settings.ALPHA,
                )

                # 2. Expansion
                selected_env = tree.get_env(selected_node)
                if not selected_env.done(selected_node.state):
                    live_panel.update(phase="Expanding (Flash)")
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
                        emit_event("budget_exhausted", {"stage": "expansion", "budget": active_budget.total_tokens})
                        budget_exhausted = True
                        break
                else:
                    eval_node = selected_node
                    eval_env = selected_env

                # 3. Simulation
                live_panel.update(phase="Simulating")
                try:
                    reward = await simulate(
                        node=eval_node,
                        env=eval_env,
                        client=active_client,
                    )
                except BudgetExhausted:
                    logger.warning("Token budget exhausted during simulation.")
                    emit_event("budget_exhausted", {"stage": "simulation", "budget": active_budget.total_tokens})
                    budget_exhausted = True
                    break

                # 4. Backpropagation
                live_panel.update(phase="Backpropagating")
                backprop(eval_node, reward, gamma=settings.DISCOUNT_GAMMA)

                # Track best reward and solve status
                if reward > best_reward:
                    best_reward = reward

                if eval_env.solved(eval_node.state):
                    solved = True
                    emit_event("task_solved", {"node_id": eval_node.id, "reward": reward})
                    break

                emit_event(
                    "node_evaluated",
                    {
                        "total_nodes": len(tree),
                        "node_id": eval_node.id,
                        "action": eval_node.action_taken.name if eval_node.action_taken else "root",
                        "args": eval_node.action_taken.args if eval_node.action_taken else {},
                        "reward": reward,
                        "best_reward": best_reward,
                        "total_tokens": active_budget.total_tokens,
                    },
                )

            except BudgetExhausted:
                logger.info("Budget exhausted mid-search; proceeding to finalization.")
                emit_event("budget_exhausted", {"stage": "loop", "budget": active_budget.total_tokens})
                budget_exhausted = True
                break
            except Exception as e:
                logger.error(f"Error during search iteration: {e}")
                emit_event("error", {"error": str(e)})
                break

        # 5. Finalization: Flagship model reviews top path and rationalizes final action
        live_panel.update(phase="Finalizing (Flagship)")
        best_path_nodes = tree.best_path(root_node)
        best_leaf_node = best_path_nodes[-1]
        best_env = tree.get_env(best_leaf_node)

        final_action = Action(name="submit", args={"summary": "Search completed."})
        rationale = "Completed search trajectory."

        if not ledger.flagship_exhausted():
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

        # Persist run to SQLite
        try:
            save_run({
                "id": active_run_id,
                "task_id": task_id,
                "algo": "mcts",
                "started": start_time,
                "finished": time.time(),
                "solved": is_solved,
                "flash_in": active_budget.flash_in,
                "flash_out": active_budget.flash_out,
                "flagship_in": active_budget.flagship_in,
                "flagship_out": active_budget.flagship_out,
                "dollars": active_budget.dollars,
                "n_nodes": len(tree),
            })

            node_records = []
            for n in tree.nodes.values():
                node_records.append({
                    "id": n.id,
                    "run_id": active_run_id,
                    "parent_id": n.parent.id if n.parent else None,
                    "action_json": n.action_taken.model_dump() if n.action_taken else None,
                    "visits": n.visits,
                    "value": n.value,
                    "depth": n.depth,
                    "state_hash": n.state_hash,
                    "created": getattr(n, "created", start_time),
                })
            save_nodes(node_records)
        except Exception as e:
            logger.error(f"Failed to persist run/nodes to SQLite: {e}")

        # Export visualization
        if export_viz:
            try:
                export_tree_to_html(tree=tree, run_id=active_run_id)
            except Exception as e:
                logger.warning(f"Failed to export visualization: {e}")

        emit_event(
            "search_finished",
            {
                "solved": is_solved,
                "reward": final_reward,
                "total_nodes": len(tree),
                "elapsed": elapsed,
                "dollars": active_budget.dollars,
            },
        )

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

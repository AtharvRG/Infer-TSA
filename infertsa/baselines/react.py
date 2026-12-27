"""Plain ReAct loop baseline for comparison with MCTS search.

Uses the flagship model only in a single linear trajectory with the same
tool set and budget caps as the MCTS agent.
"""

import logging
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from infertsa.config import settings
from infertsa.envs.base import Environment
from infertsa.llm.budget import BudgetExhausted, Ledger, TokenBudget
from infertsa.llm.client import LLMClient
from infertsa.storage.db import save_run
from infertsa.storage.log import default_event_logger
from infertsa.tools.schema import Action

logger = logging.getLogger(__name__)


@dataclass
class ReactResult:
    """Outcome of a ReAct baseline run."""

    run_id: str
    solved: bool
    reward: float
    actions: List[Action]
    rationale: str
    budget: TokenBudget
    total_steps: int
    elapsed_seconds: float


async def react_loop(
    env: Environment,
    budget: Optional[TokenBudget] = None,
    client: Optional[LLMClient] = None,
    run_id: Optional[str] = None,
    task_id: str = "default",
    max_steps: int = 50,
    event_callback: Optional[Callable[[str, dict], None]] = None,
) -> ReactResult:
    """Execute a plain ReAct loop using flagship model only.

    Args:
        env: The initial environment instance.
        budget: TokenBudget tracking object.
        client: LLMClient instance (will use flagship model).
        run_id: Unique identifier for this run.
        task_id: Identifier of the task being solved.
        max_steps: Maximum reasoning-action steps.
        event_callback: Optional hook called on events.

    Returns:
        ReactResult summarizing the linear trajectory outcome.
    """
    active_run_id = run_id or str(uuid.uuid4())
    active_budget = budget or TokenBudget()
    ledger = Ledger(run_id=active_run_id, budget=active_budget)
    active_client = client or LLMClient(ledger=ledger)

    start_time = time.time()
    actions_taken: List[Action] = []
    current_env = env

    system_prompt = {
        "role": "system",
        "content": (
            "You are a software engineer solving a coding task. "
            "Use the provided tools to read files, edit code, list directories, "
            "grep for patterns, and run tests. When done, call the 'submit' tool "
            "with a summary. Think step-by-step."
        ),
    }

    messages: List[Dict] = [
        system_prompt,
        {"role": "user", "content": f"Task state:\n{current_env.render()}"},
    ]

    tools = current_env.tools()

    def emit_event(kind: str, payload: dict) -> None:
        default_event_logger.log(run_id=active_run_id, kind=kind, payload=payload)
        if event_callback:
            event_callback(kind, payload)

    emit_event("react_started", {"run_id": active_run_id, "task_id": task_id})

    solved = False
    final_reward = 0.0
    rationale = "ReAct loop completed."

    for step in range(max_steps):
        if ledger.exhausted():
            emit_event("budget_exhausted", {"stage": "react_loop", "step": step})
            break

        try:
            # Use flagship model for every step
            action, text, _, _ = await active_client._call_with_retry(
                model=settings.FINALIZE_MODEL,
                messages=messages,
                tools=tools,
                temperature=0.2,
                node_id=f"react-{step}",
            )
        except BudgetExhausted:
            emit_event("budget_exhausted", {"stage": "react_call", "step": step})
            break
        except Exception as e:
            logger.error(f"ReAct call failed at step {step}: {e}")
            emit_event("error", {"step": step, "error": str(e)})
            break

        if action is None:
            # Model returned text without a tool call — treat as done
            rationale = text
            break

        actions_taken.append(action)

        # Check for submission
        if action.name == "submit":
            rationale = action.args.get("summary", text)
            break

        # Apply action to environment
        try:
            current_env = current_env.apply(action)
        except Exception as e:
            logger.warning(f"Action {action.name} failed: {e}")
            messages.append({"role": "assistant", "content": text})
            messages.append({
                "role": "user",
                "content": f"Tool call '{action.name}' failed with error: {e}\nPlease try a different approach.",
            })
            continue

        # Build assistant tool_call + tool result turn
        messages.append({
            "role": "assistant",
            "content": text,
        })
        messages.append({
            "role": "user",
            "content": f"Tool result from '{action.name}':\n{current_env.render()}",
        })

        # Check reward
        current_reward = current_env.reward(current_env.state)
        if current_reward >= 1.0:
            solved = True
            final_reward = current_reward
            emit_event("react_solved", {"step": step, "reward": current_reward})
            break

        emit_event("react_step", {
            "step": step,
            "action": action.name,
            "reward": current_reward,
            "tokens": active_budget.total_tokens,
        })

    elapsed = time.time() - start_time
    if not solved:
        final_reward = current_env.reward(current_env.state)
        solved = final_reward >= 1.0

    # Persist run
    try:
        save_run({
            "id": active_run_id,
            "task_id": task_id,
            "algo": "react",
            "started": start_time,
            "finished": time.time(),
            "solved": solved,
            "flash_in": active_budget.flash_in,
            "flash_out": active_budget.flash_out,
            "flagship_in": active_budget.flagship_in,
            "flagship_out": active_budget.flagship_out,
            "dollars": active_budget.dollars,
            "n_nodes": len(actions_taken),
        })
    except Exception as e:
        logger.error(f"Failed to persist ReAct run: {e}")

    emit_event("react_finished", {
        "run_id": active_run_id,
        "solved": solved,
        "reward": final_reward,
        "steps": len(actions_taken),
        "tokens": active_budget.total_tokens,
        "dollars": active_budget.dollars,
        "elapsed": elapsed,
    })

    return ReactResult(
        run_id=active_run_id,
        solved=solved,
        reward=final_reward,
        actions=actions_taken,
        rationale=rationale,
        budget=active_budget,
        total_steps=len(actions_taken),
        elapsed_seconds=elapsed,
    )

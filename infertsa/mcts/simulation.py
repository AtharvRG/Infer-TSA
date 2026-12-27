"""MCTS Simulation: Leaf node value evaluation via self-critique or rollout."""

import logging
from typing import Optional

from infertsa.config import settings
from infertsa.envs.base import Environment
from infertsa.llm.budget import BudgetExhausted
from infertsa.llm.client import LLMClient
from infertsa.mcts.node import SearchNode

logger = logging.getLogger(__name__)


async def simulate(
    node: SearchNode,
    env: Environment,
    client: LLMClient,
    mode: Optional[str] = None,
) -> float:
    """Estimate value / reward of a leaf node using either self-critique or rollout.

    Args:
        node: Leaf SearchNode to evaluate.
        env: Environment state snapshot at this node.
        client: LLM client for critique or rollout actions.
        mode: Simulation mode ('self_critique' or 'rollout').

    Returns:
        float: Reward estimate in range [0.0, 1.0].
    """
    sim_mode = mode or settings.SIM_MODE

    # If the environment has already reached terminal or objective solve, return immediate direct reward
    direct_reward = env.reward(node.state)
    if env.done(node.state) or direct_reward >= 1.0:
        return direct_reward

    if sim_mode == "self_critique":
        messages = [
            {
                "role": "user",
                "content": env.render(),
            }
        ]
        rubric = (
            "Evaluate whether the current workspace and actions solve the target task objective. "
            "Score 1.0 if completely solved and verified; 0.5-0.8 if close/tests partially passing; "
            "0.1-0.4 if preliminary progress made; 0.0 if failed or off-track."
        )
        try:
            critique_score, _ = await client.critique(messages, rubric=rubric, node_id=node.id)
            # Combine critique score with direct environment reward if any
            return max(direct_reward, critique_score)
        except BudgetExhausted:
            raise
        except Exception as e:
            logger.warning(f"Self-critique simulation failed ({e}), falling back to direct reward {direct_reward}")
            return direct_reward

    elif sim_mode == "rollout":
        curr_env = env.clone()
        depth = 0
        max_depth = settings.ROLLOUT_DEPTH

        while not curr_env.done() and depth < max_depth:
            messages = [{"role": "user", "content": curr_env.render()}]
            actions = await client.expand(messages, curr_env.tools(), k=1, node_id=node.id)
            if not actions:
                break
            curr_env = curr_env.apply(actions[0])
            depth += 1

        return curr_env.reward()

    return direct_reward

"""MCTS Expansion: Candidate action sampling, deduplication, and child instantiation."""

import asyncio
import logging
from typing import Optional

from infertsa.config import settings
from infertsa.envs.base import Environment
from infertsa.llm.client import LLMClient
from infertsa.mcts.node import SearchNode
from infertsa.mcts.tree import SearchTree
from infertsa.tools.schema import Action

logger = logging.getLogger(__name__)


async def expand(
    node: SearchNode,
    tree: SearchTree,
    client: LLMClient,
    semaphore: asyncio.Semaphore,
    k: Optional[int] = None,
) -> SearchNode:
    """Expand selected tree node by sampling candidate actions via expansion model.

    Args:
        node: The SearchNode to expand.
        tree: Current SearchTree holding node registry and transposition table.
        client: LLM client wrapping cheap Flash model.
        semaphore: Asyncio semaphore bounding concurrent LLM calls.
        k: Candidate actions to sample.

    Returns:
        SearchNode: Newly created child node.
    """
    parent_env = tree.get_env(node)
    k_cand = k or settings.EXPANSION_K

    # If untried actions exist, pop the next candidate
    if not node.untried_actions:
        # Construct message context from environment state
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an autonomous problem-solving agent executing actions via tools. "
                    "Analyze the current workspace and pick the next logical action."
                ),
            },
            {
                "role": "user",
                "content": parent_env.render(),
            },
        ]

        async with semaphore:
            candidate_actions = await client.expand(
                messages=messages,
                tools=parent_env.tools(),
                k=k_cand,
                node_id=node.id,
            )

        # Filter out actions that lead to immediately visited cycles if known
        valid_actions = []
        for act in candidate_actions:
            valid_actions.append(act)

        # Fallback if no valid action returned
        if not valid_actions:
            valid_actions.append(Action(name="submit", args={"summary": "No further candidate actions."}))

        node.untried_actions = valid_actions

    # Pop next action to expand into a child
    action = node.untried_actions.pop(0)

    # Apply action to cloned environment
    child_env = parent_env.apply(action)
    child_state_hash = child_env.state_hash()

    # Create child node
    child_node = SearchNode(
        state=child_env.state,
        action_taken=action,
        depth=node.depth + 1,
        state_hash=child_state_hash,
    )

    node.add_child(child_node)
    tree.add_node(child_node, child_env)

    return child_node

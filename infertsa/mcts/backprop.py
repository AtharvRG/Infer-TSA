"""MCTS Backpropagation: Discounted reward propagation up the search tree."""

from typing import Optional
from infertsa.config import settings
from infertsa.mcts.node import SearchNode


def backprop(
    leaf: SearchNode,
    reward: float,
    gamma: Optional[float] = None,
) -> None:
    """Propagate simulation reward up the ancestor chain to the root with discount factor gamma.

    value = value * (visits - 1) / visits + reward * (gamma ** depth_delta) / visits

    Args:
        leaf: Leaf node where simulation occurred.
        reward: Simulation reward in [0.0, 1.0].
        gamma: Discount factor gamma (default from settings).
    """
    discount = gamma if gamma is not None else settings.DISCOUNT_GAMMA
    curr: Optional[SearchNode] = leaf

    while curr is not None:
        depth_delta = max(0, leaf.depth - curr.depth)
        discounted_reward = reward * (discount ** depth_delta)

        curr.visits += 1
        # Running average update
        curr.value = curr.value + (discounted_reward - curr.value) / curr.visits

        curr = curr.parent

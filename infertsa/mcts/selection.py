"""MCTS Selection: UCB1 score calculation, progressive widening, and tree traversal."""

import math
from typing import Optional

from infertsa.config import settings
from infertsa.mcts.node import SearchNode
from infertsa.mcts.tree import SearchTree


def ucb_score(
    child: SearchNode,
    parent_visits: int,
    ucb_c: float = 1.4,
) -> float:
    """Calculate UCB1 exploration-exploitation score for a child node.

    score = value / visits + ucb_c * sqrt(ln(parent_visits) / visits) * prior

    Args:
        child: Target child SearchNode.
        parent_visits: Total visit count of the parent node.
        ucb_c: Exploration constant C.

    Returns:
        float: UCB1 score. Unvisited nodes return infinity.
    """
    if child.visits == 0:
        return float("inf")

    # Exploitation term
    exploit = child.value

    # Exploration term with prior weighting
    ln_parent = math.log(max(1, parent_visits))
    explore = ucb_c * math.sqrt(ln_parent / child.visits) * child.prior

    return exploit + explore


def select_child(
    node: SearchNode,
    ucb_c: float = 1.4,
) -> SearchNode:
    """Select child node with maximum UCB1 score among expanded children.

    Args:
        node: Parent SearchNode.
        ucb_c: Exploration constant.

    Returns:
        SearchNode: Highest-scoring child.
    """
    if not node.children:
        raise ValueError("Cannot select child from node with no children.")

    return max(node.children, key=lambda c: ucb_score(c, node.visits, ucb_c))


def should_expand_child(
    node: SearchNode,
    progressive_c: float = 1.0,
    alpha: float = 0.5,
) -> bool:
    """Check progressive widening condition for introducing an additional child.

    max_children = ceil(progressive_c * visits^alpha)
    """
    if not node.untried_actions:
        return False
    if not node.children:
        return True

    allowed_children = math.ceil(progressive_c * (max(1, node.visits) ** alpha))
    return len(node.children) < allowed_children


def select(
    root: SearchNode,
    tree: SearchTree,
    ucb_c: float = 1.4,
    progressive_c: float = 1.0,
    alpha: float = 0.5,
) -> SearchNode:
    """Traverse tree using UCB1 with progressive widening until reaching an expandable node.

    Args:
        root: Root node of the search tree.
        tree: Current SearchTree holding nodes and transposition table.
        ucb_c: UCB1 exploration constant.
        progressive_c: Progressive widening coefficient C.
        alpha: Progressive widening exponent alpha.

    Returns:
        SearchNode: Node selected for expansion or simulation.
    """
    curr = root
    visited_in_path = {curr.id}

    while curr.children:
        # Check if progressive widening allows popping an untried action at this node
        if should_expand_child(curr, progressive_c, alpha):
            return curr

        # Choose best child by UCB score
        best_child = select_child(curr, ucb_c)

        # Cycle guard: avoid loop within current trajectory
        if best_child.id in visited_in_path:
            break
        visited_in_path.add(best_child.id)

        curr = best_child

    return curr

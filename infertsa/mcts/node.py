"""SearchNode data structure for MCTS inference-time search."""

import uuid
from dataclasses import dataclass, field
from typing import List, Optional

from infertsa.envs.base import EnvState
from infertsa.tools.schema import Action


@dataclass
class SearchNode:
    """Represents a node in the MCTS tree over LLM tool-calling actions."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    parent: Optional["SearchNode"] = None
    children: List["SearchNode"] = field(default_factory=list)
    state: EnvState = field(default_factory=EnvState)
    action_taken: Optional[Action] = None
    untried_actions: List[Action] = field(default_factory=list)
    visits: int = 0
    value: float = 0.0  # Mean discounted reward
    depth: int = 0
    prior: float = 1.0  # Expansion model prior probability
    state_hash: str = ""  # For cycle detection and transposition table

    @property
    def is_leaf(self) -> bool:
        """Return True if this node has no children."""
        return len(self.children) == 0

    @property
    def is_fully_expanded(self) -> bool:
        """Return True if all untried candidate actions have been expanded."""
        return len(self.untried_actions) == 0

    def add_child(self, child: "SearchNode") -> "SearchNode":
        """Attach a child node to this node and establish parent link."""
        child.parent = self
        child.depth = self.depth + 1
        self.children.append(child)
        return child

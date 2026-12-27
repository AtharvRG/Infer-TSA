"""SearchTree container with parent/child links and transposition table."""

from typing import Dict, List, Optional

from infertsa.envs.base import Environment
from infertsa.mcts.node import SearchNode


class SearchTree:
    """Manages the full MCTS search tree, node indexes, and transposition table."""

    def __init__(self, root: SearchNode, root_env: Environment) -> None:
        self.root = root
        self.nodes: Dict[str, SearchNode] = {root.id: root}
        self.envs: Dict[str, Environment] = {root.id: root_env}
        self.transposition_table: Dict[str, SearchNode] = {}
        if root.state_hash:
            self.transposition_table[root.state_hash] = root

    def add_node(self, node: SearchNode, env: Environment) -> None:
        """Register a node and its environment state in the search tree."""
        self.nodes[node.id] = node
        self.envs[node.id] = env
        if node.state_hash:
            self.transposition_table[node.state_hash] = node

    def add_child(self, parent: SearchNode, child: SearchNode, env: Environment) -> None:
        """Link child to parent and register child in search tree."""
        child.parent = parent
        if child not in parent.children:
            parent.children.append(child)
        self.add_node(child, env)

    def get_env(self, node: SearchNode) -> Environment:
        """Retrieve the environment snapshot attached to a node."""
        return self.envs[node.id]

    def contains_state(self, state_hash: str) -> bool:
        """Return True if state_hash already exists in transposition table."""
        return state_hash in self.transposition_table

    def has_state(self, state_hash: str) -> bool:
        """Alias for contains_state."""
        return self.contains_state(state_hash)

    def best_path(self, root: Optional[SearchNode] = None) -> List[SearchNode]:
        """Trace the highest-value trajectory from root to best leaf."""
        curr = root or self.root
        path: List[SearchNode] = [curr]
        while curr.children:
            # Pick child with highest visit count (most robust) or value
            best_child = max(curr.children, key=lambda c: (c.visits, c.value))
            path.append(best_child)
            curr = best_child
        return path

    def best_leaf(self, root: Optional[SearchNode] = None) -> SearchNode:
        """Return the leaf node ending the best path."""
        path = self.best_path(root)
        return path[-1]

    def __len__(self) -> int:
        return len(self.nodes)


# Alias for compatibility with blueprint naming
Tree = SearchTree


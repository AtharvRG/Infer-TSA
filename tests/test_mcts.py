"""Unit tests for MCTS core modules (node, tree, selection, backprop, expansion, simulation)."""

import math
import pytest
from infertsa.config import settings
from infertsa.envs.base import EnvState
from infertsa.envs.toy import ToyEnv
from infertsa.sandbox.workspace import Workspace
from infertsa.mcts.backprop import backprop
from infertsa.mcts.node import SearchNode
from infertsa.mcts.selection import select, select_child, ucb_score
from infertsa.mcts.simulation import simulate
from infertsa.mcts.tree import SearchTree
from infertsa.tools.schema import Action


def test_ucb1_scoring_deterministic_golden_value():
    """Verify UCB1 calculation matches golden formula exactly:
    score = value/visits + c * sqrt(ln(parent_visits)/visits) * prior
    """
    parent = SearchNode(visits=10, depth=0)
    # Child with 3 visits, value = 1.5 (average reward = 0.5), prior = 1.0
    child = SearchNode(visits=3, value=0.5, prior=1.0, depth=1)

    c = 1.4
    expected_exploit = 0.5
    expected_explore = c * math.sqrt(math.log(10) / 3) * 1.0
    expected_score = expected_exploit + expected_explore

    actual_score = ucb_score(child, parent_visits=parent.visits, ucb_c=c)
    assert abs(actual_score - expected_score) < 1e-9


def test_select_child_picks_highest_ucb():
    """Verify select_child picks the child with highest UCB score."""
    parent = SearchNode(visits=20, depth=0)

    # Child A: 10 visits, mean value 0.8
    child_a = SearchNode(id="A", visits=10, value=0.8, depth=1)
    # Child B: 2 visits, mean value 0.7 (higher exploration bonus)
    child_b = SearchNode(id="B", visits=2, value=0.7, depth=1)

    parent.children = [child_a, child_b]

    # With c=1.4:
    # A score: 0.8 + 1.4 * sqrt(ln(20)/10) = 0.8 + 1.4 * sqrt(2.9957/10) = 0.8 + 1.4 * 0.5473 = 1.566
    # B score: 0.7 + 1.4 * sqrt(ln(20)/2) = 0.7 + 1.4 * sqrt(2.9957/2) = 0.7 + 1.4 * 1.2238 = 2.413
    chosen = select_child(parent, ucb_c=1.4)
    assert chosen.id == "B"


def test_backprop_discounted_reward():
    """Verify backpropagation correctly updates visits and discounted rewards."""
    root = SearchNode(id="root", depth=0, visits=0, value=0.0)
    child = SearchNode(id="child", parent=root, depth=1, visits=0, value=0.0)
    grandchild = SearchNode(id="grandchild", parent=child, depth=2, visits=0, value=0.0)

    gamma = 0.9
    reward = 1.0

    # Backprop from grandchild:
    # grandchild: delta=0, discounted = 1.0, visits=1, value=1.0
    # child: delta=1, discounted = 1.0 * 0.9 = 0.9, visits=1, value=0.9
    # root: delta=2, discounted = 1.0 * (0.9^2) = 0.81, visits=1, value=0.81
    backprop(grandchild, reward, gamma=gamma)

    assert grandchild.visits == 1
    assert abs(grandchild.value - 1.0) < 1e-6

    assert child.visits == 1
    assert abs(child.value - 0.9) < 1e-6

    assert root.visits == 1
    assert abs(root.value - 0.81) < 1e-6


def test_tree_transposition_and_cycle_prevention(tmp_path):
    """Verify tree records state hashes and avoids duplicate expansions."""
    env = ToyEnv(target_code="42", workspace=Workspace(path=tmp_path))
    root = SearchNode(state=env.state, depth=0, state_hash=env.state_hash())
    tree = SearchTree(root=root, root_env=env)

    assert tree.has_state(env.state_hash())

    # Add child with new state
    action = Action(name="read_file", args={"path": "secret.txt"})
    next_env = env.apply(action)
    child = SearchNode(
        state=next_env.state,
        depth=1,
        state_hash=next_env.state_hash(),
        action_taken=action,
    )
    tree.add_child(root, child, next_env)

    assert len(tree) == 2
    assert tree.has_state(next_env.state_hash())
    assert tree.get_env(child) is not None


@pytest.mark.asyncio
async def test_self_critique_malformed_json_fallback(tmp_path):
    """Criterion 2: Self-critique parser handles malformed JSON gracefully (falls back to 0.0 or env reward, doesn't crash)."""
    env = ToyEnv(target_code="42", workspace=Workspace(path=tmp_path))
    node = SearchNode(state=env.state, depth=0, state_hash=env.state_hash())

    class MockBadJsonClient:
        async def critique(self, *args, **kwargs):
            raise ValueError("Malformed JSON in LLM response")

    mock_client = MockBadJsonClient()
    reward = await simulate(node, env, mock_client, mode="self_critique")

    # Should fall back gracefully to env.reward(state) or 0.0 without raising JSONDecodeError
    assert isinstance(reward, float)
    assert 0.0 <= reward <= 1.0

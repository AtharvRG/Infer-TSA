"""End-to-end tests for MCTS search on ToyEnv (verifying solve in < 5K tokens)."""

import pytest
from infertsa.envs.toy import ToyEnv
from infertsa.llm.budget import Ledger, TokenBudget
from infertsa.llm.client import LLMClient
from infertsa.mcts.search import search
from infertsa.sandbox.workspace import Workspace
from infertsa.tools.schema import Action


class MockToySolverClient:
    """Mock LLM client proposing rational steps toward solving ToyEnv."""

    def __init__(self, ledger: Ledger) -> None:
        self.ledger = ledger

    async def expand(self, messages, tools, k=3, node_id=None):
        # Charge tokens to ledger
        self.ledger.spend(model="mock-flash", in_tok=80, out_tok=30, node_id=node_id)

        user_content = messages[-1]["content"] if messages else ""

        actions = []
        if "write_file" in user_content and "4289" in user_content:
            # Wrote result, now submit
            actions = [
                Action(name="submit", args={"summary": "Written secret code 4289 to result.txt"}),
            ]
        elif "SECRET_CODE=4289" in user_content:
            # Found secret code, write to result.txt
            actions = [
                Action(name="write_file", args={"path": "result.txt", "content": "4289"}),
            ]
        elif "secret.txt" in user_content:
            # Saw directory listing with secret.txt, read it
            actions = [
                Action(name="read_file", args={"path": "secret.txt"}),
                Action(name="read_file", args={"path": "config.json"}),
            ]
        else:
            # Initial step: list files
            actions = [
                Action(name="list_dir", args={"path": "."}),
                Action(name="read_file", args={"path": "README.md"}),
            ]

        return actions[:k]

    async def critique(self, messages, rubric, node_id=None):
        self.ledger.spend(model="mock-flash", in_tok=50, out_tok=20, node_id=node_id)
        user_content = messages[-1]["content"] if messages else ""

        if "write_file" in user_content and "4289" in user_content:
            return 1.0, "Found secret and wrote result file."
        elif "SECRET_CODE=4289" in user_content:
            return 0.6, "Found secret code."
        elif "secret.txt" in user_content:
            return 0.3, "Discovered secret.txt in directory."
        return 0.1, "Initial exploration."

    async def finalize(self, messages, tools, node_id=None):
        self.ledger.spend(model="mock-flagship", in_tok=100, out_tok=40, node_id=node_id)
        return (
            Action(name="submit", args={"summary": "Solved secret code discovery"}),
            "Trajectory successfully inspected secret.txt and wrote 4289 into result.txt.",
        )


@pytest.mark.asyncio
async def test_mcts_toy_env_solve_under_5k_tokens(tmp_path):
    """Criterion 6: Wire MCTS to ToyEnv — achieve a successful solve on the toy task with < 5K tokens."""
    workspace = Workspace(path=tmp_path / "toy_run")
    env = ToyEnv(target_code="4289", workspace=workspace)

    budget = TokenBudget(
        max_flash_tokens=50_000,
        max_flagship_tokens=10_000,
    )
    ledger = Ledger(run_id="toy-solve-test", budget=budget)
    mock_client = MockToySolverClient(ledger=ledger)

    result = await search(
        env=env,
        budget=budget,
        client=mock_client,
        run_id="toy-solve-test",
    )

    # Assert solve
    assert result.solved is True
    assert result.reward >= 1.0

    best_node = result.path[-1]
    best_env = result.tree.get_env(best_node)
    assert best_env.solved(best_node.state) is True
    assert best_env.reward(best_node.state) >= 1.0

    # Verify result.txt exists and contains secret code in the winning branch
    assert best_env.workspace.exists("result.txt")
    result_content = best_env.workspace.read_file("result.txt").strip()
    assert "4289" in result_content

    # Assert hard token cap: must solve in < 5,000 tokens
    total_tokens = result.budget.total_tokens
    assert total_tokens < 5_000, f"Expected solve under 5,000 tokens, got {total_tokens}"
    assert result.total_nodes > 1

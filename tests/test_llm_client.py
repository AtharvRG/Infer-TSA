"""Tests for LLMClient mock calling, expand, finalize, and token tracking."""

from unittest.mock import AsyncMock, MagicMock
import pytest
from pathlib import Path

from infertsa.llm.budget import Ledger
from infertsa.llm.client import LLMClient
from infertsa.tools.schema import Action, DEFAULT_CODING_TOOLS


@pytest.mark.asyncio
async def test_llm_client_expand_and_finalize(tmp_path: Path):
    db_file = tmp_path / "test_client.db"
    ledger = Ledger(run_id="test-client-run", db_path=db_file)

    # Build mock response
    mock_choice = MagicMock()
    mock_choice.message.content = "I will inspect files"
    mock_tc = MagicMock()
    mock_tc.function.name = "list_dir"
    mock_tc.function.arguments = '{"path": "."}'
    mock_choice.message.tool_calls = [mock_tc]

    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    mock_resp.usage.prompt_tokens = 50
    mock_resp.usage.completion_tokens = 25

    mock_openai = MagicMock()
    mock_openai.chat.completions.create = AsyncMock(return_value=mock_resp)

    client = LLMClient(ledger=ledger, client=mock_openai)

    # Test expand
    actions = await client.expand(
        messages=[{"role": "user", "content": "list directory"}],
        tools=DEFAULT_CODING_TOOLS,
        k=2,
    )
    assert len(actions) == 1
    assert actions[0].name == "list_dir"
    assert actions[0].args == {"path": "."}
    assert ledger.budget.total_flash_tokens == 150  # 2 calls * 75 tokens

    # Test finalize
    final_action, rationale = await client.finalize(
        messages=[{"role": "user", "content": "finalize path"}],
    )
    assert final_action.name == "list_dir"
    assert rationale == "I will inspect files"
    assert ledger.budget.total_flagship_tokens == 75


@pytest.mark.asyncio
async def test_llm_client_critique_parsing(tmp_path: Path):
    db_file = tmp_path / "test_critique.db"
    ledger = Ledger(run_id="test-critique-run", db_path=db_file)

    mock_choice = MagicMock()
    mock_choice.message.content = '```json\n{"score": 0.85, "reason": "All tests pass successfully"}\n```'
    mock_choice.message.tool_calls = None

    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    mock_resp.usage.prompt_tokens = 40
    mock_resp.usage.completion_tokens = 20

    mock_openai = MagicMock()
    mock_openai.chat.completions.create = AsyncMock(return_value=mock_resp)

    client = LLMClient(ledger=ledger, client=mock_openai)
    score, reason = await client.critique(
        messages=[{"role": "user", "content": "Evaluate current progress"}],
        rubric="Has test suite passed?",
    )
    assert score == 0.85
    assert "All tests pass" in reason

"""Unit tests for token budget, ledger persistence, and router logic."""

import time
import pytest
from pathlib import Path

from arbiter.llm.budget import BudgetExhausted, Ledger, TokenBudget
from arbiter.llm.router import route_call
from arbiter.tools.schema import Action


def test_token_budget_properties():
    budget = TokenBudget(
        flash_in=100,
        flash_out=50,
        flagship_in=200,
        flagship_out=100,
        max_flash_tokens=1000,
        max_flagship_tokens=1000,
    )
    assert budget.total_flash_tokens == 150
    assert budget.total_flagship_tokens == 300
    assert budget.total_tokens == 450
    assert budget.dollars > 0


def test_budget_exhaustion_flash(tmp_path: Path):
    db_file = tmp_path / "test_arbiter.db"
    budget = TokenBudget(max_flash_tokens=500, max_flagship_tokens=1000)
    ledger = Ledger(run_id="run-1", budget=budget, db_path=db_file)

    # Within budget
    ledger.spend("glm-4-flash", in_tok=200, out_tok=200)
    assert not ledger.exhausted()

    # Exceeding budget raises BudgetExhausted
    with pytest.raises(BudgetExhausted):
        ledger.spend("glm-4-flash", in_tok=100, out_tok=50)


def test_budget_exhaustion_flagship(tmp_path: Path):
    db_file = tmp_path / "test_arbiter.db"
    budget = TokenBudget(max_flash_tokens=1000, max_flagship_tokens=300)
    ledger = Ledger(run_id="run-2", budget=budget, db_path=db_file)

    with pytest.raises(BudgetExhausted):
        ledger.spend("glm-4-plus", in_tok=200, out_tok=150)


def test_ledger_persistence_and_timing(tmp_path: Path):
    """Test token ledger persists every API call to SQLite within 1s of response."""
    db_file = tmp_path / "test_arbiter.db"
    ledger = Ledger(run_id="run-test", db_path=db_file)

    start_time = time.time()
    ledger.spend("glm-4-flash", in_tok=10, out_tok=20, node_id="node-123")
    elapsed = time.time() - start_time

    # Must persist within 1 second
    assert elapsed < 1.0

    import sqlite3
    with sqlite3.connect(db_file) as conn:
        cursor = conn.execute("SELECT run_id, node_id, model, in_tok, out_tok FROM token_ledger")
        rows = cursor.fetchall()
        assert len(rows) == 1
        assert rows[0] == ("run-test", "node-123", "glm-4-flash", 10, 20)


def test_router_logic():
    budget = TokenBudget(max_flash_tokens=10000, max_flagship_tokens=5000)

    # Expand with healthy budget
    model, k = route_call("expand", budget, default_k=3)
    assert "flash" in model.lower()
    assert k == 3

    # Expand with low flash budget
    low_budget = TokenBudget(
        flash_in=4500,
        flash_out=4500,
        max_flash_tokens=10000,
        max_flagship_tokens=5000,
    )
    model, k = route_call("expand", low_budget, default_k=3)
    assert k <= 2

    # Finalize phase routes to flagship model
    model, k = route_call("finalize", budget)
    assert "plus" in model.lower() or "large" in model.lower() or model == "glm-4-plus"
    assert k == 1


def test_action_hash_and_equality():
    a1 = Action(name="read_file", args={"path": "main.py"})
    a2 = Action(name="read_file", args={"path": "main.py"})
    a3 = Action(name="edit_file", args={"path": "main.py", "old_str": "a", "new_str": "b"})

    assert a1 == a2
    assert hash(a1) == hash(a2)
    assert a1 != a3
    assert len({a1, a2, a3}) == 2

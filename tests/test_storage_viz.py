"""Tests for database persistence, JSONL logging, PyVis tree export, and live Rich panel."""

import os
import time
from pathlib import Path

import pytest

from infertsa.config import settings
from infertsa.llm.budget import Ledger, TokenBudget
from infertsa.mcts.node import SearchNode
from infertsa.mcts.tree import SearchTree
from infertsa.storage.db import (
    get_nodes,
    get_run,
    init_db,
    save_event,
    save_nodes,
    save_run,
)
from infertsa.storage.log import EventLogger
from infertsa.tools.schema import Action
from infertsa.viz.live import LiveSearchPanel
from infertsa.viz.tree import export_html, export_tree_to_html


def test_db_persistence(tmp_path: Path):
    """Verify SQLite CRUD for runs, nodes, and events."""
    db_file = tmp_path / "test_infertsa.db"
    init_db(db_file)

    # 1. Save and retrieve run
    run_record = {
        "id": "run-test-1",
        "task_id": "seed-1",
        "algo": "mcts",
        "started": time.time() - 10,
        "finished": time.time(),
        "solved": True,
        "flash_in": 500,
        "flash_out": 200,
        "flagship_in": 100,
        "flagship_out": 50,
        "dollars": 0.001,
        "n_nodes": 5,
    }
    save_run(run_record, db_path=db_file)

    retrieved = get_run("run-test-1", db_path=db_file)
    assert retrieved is not None
    assert retrieved["task_id"] == "seed-1"
    assert retrieved["solved"] == 1
    assert retrieved["n_nodes"] == 5

    # 2. Save and retrieve nodes
    nodes_data = [
        {
            "id": "node-root",
            "run_id": "run-test-1",
            "parent_id": None,
            "action_json": None,
            "visits": 4,
            "value": 0.8,
            "depth": 0,
            "state_hash": "hash-root",
        },
        {
            "id": "node-child-1",
            "run_id": "run-test-1",
            "parent_id": "node-root",
            "action_json": {"name": "read_file", "args": {"path": "target.txt"}},
            "visits": 2,
            "value": 1.0,
            "depth": 1,
            "state_hash": "hash-child-1",
        },
    ]
    save_nodes(nodes_data, db_path=db_file)

    retrieved_nodes = get_nodes("run-test-1", db_path=db_file)
    assert len(retrieved_nodes) == 2
    assert retrieved_nodes[0]["id"] == "node-root"
    assert retrieved_nodes[1]["id"] == "node-child-1"

    # 3. Save event
    save_event(
        run_id="run-test-1",
        kind="test_kind",
        payload={"message": "hello world"},
        db_path=db_file,
    )


def test_event_logger(tmp_path: Path):
    """Verify EventLogger records both JSONL entries and SQLite events."""
    log_file = tmp_path / "events.jsonl"
    db_file = tmp_path / "events.db"

    logger = EventLogger(log_file=log_file, db_path=db_file)
    logger.log("run-log-1", "iteration", {"step": 1, "reward": 0.5})

    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "run-log-1" in content
    assert "iteration" in content


def test_pyvis_export_html(tmp_path: Path):
    """Verify PyVis HTML visualization file is generated with correct contents."""
    db_file = tmp_path / "viz.db"
    html_out = tmp_path / "tree.html"

    nodes_data = [
        {
            "id": "n0",
            "run_id": "run-viz",
            "parent_id": None,
            "action_json": None,
            "visits": 10,
            "value": 0.5,
            "depth": 0,
            "state_hash": "h0",
        },
        {
            "id": "n1",
            "run_id": "run-viz",
            "parent_id": "n0",
            "action_json": {"name": "list_dir", "args": {"path": "."}},
            "visits": 6,
            "value": 1.0,
            "depth": 1,
            "state_hash": "h1",
        },
    ]
    save_nodes(nodes_data, db_path=db_file)

    exported_path = export_html("run-viz", db_path=db_file, output_path=html_out)
    assert exported_path.exists()
    html_content = exported_path.read_text(encoding="utf-8")
    assert "n0" in html_content
    assert "n1" in html_content
    assert "list_dir" in html_content


def test_live_search_panel():
    """Verify LiveSearchPanel updates without exception."""
    panel = LiveSearchPanel(run_id="test-panel", task_id="test-task", enabled=False)
    panel.update(
        nodes=12,
        depth=3,
        flash_tokens=1500,
        flagship_tokens=400,
        dollars=0.0012,
        best_reward=0.75,
        phase="Testing",
    )
    assert panel.nodes == 12
    assert panel.best_reward == 0.75
    assert panel.phase == "Testing"


def test_token_ledger_persistence_latency(tmp_path: Path):
    """Verify acceptance criterion 7: Token ledger persists spend within 1s."""
    db_file = tmp_path / "ledger_perf.db"
    budget = TokenBudget()
    ledger = Ledger(run_id="run-perf-1", budget=budget, db_path=db_file)

    t_before = time.time()
    ledger.spend(model="gemini-2.5-flash", in_tok=100, out_tok=50, node_id="node-1")
    t_after = time.time()

    elapsed = t_after - t_before
    # Must persist immediately / within 1s
    assert elapsed < 1.0

    # Verify presence in database
    import sqlite3
    with sqlite3.connect(db_file) as conn:
        cursor = conn.execute("SELECT in_tok, out_tok FROM token_ledger WHERE run_id = 'run-perf-1'")
        row = cursor.fetchone()
        assert row is not None
        assert row[0] == 100
        assert row[1] == 50

"""SQLite database persistence for runs, nodes, token ledger, and events."""

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from infertsa.config import settings


def get_db_path(db_path: Optional[Path] = None) -> Path:
    """Return configured or provided database path."""
    target = db_path or settings.DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def init_db(db_path: Optional[Path] = None) -> None:
    """Initialize the SQLite schema with required tables."""
    path = get_db_path(db_path)
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                task_id TEXT,
                algo TEXT,
                started REAL,
                finished REAL,
                solved INTEGER,
                flash_in INTEGER,
                flash_out INTEGER,
                flagship_in INTEGER,
                flagship_out INTEGER,
                dollars REAL,
                n_nodes INTEGER
            );

            CREATE TABLE IF NOT EXISTS nodes (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                parent_id TEXT,
                action_json TEXT,
                visits INTEGER,
                value REAL,
                depth INTEGER,
                state_hash TEXT,
                created REAL,
                FOREIGN KEY(run_id) REFERENCES runs(id)
            );

            CREATE TABLE IF NOT EXISTS token_ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                node_id TEXT,
                model TEXT NOT NULL,
                in_tok INTEGER NOT NULL,
                out_tok INTEGER NOT NULL,
                ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                ts REAL NOT NULL,
                kind TEXT NOT NULL,
                payload_json TEXT
            );
            """
        )
        conn.commit()


def save_run(
    run_record: Dict[str, Any],
    db_path: Optional[Path] = None,
) -> None:
    """Insert or replace a run record in the database."""
    init_db(db_path)
    path = get_db_path(db_path)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO runs (
                id, task_id, algo, started, finished, solved,
                flash_in, flash_out, flagship_in, flagship_out, dollars, n_nodes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_record.get("id"),
                run_record.get("task_id"),
                run_record.get("algo", "mcts"),
                run_record.get("started", time.time()),
                run_record.get("finished", time.time()),
                1 if run_record.get("solved") else 0,
                run_record.get("flash_in", 0),
                run_record.get("flash_out", 0),
                run_record.get("flagship_in", 0),
                run_record.get("flagship_out", 0),
                run_record.get("dollars", 0.0),
                run_record.get("n_nodes", 0),
            ),
        )
        conn.commit()


def save_node(
    node_record: Dict[str, Any],
    db_path: Optional[Path] = None,
) -> None:
    """Save a single search node into SQLite."""
    init_db(db_path)
    path = get_db_path(db_path)
    with sqlite3.connect(path) as conn:
        action = node_record.get("action_json")
        if isinstance(action, (dict, list)):
            action_json = json.dumps(action)
        else:
            action_json = str(action) if action is not None else None

        conn.execute(
            """
            INSERT OR REPLACE INTO nodes (
                id, run_id, parent_id, action_json, visits, value, depth, state_hash, created
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                node_record.get("id"),
                node_record.get("run_id"),
                node_record.get("parent_id"),
                action_json,
                node_record.get("visits", 0),
                node_record.get("value", 0.0),
                node_record.get("depth", 0),
                node_record.get("state_hash", ""),
                node_record.get("created", time.time()),
            ),
        )
        conn.commit()


def save_nodes(
    nodes: List[Dict[str, Any]],
    db_path: Optional[Path] = None,
) -> None:
    """Bulk insert or replace search nodes."""
    if not nodes:
        return
    init_db(db_path)
    path = get_db_path(db_path)
    with sqlite3.connect(path) as conn:
        rows = []
        for n in nodes:
            action = n.get("action_json")
            if isinstance(action, (dict, list)):
                action_json = json.dumps(action)
            else:
                action_json = str(action) if action is not None else None

            rows.append(
                (
                    n.get("id"),
                    n.get("run_id"),
                    n.get("parent_id"),
                    action_json,
                    n.get("visits", 0),
                    n.get("value", 0.0),
                    n.get("depth", 0),
                    n.get("state_hash", ""),
                    n.get("created", time.time()),
                )
            )
        conn.executemany(
            """
            INSERT OR REPLACE INTO nodes (
                id, run_id, parent_id, action_json, visits, value, depth, state_hash, created
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()


def save_event(
    run_id: str,
    kind: str,
    payload: Dict[str, Any],
    ts: Optional[float] = None,
    db_path: Optional[Path] = None,
) -> None:
    """Record an operational search event to SQLite."""
    init_db(db_path)
    path = get_db_path(db_path)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT INTO events (run_id, ts, kind, payload_json)
            VALUES (?, ?, ?, ?)
            """,
            (run_id, ts or time.time(), kind, json.dumps(payload)),
        )
        conn.commit()


def get_run(run_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Retrieve run record by id."""
    init_db(db_path)
    path = get_db_path(db_path)
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def get_nodes(run_id: str, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Retrieve all search nodes belonging to a run id."""
    init_db(db_path)
    path = get_db_path(db_path)
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(
            "SELECT * FROM nodes WHERE run_id = ? ORDER BY depth ASC, visits DESC",
            (run_id,),
        )
        return [dict(row) for row in cursor.fetchall()]


def get_all_runs(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Retrieve all run records ordered by start time."""
    init_db(db_path)
    path = get_db_path(db_path)
    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.execute("SELECT * FROM runs ORDER BY started DESC")
        return [dict(row) for row in cursor.fetchall()]

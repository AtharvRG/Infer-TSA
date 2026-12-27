"""JSONL event stream logger for InferTSA search iterations and lifecycle events."""

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from infertsa.config import settings
from infertsa.storage.db import save_event

logger = logging.getLogger(__name__)


class EventLogger:
    """Thread-safe event logger writing structured events to JSONL and SQLite."""

    def __init__(
        self,
        log_file: Optional[Path] = None,
        db_path: Optional[Path] = None,
    ) -> None:
        self.log_file = log_file or (settings.DB_PATH.parent / "events.jsonl")
        self.db_path = db_path or settings.DB_PATH
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(
        self,
        run_id: str,
        kind: str,
        payload: Dict[str, Any],
        ts: Optional[float] = None,
    ) -> None:
        """Write an event record to both the JSONL file and SQLite database.

        Args:
            run_id: Unique identifier of the search run.
            kind: Event type classification (e.g., 'iteration', 'solve', 'budget').
            payload: Structured dictionary containing event details.
            ts: Optional timestamp; defaults to current epoch time.
        """
        now = ts or time.time()
        record = {
            "run_id": run_id,
            "ts": now,
            "kind": kind,
            "payload": payload,
        }

        with self._lock:
            # 1. Write to JSONL
            try:
                with open(self.log_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, default=str) + "\n")
            except Exception as e:
                logger.warning(f"Failed to append to JSONL log: {e}")

            # 2. Persist to SQLite
            try:
                save_event(
                    run_id=run_id,
                    kind=kind,
                    payload=payload,
                    ts=now,
                    db_path=self.db_path,
                )
            except Exception as e:
                logger.warning(f"Failed to persist event to SQLite: {e}")


# Default global instance
default_event_logger = EventLogger()

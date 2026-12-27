"""Token budget, ledger, and cost governance."""

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from infertsa.config import settings


class BudgetExhausted(Exception):
    """Raised when token or time budget is exceeded."""


@dataclass
class TokenBudget:
    """Snapshot of token consumption and budget limits."""

    flash_in: int = 0
    flash_out: int = 0
    flagship_in: int = 0
    flagship_out: int = 0
    max_flash_tokens: int = field(default_factory=lambda: settings.MAX_FLASH_TOKENS)
    max_flagship_tokens: int = field(default_factory=lambda: settings.MAX_FLAGSHIP_TOKENS)
    max_wall_seconds: int = field(default_factory=lambda: settings.MAX_WALL_SECONDS)
    start_time: float = field(default_factory=time.time)

    @property
    def total_flash_tokens(self) -> int:
        """Total tokens consumed by the flash tier."""
        return self.flash_in + self.flash_out

    @property
    def total_flagship_tokens(self) -> int:
        """Total tokens consumed by the flagship tier."""
        return self.flagship_in + self.flagship_out

    @property
    def total_tokens(self) -> int:
        """Total tokens consumed across all models."""
        return self.total_flash_tokens + self.total_flagship_tokens

    @property
    def elapsed_seconds(self) -> float:
        """Elapsed runtime in seconds since budget creation."""
        return time.time() - self.start_time

    @property
    def dollars(self) -> float:
        """Estimated cost in dollars according to configured per-token rates."""
        return (
            self.flash_in * settings.FLASH_IN_RATE
            + self.flash_out * settings.FLASH_OUT_RATE
            + self.flagship_in * settings.FLAGSHIP_IN_RATE
            + self.flagship_out * settings.FLAGSHIP_OUT_RATE
        )


class Ledger:
    """Tracks token spend, enforces hard caps, and persists to SQLite."""

    def __init__(
        self,
        run_id: str,
        budget: Optional[TokenBudget] = None,
        db_path: Optional[Path] = None,
    ) -> None:
        self.run_id = run_id
        self.budget = budget or TokenBudget()
        self.db_path = db_path or settings.DB_PATH
        self._init_db()

    def _init_db(self) -> None:
        """Ensure SQLite schema exists for token ledger."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS token_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    node_id TEXT,
                    model TEXT NOT NULL,
                    in_tok INTEGER NOT NULL,
                    out_tok INTEGER NOT NULL,
                    ts TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            conn.commit()

    def is_flash_model(self, model: str) -> bool:
        """Return True if model belongs to the flash expansion tier."""
        return "flash" in model.lower() or model == settings.EXPAND_MODEL

    def can_spend(self, model: str, estimate: int = 1000) -> bool:
        """Check whether adding estimate tokens would violate budget limits.

        Args:
            model: Model name string.
            estimate: Expected token consumption.

        Returns:
            bool: True if spend is within budget, False otherwise.
        """
        if self.budget.elapsed_seconds > self.budget.max_wall_seconds:
            return False

        if self.is_flash_model(model):
            return (self.budget.total_flash_tokens + estimate) <= self.budget.max_flash_tokens
        else:
            return (self.budget.total_flagship_tokens + estimate) <= self.budget.max_flagship_tokens

    def flash_exhausted(self) -> bool:
        """Check if flash expansion budget or wall clock is exhausted."""
        if self.budget.elapsed_seconds > self.budget.max_wall_seconds:
            return True
        min_flash_buffer = min(100, max(1, self.budget.max_flash_tokens // 10))
        return (self.budget.total_flash_tokens + min_flash_buffer) >= self.budget.max_flash_tokens

    def flagship_exhausted(self) -> bool:
        """Check if flagship budget or wall clock is exhausted."""
        if self.budget.elapsed_seconds > self.budget.max_wall_seconds:
            return True
        return self.budget.total_flagship_tokens >= self.budget.max_flagship_tokens

    def exhausted(self) -> bool:
        """Check if any hard budget cap is reached.

        Returns:
            bool: True if budget is fully exhausted.
        """
        if self.budget.elapsed_seconds > self.budget.max_wall_seconds:
            return True
        if self.budget.total_flash_tokens >= self.budget.max_flash_tokens:
            return True
        if self.budget.total_flagship_tokens >= self.budget.max_flagship_tokens:
            return True
        min_flash_buffer = min(100, max(1, self.budget.max_flash_tokens // 10))
        if (self.budget.total_flash_tokens + min_flash_buffer) > self.budget.max_flash_tokens:
            return True
        return False

    def spend(
        self,
        model: str,
        in_tok: int,
        out_tok: int,
        node_id: Optional[str] = None,
    ) -> TokenBudget:
        """Record token consumption and enforce hard limits.

        Args:
            model: Target model name.
            in_tok: Input/prompt tokens consumed.
            out_tok: Output/completion tokens consumed.
            node_id: Optional search node ID where spend occurred.

        Returns:
            TokenBudget: Current budget state snapshot.

        Raises:
            BudgetExhausted: If adding these tokens exceeds budget caps.
        """
        is_flash = self.is_flash_model(model)
        new_flash_in = self.budget.flash_in + (in_tok if is_flash else 0)
        new_flash_out = self.budget.flash_out + (out_tok if is_flash else 0)
        new_flagship_in = self.budget.flagship_in + (0 if is_flash else in_tok)
        new_flagship_out = self.budget.flagship_out + (0 if is_flash else out_tok)

        if (new_flash_in + new_flash_out) > self.budget.max_flash_tokens:
            raise BudgetExhausted(
                f"Flash token limit exceeded: {new_flash_in + new_flash_out} > {self.budget.max_flash_tokens}"
            )
        if (new_flagship_in + new_flagship_out) > self.budget.max_flagship_tokens:
            raise BudgetExhausted(
                f"Flagship token limit exceeded: {new_flagship_in + new_flagship_out} > {self.budget.max_flagship_tokens}"
            )

        # Update budget counters
        self.budget.flash_in = new_flash_in
        self.budget.flash_out = new_flash_out
        self.budget.flagship_in = new_flagship_in
        self.budget.flagship_out = new_flagship_out

        # Persist immediately to SQLite
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO token_ledger (run_id, node_id, model, in_tok, out_tok)
                VALUES (?, ?, ?, ?, ?)
                """,
                (self.run_id, node_id, model, in_tok, out_tok),
            )
            conn.commit()

        return self.snapshot()

    def snapshot(self) -> TokenBudget:
        """Return an immutable snapshot of current budget state."""
        return TokenBudget(
            flash_in=self.budget.flash_in,
            flash_out=self.budget.flash_out,
            flagship_in=self.budget.flagship_in,
            flagship_out=self.budget.flagship_out,
            max_flash_tokens=self.budget.max_flash_tokens,
            max_flagship_tokens=self.budget.max_flagship_tokens,
            max_wall_seconds=self.budget.max_wall_seconds,
            start_time=self.budget.start_time,
        )

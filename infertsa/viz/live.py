"""Live terminal visualization panel during MCTS search using Rich."""

import time
from typing import Optional

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


class LiveSearchPanel:
    """Renders a real-time terminal dashboard of MCTS search progress using Rich."""

    def __init__(
        self,
        run_id: str,
        task_id: str = "default",
        enabled: bool = True,
        max_wall_seconds: float = 300.0,
        console: Optional[Console] = None,
    ) -> None:
        self.run_id = run_id
        self.task_id = task_id
        self.enabled = enabled
        self.max_wall_seconds = max_wall_seconds
        self.console = console or Console()
        self.start_time = time.time()

        # Metrics tracked
        self.nodes: int = 0
        self.depth: int = 0
        self.flash_tokens: int = 0
        self.flagship_tokens: int = 0
        self.dollars: float = 0.0
        self.best_reward: float = 0.0
        self.phase: str = "Initializing"

        self._live: Optional[Live] = None

    def __enter__(self) -> "LiveSearchPanel":
        if self.enabled:
            self._live = Live(
                self._render_panel(),
                console=self.console,
                refresh_per_second=4,
                transient=False,
            )
            self._live.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._live:
            self.update(phase="Completed" if exc_type is None else "Terminated")
            self._live.stop()
            self._live = None

    def update(
        self,
        nodes: Optional[int] = None,
        depth: Optional[int] = None,
        flash_tokens: Optional[int] = None,
        flagship_tokens: Optional[int] = None,
        dollars: Optional[float] = None,
        best_reward: Optional[float] = None,
        phase: Optional[str] = None,
    ) -> None:
        """Update monitor metrics and refresh the terminal display."""
        if nodes is not None:
            self.nodes = nodes
        if depth is not None:
            self.depth = depth
        if flash_tokens is not None:
            self.flash_tokens = flash_tokens
        if flagship_tokens is not None:
            self.flagship_tokens = flagship_tokens
        if dollars is not None:
            self.dollars = dollars
        if best_reward is not None:
            self.best_reward = max(self.best_reward, best_reward)
        if phase is not None:
            self.phase = phase

        if self._live:
            self._live.update(self._render_panel())

    def _render_panel(self) -> Panel:
        """Construct the Rich Panel representation of search state."""
        elapsed = time.time() - self.start_time
        remaining = max(0.0, self.max_wall_seconds - elapsed)

        table = Table.grid(padding=(0, 2))
        table.add_column(style="cyan bold", justify="right")
        table.add_column(style="white", justify="left")
        table.add_column(style="cyan bold", justify="right")
        table.add_column(style="white", justify="left")

        # Row 1: Run & Phase
        table.add_row(
            "Run ID:",
            f"{self.run_id} ({self.task_id})",
            "Phase:",
            f"[bold yellow]{self.phase}[/bold yellow]",
        )

        # Row 2: Tree stats
        reward_color = "green" if self.best_reward >= 1.0 else ("amber" if self.best_reward > 0 else "red")
        table.add_row(
            "Nodes:",
            f"{self.nodes:,}",
            "Best Reward:",
            f"[{reward_color}]{self.best_reward:.3f}[/{reward_color}]",
        )

        # Row 3: Depth & Tokens
        total_tokens = self.flash_tokens + self.flagship_tokens
        table.add_row(
            "Frontier Depth:",
            f"{self.depth}",
            "Tokens (Total):",
            f"{total_tokens:,} ([dim]Flash: {self.flash_tokens:,} | Flagship: {self.flagship_tokens:,}[/dim])",
        )

        # Row 4: Cost & Time / ETA
        table.add_row(
            "Cost ($):",
            f"${self.dollars:.5f}",
            "Elapsed / ETA:",
            f"{elapsed:.1f}s / {remaining:.0f}s cap",
        )

        title = Text(" 🌿 InferTSA MCTS Search Monitor ", style="bold green on #181926")
        return Panel(
            table,
            title=title,
            border_style="bright_blue",
            padding=(1, 2),
        )

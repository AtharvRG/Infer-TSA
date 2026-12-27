#!/usr/bin/env python3
"""Verify reachable model IDs from configured API endpoint."""

import sys
import httpx
from rich.console import Console
from rich.table import Table

from infertsa.config import settings

console = Console()


def verify_models() -> int:
    """Query the models endpoint and display reachable model IDs."""
    base_url = settings.base_url.rstrip("/")
    api_key = settings.api_key

    console.print(f"[bold cyan]Querying endpoint:[/bold cyan] {base_url}")
    if not api_key or api_key == "your_api_key_here":
        console.print("[bold yellow]Warning: ZAI_API_KEY / MISTRAL_API_KEY is not set or is using placeholder.[/bold yellow]")
        console.print("Please set your API key in [bold].env[/bold] before calling live models.")
        return 1

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    models_url = f"{base_url}/models"

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(models_url, headers=headers)
            if resp.status_code != 200:
                console.print(f"[bold red]API returned HTTP {resp.status_code}:[/bold red] {resp.text}")
                return 1

            data = resp.json()
            models_list = data.get("data", [])
            if not models_list and isinstance(data, list):
                models_list = data

            table = Table(title="Reachable Model IDs")
            table.add_column("Model ID", style="green")
            table.add_column("Role / Match", style="cyan")

            for m in models_list:
                m_id = m.get("id") if isinstance(m, dict) else str(m)
                role = ""
                if m_id == settings.EXPAND_MODEL:
                    role = "[bold yellow]EXPAND_MODEL (Flash)[/bold yellow]"
                elif m_id == settings.FINALIZE_MODEL:
                    role = "[bold magenta]FINALIZE_MODEL (Flagship)[/bold magenta]"
                table.add_row(m_id, role)

            console.print(table)
            console.print(f"[bold green]Successfully retrieved {len(models_list)} models.[/bold green]")
            return 0

    except Exception as e:
        console.print(f"[bold red]Failed to connect to {models_url}:[/bold red] {e}")
        return 1


if __name__ == "__main__":
    sys.exit(verify_models())

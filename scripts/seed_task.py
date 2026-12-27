"""Smoke test script: Run MCTS search on seed-1 ToyEnv task."""

import asyncio
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from infertsa.config import settings
from infertsa.envs.toy import ToyEnv
from infertsa.llm.budget import Ledger, TokenBudget
from infertsa.llm.client import LLMClient
from infertsa.mcts.search import search
from infertsa.sandbox.workspace import Workspace


async def main():
    print("=" * 60)
    print("InferTSA MCTS Smoke Test: Seed-1 Toy Task")
    print("=" * 60)

    workspace = Workspace()
    env = ToyEnv(target_code="4289", workspace=workspace)

    api_key_val = (
        os.environ.get("ZAI_API_KEY")
        or os.environ.get("MISTRAL_API_KEY")
        or os.environ.get("LLM_API_KEY")
        or (settings.ZAI_API_KEY.get_secret_value() if settings.ZAI_API_KEY else "")
    )
    has_api_key = (
        bool(api_key_val)
        and not api_key_val.startswith("your-")
        and "placeholder" not in api_key_val.lower()
        and os.environ.get("INFERTSA_MOCK") != "1"
        and "--mock" not in sys.argv
    )

    budget = TokenBudget(
        max_flash_tokens=settings.MAX_FLASH_TOKENS,
        max_flagship_tokens=settings.MAX_FLAGSHIP_TOKENS,
    )
    run_id = "seed-1"
    ledger = Ledger(run_id=run_id, budget=budget)

    if not has_api_key:
        print("[!] No active LLM API key detected in environment (.env).")
        print("[*] Running in mock validation mode to verify MCTS loop & budget governor...")
        from tests.test_e2e import MockToySolverClient

        client = MockToySolverClient(ledger=ledger)
    else:
        print(f"[*] Endpoint: {settings.ZAI_BASE_URL}")
        print(f"[*] Expansion model: {settings.EXPAND_MODEL}")
        print(f"[*] Finalize model:  {settings.FINALIZE_MODEL}")
        client = LLMClient(ledger=ledger)

    print("[*] Starting MCTS search...")
    result = await search(env=env, budget=budget, client=client, run_id=run_id)

    best_node = result.path[-1]
    best_env = result.tree.get_env(best_node)

    print("\n" + "=" * 60)
    print(f"Run ID:         {result.run_id}")
    print(f"Solved:         {result.solved}")
    print(f"Best Reward:    {result.reward:.2f}")
    print(f"Tree Nodes:     {result.total_nodes}")
    print(f"Path Length:    {len(result.path)} steps")
    print(f"Elapsed Time:   {result.elapsed_seconds:.2f}s")
    print(f"Flash Tokens:   in={budget.flash_in}, out={budget.flash_out}")
    print(f"Flagship Toks:  in={budget.flagship_in}, out={budget.flagship_out}")
    print(f"Total Tokens:   {budget.total_tokens}")
    print(f"Total Cost:     ${budget.dollars:.6f}")
    print(f"Rationale:      {result.rationale}")
    print("=" * 60)

    if best_env.workspace.exists("result.txt"):
        res = best_env.workspace.read_file("result.txt").strip()
        print(f"[+] result.txt content: '{res}'")
    else:
        print("[-] result.txt not written.")

    return 0 if result.solved else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

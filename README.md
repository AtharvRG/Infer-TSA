# InferTSA — MCTS Inference-Time Search over LLM Tool Calls

InferTSA is an inference-time search agent that runs **Monte-Carlo Tree Search (MCTS) over LLM tool-call actions**. A cheap "expansion" model proposes candidate actions at each tree node; a flagship model verifies and finalizes only the most promising path. A hard token budget caps cost per task, making spend **predictable and bounded**. The system benchmarks against a plain ReAct baseline on SWE-bench Lite, producing a cost/quality Pareto frontier.

No LangChain, no LlamaIndex, no agent frameworks — just a `while` loop, a `heapq`, and UCB1.

---

## Architecture

```mermaid
graph TD
    CLI["CLI (typer)"] --> Search["MCTS Search Loop"]
    CLI --> React["ReAct Baseline"]
    CLI --> Eval["Eval Runner"]

    Search --> Select["UCB1 Selection<br/>+ Progressive Widening"]
    Search --> Expand["Expansion (Flash Model)<br/>K parallel candidates"]
    Search --> Sim["Simulation<br/>Self-Critique / Rollout"]
    Search --> BP["Backpropagation<br/>Discounted Rewards"]

    Expand --> Flash["Flash LLM<br/>(cheap, fast)"]
    Search --> Final["Finalization<br/>(Flagship LLM)"]
    Final --> Flagship["Flagship LLM<br/>(accurate, expensive)"]

    Flash --> Budget["Token Budget<br/>Governor"]
    Flagship --> Budget
    Budget --> Ledger["SQLite Ledger<br/>(infertsa.db)"]

    Search --> Env["Environment<br/>(ToyEnv / CodingEnv)"]
    Env --> Sandbox["Docker Sandbox<br/>(network=none)"]
    Env --> Tools["Tools: read_file, edit_file,<br/>list_dir, grep, run_tests"]

    Search --> Viz["Visualization"]
    Viz --> PyVis["PyVis Tree HTML"]
    Viz --> Rich["Rich Live Panel"]
    Viz --> Log["JSONL Event Log"]

    Eval --> Report["report.md + pareto.csv"]
```

---

## Setup

### 1. Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Required variables:

| Variable | Description |
|----------|-------------|
| `ZAI_API_KEY` | Your API key (Google AI / Z.ai / compatible endpoint) |
| `ZAI_BASE_URL` | API base URL (e.g. `https://generativelanguage.googleapis.com/v1beta/openai`) |
| `EXPAND_MODEL` | Cheap expansion model ID (e.g. `gemini-2.0-flash-lite`) |
| `FINALIZE_MODEL` | Flagship model ID (e.g. `gemini-2.5-flash`) |

See `.env.example` for the full list of configurable options.

### 2. Install

```bash
pip install -e ".[dev]"
```

### 3. Build the Sandbox (optional, for SWE-bench)

```bash
infertsa sandbox build
# or
docker build -t infertsa-sandbox:latest .
```

---

## Quickstart

### Run a Single Search (Toy Task)

```bash
infertsa search --task seed-1 --budget 50000 --viz --live
```

This runs MCTS on a simple file-puzzle task, shows a live Rich panel, and opens an interactive tree HTML.

### Run Evaluation

```bash
# MCTS only
infertsa eval --suite toy --n 5 --algo mcts

# Both MCTS and ReAct for comparison
infertsa eval --suite swe-bench-lite --n 20 --algo both
```

This produces `data/report.md` (comparison table) and `data/pareto.csv` (per-task rows).

### View a Previous Tree

```bash
infertsa viz <run-id>
```

### Verify Available Models

```bash
infertsa verify-models
```

---

## Cost Model

InferTSA uses a **cascade architecture** to control cost:

1. **Expansion (Flash tier)**: The cheapest available model generates K=3 candidate actions per MCTS node. Parallel calls with varied temperature produce diverse options.

2. **Finalization (Flagship tier)**: Only the best path (selected by UCB1 scores) is reviewed by the expensive flagship model once at the end.

3. **Budget Governor**: Hard caps prevent runaway spend:
   - `MAX_FLASH_TOKENS = 150,000` — total flash model tokens per task
   - `MAX_FLAGSHIP_TOKENS = 20,000` — total flagship tokens per task
   - `MAX_TREE_NODES = 200` — max search tree nodes
   - `MAX_WALL_SECONDS = 600` — wall-clock timeout

4. **Per-task cost formula**:
   ```
   $ = flash_in × FLASH_IN_RATE + flash_out × FLASH_OUT_RATE
     + flagship_in × F_IN_RATE + flagship_out × F_OUT_RATE
   ```

5. **Why predictable**: The budget governor raises `BudgetExhausted` before any call that would exceed the cap. No silent overspend. Every API call is logged to SQLite within 1 second.

The $/solved metric answers: *"How much does it cost to solve one task?"* — making MCTS vs ReAct comparison meaningful on both quality and cost axes.

---

## How to Extend

### New Environment

Implement `infertsa.envs.base.Environment`:

```python
class MyEnv(Environment):
    def tools(self) -> list: ...        # Available tool schemas
    def apply(self, action) -> "MyEnv": ...  # Immutable state transition
    def reward(self, state) -> float: ...    # 0..1 task progress
    def done(self, state) -> bool: ...       # Terminal check
    def clone(self) -> "MyEnv": ...          # Deep copy
    def state_hash(self) -> str: ...         # For cycle detection
    def render(self) -> str: ...             # LLM context view
```

### New Value Function

Add a simulation strategy in `infertsa/mcts/simulation.py` and register it via `config.SIM_MODE`.

### New Tool

1. Add the JSON schema in `infertsa/tools/schema.py`
2. Implement the handler in `infertsa/tools/fs.py` (or a new file)
3. Wire it into your Environment's `tools()` and action dispatch

---

## Project Structure

```
infertsa/
  config.py              # pydantic-settings, all env vars
  cli.py                 # typer CLI entrypoint
  llm/
    client.py            # Async OpenAI client, expand/finalize/critique
    budget.py            # TokenBudget, Ledger, BudgetExhausted
    router.py            # Flash vs flagship routing
  mcts/
    node.py              # SearchNode dataclass
    tree.py              # SearchTree with transposition table
    selection.py         # UCB1 + progressive widening + cycle guard
    expansion.py         # Flash-tier parallel expansion
    simulation.py        # Self-critique / rollout value estimation
    backprop.py          # Discounted reward propagation
    search.py            # Main MCTS loop (the heart)
  sandbox/
    docker_runner.py     # Docker runner with security hardening
    workspace.py         # Workspace lifecycle management
  envs/
    base.py              # Environment ABC
    toy.py               # Smoke-test environment
    coding.py            # SWE-bench coding environment
    tasks.py             # SWE-bench Lite loader
  tools/
    schema.py            # Action model, tool JSON schemas
    fs.py                # File system tools (read, edit, list, grep)
    test.py              # Pytest sandbox runner
  baselines/
    react.py             # Plain ReAct baseline
  storage/
    db.py                # SQLite persistence
    log.py               # JSONL event logger
  viz/
    tree.py              # PyVis interactive HTML export
    live.py              # Rich live terminal panel
  eval/
    runner.py            # Parallel task evaluation
    metrics.py           # Solved/tokens/dollars metrics
    report.py            # Markdown + CSV report
```

---

## Known Limitations / Non-Goals

- **No fine-tuning or training** — this is an inference-time technique
- **No web UI** — CLI + HTML tree export only
- **No multi-agent orchestration** — single MCTS tree, no swarms
- **No LangChain/LlamaIndex** — deliberately avoided; search loop is explicit
- **No production infra** — no k8s, no queues, no CD pipeline
- **Docker required for SWE-bench** — sandbox isolation needs Docker daemon; ToyEnv works without Docker
- **Windows note** — Docker sandbox falls back to local subprocess on systems without Docker

---

## License

MIT

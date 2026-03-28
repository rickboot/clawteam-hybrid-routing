# AiDaptiv Demo — AI Hedge Fund

A 7-agent autonomous AI team that analyzes stocks and produces buy/sell/hold decisions. Built to demonstrate how **Phison AiDaptiv** (NVMe-backed KV cache) enables large local LLMs to run multi-agent workflows that would otherwise require cloud AI.

See [HOW_IT_WORKS.md](HOW_IT_WORKS.md) for full architecture details.

---

## Prerequisites

- [ClawTeam](https://github.com/HKUDS/ClawTeam) installed (`pip install clawteam`)
- Python 3.14 (Homebrew): `/opt/homebrew/opt/python@3.14/bin/python3.14`
- OpenAI API key in `env.sh`

---

## Running the Demo

### Step 1 — Load environment variables

```bash
source env.sh
```

Sets `OPENAI_API_KEY` and other env vars used by `clawrunner.py`. Must be run in any terminal that will execute clawteam commands.

---

### Step 2 — Launch the agent team

```bash
clawteam launch hedge-fund \
  --goal "Analyze NVDA — provide a buy/sell/hold decision with reasoning" \
  --team-name hf5 \
  --profile openai \
  --backend subprocess
```

- **`hedge-fund`** — built-in ClawTeam template that defines 7 agents (portfolio-manager, buffett-analyst, growth-analyst, technical-analyst, fundamentals-analyst, sentiment-analyst, risk-manager) and their tasks
- **`--goal`** — the investment question passed to all agents as context
- **`--team-name hf5`** — unique name for this run; used to scope task/inbox state and log files
- **`--profile openai`** — selects the `openai` profile from `~/.clawteam/config.json`, which points to `clawrunner.py` and injects `OPENAI_API_KEY`
- **`--backend subprocess`** — spawns each agent as an independent subprocess (fire-and-forget); the alternative is `tmux` which opens visible terminal panes

Each agent subprocess runs `clawrunner.py`, which loops: call the model → execute tool calls (`clawteam` CLI commands) → feed results back → repeat until the task is complete.

---

### Step 3 — Watch task progress

```bash
while true; do clawteam task list hf5; sleep 3; done
```

Polls the task ledger every 3 seconds. Tasks move from `pending → in_progress → completed` as agents work. Expect 5–15 minutes for all 7 tasks to complete with gpt-4o-mini.

---

### Step 4 — Open the live dashboard

```bash
/opt/homebrew/opt/python@3.14/bin/python3.14 /Users/rickallen/code/openclaw-aidaptiv/board_server.py
```

Then open [http://localhost:8080](http://localhost:8080).

This runs a custom board server (extends ClawTeam's built-in board) that adds a **Model Config** button in the nav — letting you assign different models to different agents without editing config files. The standard `clawteam board serve --port 8080` also works but lacks the config UI.

---

### Step 5 — Tail agent logs

ClawTeam discards subprocess stdout, so `clawrunner.py` writes its own logs:

```bash
# Single agent
tail -f /tmp/clawrunner-hf5-buffett-analyst.log

# All agents at once
tail -f /tmp/clawrunner-hf5-*.log
```

Each log shows the model's turn-by-turn reasoning, tool calls made, and bash output returned. Useful for debugging stalled agents.

---

## Switching to a Local Model (AiDaptiv)

```bash
export CLAWRUNNER_BASE_URL=http://localhost:11434/v1
export CLAWRUNNER_MODEL=qwen2.5:14b   # or any Ollama model with tool-call support

clawteam launch hedge-fund \
  --goal "Analyze NVDA — provide a buy/sell/hold decision with reasoning" \
  --team-name hf-local \
  --profile openai \
  --backend subprocess
```

`clawrunner.py` speaks standard OpenAI protocol, so pointing it at Ollama requires only these two env vars — no code changes. With AiDaptiv, Ollama offloads KV cache to NVMe, allowing larger models (32B+) to run within 16GB unified memory.

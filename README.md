# AiDaptiv Demo — AI Hedge Fund

A 7-agent autonomous AI team that analyzes stocks and produces buy/sell/hold decisions. Built to demonstrate how **Phison AiDaptiv** (NVMe-backed KV cache) enables large local LLMs to run multi-agent workflows that would otherwise require cloud AI.

See [HOW_IT_WORKS.md](HOW_IT_WORKS.md) for full architecture details.

---

## Prerequisites

- [ClawTeam](https://github.com/HKUDS/ClawTeam) installed (`pip install clawteam`)
- Python 3.14 (Homebrew): `/opt/homebrew/opt/python@3.14/bin/python3.14`
- OpenAI API key in `env.sh`

---

## Setup — Run Once

### 1. Load environment variables

```bash
source env.sh
```

Sets `OPENAI_API_KEY` and other env vars. Must be run before starting the board server or launching teams.

### 2. Start the board server

```bash
/opt/homebrew/opt/python@3.14/bin/python3.14 /Users/rickallen/code/openclaw-aidaptiv/board_server.py &
```

Then open [http://localhost:8080](http://localhost:8080).

Keep this running in the background — it stays up across multiple analysis runs. You only need to start it once per session.

---

## Running an Analysis

Click **▶ New Analysis** in the board nav, pick a stock, and hit Launch. The board updates live as agents complete their tasks.

That's it. No CLI needed after setup.

---

## What's Happening

Each analysis spawns 7 parallel agents:

| Agent | Role |
|---|---|
| portfolio-manager | Coordinates team, makes final investment decision |
| buffett-analyst | Value investing — moat, DCF, intrinsic value |
| growth-analyst | Revenue growth, TAM, disruption potential |
| technical-analyst | RSI, MACD, moving averages |
| fundamentals-analyst | P/E, EPS, balance sheet health |
| sentiment-analyst | News tone, insider sentiment |
| risk-manager | Consolidates all signals, assesses portfolio risk |

Each agent runs `clawrunner.py` — a loop that calls gpt-4o-mini, executes `clawteam` CLI commands, and repeats until the task is done. Agents communicate by sending signals to each other's inboxes.

---

## Debugging

Logs are written to `/tmp/` (subprocess stdout is discarded by ClawTeam):

```bash
# Watch a specific agent
tail -f /tmp/clawrunner-<team>-risk-manager.log

# Watch all agents for a run
tail -f /tmp/clawrunner-<team>-*.log
```

---

## Switching to a Local Model (AiDaptiv)

`clawrunner.py` speaks standard OpenAI protocol. Pointing it at Ollama requires only two env vars — no code changes:

```bash
export CLAWRUNNER_BASE_URL=http://localhost:11434/v1
export CLAWRUNNER_MODEL=qwen2.5:14b
```

With AiDaptiv, Ollama offloads KV cache to NVMe, allowing 32B+ models to run within 16GB unified memory — matching the quality of cloud models locally.
# teamclaw-hybrid
# teamclaw-hybrid
# teamclaw-hybrid
# teamclaw-hybrid

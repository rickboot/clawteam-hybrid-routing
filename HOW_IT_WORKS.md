# AiDaptiv Demo — AI Hedge Fund Multi-Agent System

## What This Is

A 7-agent autonomous AI team that performs investment analysis on NVDA, MSFT, and AAPL — producing buy/sell/hold signals with reasoning. Each agent runs independently, coordinates via message inboxes, and produces structured outputs that flow to a risk-manager for consolidation.

The demo was built to show how **Phison AiDaptiv** (NVMe-backed KV cache extension) enables larger local LLMs to run autonomous multi-agent workflows that would otherwise require cloud AI.

---

## Tools Used

### ClawTeam (HKUDS/ClawTeam)
The multi-agent coordination framework. ClawTeam handles everything except inference:

- **Team management** — `clawteam launch hedge-fund` creates the 7-agent team from a template
- **Task store** — file-based task ledger with `pending → in_progress → completed` states
- **Inbox messaging** — agents communicate asynchronously via `clawteam inbox send/receive`
- **Spawn backends** — `subprocess` (used here) or `tmux` for launching agent processes
- **Dashboard** — `clawteam board serve --port 8080` for a live web view

ClawTeam is **model-agnostic**: it coordinates agents but does not do inference. It spawns agent processes and passes tasks/prompts as CLI arguments.

### openclaw (Phison AI Gateway)
OpenClaw is Phison's standalone AI gateway and agent platform — a separate product from AiDaptiv. It runs as a launchd service on port 18789 and provides its own agent runtime, channel integrations (Telegram, Discord, WhatsApp), and a web control UI.

**openclaw is not used in this demo.** It was stopped during development to free port 18789 for the ClawTeam board server.

openclaw's `agent` command (`openclaw agent --session-id X --message "..."`) sends a single message to the gateway and returns one response. It is not designed to be an autonomous multi-turn subprocess agent runner — which is what ClawTeam's subprocess backend needs. ClawTeam agents must complete a full workflow (inbox check → task update → tool calls → send results → mark complete) across many turns. A one-shot command cannot do this.

The intended AiDaptiv demo uses `clawrunner.py` talking directly to Ollama, not through openclaw.

### LiteLLM (early stage — now replaced)
Initially used to bridge the protocol gap between Claude Code (Anthropic `/v1/messages` format) and Ollama (OpenAI `/v1/chat/completions` format). A proxy was configured on port 4000 routing `qwen2.5:7b` and `qwen2.5:14b` to Ollama.

This was superseded by `clawrunner.py`, which speaks OpenAI protocol directly.

### Ollama (local model serving)
Serves local LLMs via REST API on port 11434. Models pulled:
- `qwen2.5:7b` — used in LiteLLM era
- `qwen2.5:14b` — used in LiteLLM era
- `gpt-oss` (OpenAI open-weight, 20.9B MXFP4, ~13GB) — tested but too RAM-heavy on 16GB

---

## Architecture

```
clawteam launch hedge-fund --profile openai --backend subprocess
         │
         ├── spawns 7 subprocess agents (fire-and-forget Popen)
         │   each gets: CLAWTEAM_AGENT_NAME, CLAWTEAM_TEAM_NAME, OPENAI_API_KEY, task prompt
         │
         └── agents run clawrunner.py -p "Your task is..."
                  │
                  ├── system prompt: role, team, ClawTeam CLI reference
                  ├── tool: run_bash (one tool, executes shell commands)
                  └── loop (up to 20 turns):
                       model → tool calls → bash execution → model → ...
                            uses: clawteam inbox receive/send, clawteam task update
```

**Agent roster (hedge-fund template):**

| Agent | Role |
|---|---|
| portfolio-manager | Coordinates team, routes tasks, collects results |
| buffett-analyst | Value investing — moat, DCF, intrinsic value |
| growth-analyst | Growth metrics — TAM, revenue CAGR, expansion |
| technical-analyst | Price action, RSI, MACD, moving averages |
| fundamentals-analyst | P/E, EPS, balance sheet health |
| sentiment-analyst | News tone, insider trading signals |
| risk-manager | Consolidates all signals, assesses portfolio risk |

**Message flow:**

```
buffett-analyst ──┐
growth-analyst  ──┤  SIGNAL: bullish | CONFIDENCE: 85 | REASONING: ...
technical-analyst ┤──→  risk-manager inbox
fundamentals-analyst┤
sentiment-analyst ──┘

risk-manager → consolidated risk report → portfolio-manager
```

---

## clawrunner.py — Custom Agent Runner

**File:** `clawrunner.py`

ClawTeam's default runner is the `claude` CLI, which requires Anthropic authentication and speaks Anthropic protocol. We built `clawrunner.py` as a drop-in replacement that:

1. Speaks **OpenAI protocol** (`/v1/chat/completions`) directly to any compatible endpoint
2. Exposes a single tool: `run_bash` — the agent uses it to call `clawteam` CLI commands
3. Runs a **multi-turn loop** — model responds → tool calls execute → results feed back → repeat
4. Handles ClawTeam's `-p "prompt"` argument convention
5. Writes a debug log to `/tmp/clawrunner-{team}-{agent}.log` (subprocess stdout is DEVNULL)

**Key env vars:**

| Var | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | — | Required for OpenAI |
| `CLAWRUNNER_BASE_URL` | `https://api.openai.com/v1` | Swap to Ollama: `http://localhost:11434/v1` |
| `CLAWRUNNER_MODEL` | `gpt-4o-mini` | Any OpenAI-compatible model name |
| `CLAWRUNNER_TURNS` | `20` | Max conversation turns before exit |
| `CLAWRUNNER_VERBOSE` | `0` | Set to `1` for turn-by-turn bash logging |

**Model used:** `gpt-4o-mini` (via OpenAI API). Fast, cheap, follows structured tool-call protocol reliably.

---

## Modifications to ClawTeam

ClawTeam was used **unmodified**. All adaptations were made externally:

### 1. clawrunner.py replaces the `claude` CLI
ClawTeam spawns whatever executable is in the profile's `agent` field. We set:
```json
"agent": "/Users/rickallen/code/openclaw-aidaptiv/clawrunner.py"
```
The script is `chmod +x` with a `#!/usr/bin/env python3` shebang so ClawTeam's `validate_spawn_command` accepts it as a single executable path.

### 2. ClawTeam profile in `~/.clawteam/config.json`
Added an `openai` profile that passes `OPENAI_API_KEY` and `CLAWRUNNER_MODEL` into the subprocess environment (ClawTeam rebuilds env from scratch when spawning):
```json
"openai": {
  "agent": "/path/to/clawrunner.py",
  "model": "gpt-4o-mini",
  "env": {
    "OPENAI_API_KEY": "...",
    "CLAWRUNNER_MODEL": "gpt-4o-mini"
  }
}
```

### 3. data_dir set to absolute path
ClawTeam's `get_data_dir()` uses `Path(custom)` without expanding `~`. Setting `data_dir` to `"~/.clawteam"` creates a literal directory at `~/code/openclaw-aidaptiv/~/.clawteam`. The config uses the full absolute path to avoid this.

### 4. -p flag handling in clawrunner entry point
ClawTeam's subprocess adapter passes task prompts as `-p "task text"` for unknown agent commands (the `else` branch in `adapters.py`). The entry point strips the flag:
```python
if args[0] == "-p" and len(args) > 1:
    prompt = " ".join(args[1:])
```

---

## Why This Matters for AiDaptiv

The demo has two modes, controlled by two env vars in `clawrunner.py`:

| Mode | `CLAWRUNNER_BASE_URL` | `CLAWRUNNER_MODEL` | Result |
|---|---|---|---|
| Cloud (baseline) | `https://api.openai.com/v1` | `gpt-4o-mini` | Works perfectly |
| Local (AiDaptiv target) | `http://localhost:11434/v1` | `qwen2.5:32b` | Requires AiDaptiv |

**What we tested on 16GB unified memory Mac:**

- `qwen2.5:14b` (8.5GB) — fits in RAM, but **fails to follow structured tool-call protocol**. Describes what it would do instead of calling `run_bash`. Agents stall.
- `gpt-oss` 20.9B MXFP4 (13GB) — follows tool calls, but consumes 81% of RAM. macOS starves other processes. Inference is ~2 min/turn. Seven concurrent agents = impractical.
- `qwen2.5:32b` Q4_K_M (19GB) — **does not fit** on 16GB at all. This is the capability threshold that matters: 32B+ models reliably follow tool-call protocol; smaller ones don't.

**The AiDaptiv gap:** A 32B+ model running locally would coordinate autonomously the way gpt-4o-mini does here — but privately, without cloud API costs or data leaving the machine. AiDaptiv's NVMe KV cache extension offloads KV cache from unified memory to SSD, enabling the 32B model to run on hardware that would otherwise be insufficient.

This demo establishes the baseline: the multi-agent workflow is proven end-to-end with a cloud model. The only remaining constraint is fitting the capable local model in RAM — which is exactly what AiDaptiv solves.

---

## Running It

```bash
# Prerequisites: ClawTeam installed, Ollama running (optional for local mode)
source env.sh

# Launch with OpenAI (gpt-4o-mini)
clawteam launch hedge-fund \
  --goal "Analyze NVDA, MSFT, and AAPL — provide buy/sell/hold decisions" \
  --team-name hf4 \
  --profile openai \
  --backend subprocess

# Watch task progression
clawteam task list hf4

# View agent logs (subprocess stdout goes to DEVNULL, logs written here)
cat /tmp/clawrunner-hf4-buffett-analyst.log

# Live dashboard
clawteam board serve --port 8080
# open http://localhost:8080
```

To switch to a local model (Ollama must be running with a model that supports tool calls):
```bash
export CLAWRUNNER_BASE_URL=http://localhost:11434/v1
export CLAWRUNNER_MODEL=qwen2.5:32b   # or whatever model is loaded
# unset OPENAI_API_KEY if not needed
clawteam launch hedge-fund \
  --goal "Analyze NVDA, MSFT, and AAPL — provide buy/sell/hold decisions" \
  --team-name hf-local \
  --profile openai \
  --backend subprocess
```

On hardware with AiDaptiv, Ollama offloads KV cache to NVMe, allowing the 32B model to run within 16GB unified memory at full quality.

#!/usr/bin/env python3
"""
clawrunner — ClawTeam-compatible agent runner for OpenAI or local Ollama models.

Replaces `claude` CLI as the agent runner in ClawTeam. Speaks OpenAI protocol,
executes bash tool calls autonomously, and maintains a multi-turn conversation
loop until the agent signals it is done.

Usage (ClawTeam spawns this):
    clawrunner "Your task prompt here"

Environment variables:
    OPENAI_API_KEY      Required for OpenAI backend
    CLAWRUNNER_BASE_URL API base URL (default: https://api.openai.com/v1)
                        For Ollama: http://localhost:11434/v1
    CLAWRUNNER_MODEL    Model to use (default: gpt-4o-mini)
    CLAWRUNNER_TURNS    Max conversation turns (default: 20)
    CLAWRUNNER_VERBOSE  Set to 1 for debug output

Direct usage:
    python3 clawrunner.py "Analyze NVDA and send signal to risk-manager"
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import urllib.error
import urllib.request
from typing import Any

# ── Config ────────────────────────────────────────────────────────────────────

def _load_agent_model_config() -> dict:
    """Read agent-models.json from the same directory as this script, if present."""
    cfg_path = os.path.join(os.path.dirname(__file__), "agent-models.json")
    try:
        with open(cfg_path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

_agent_cfg = _load_agent_model_config().get(
    os.environ.get("CLAWTEAM_AGENT_NAME", ""), {}
)

BASE_URL  = _agent_cfg.get("base_url") or os.environ.get("CLAWRUNNER_BASE_URL", "https://api.openai.com/v1")
BASE_URL  = BASE_URL.rstrip("/")
MODEL     = _agent_cfg.get("model") or os.environ.get("CLAWRUNNER_MODEL", "gpt-4o-mini")
API_KEY   = os.environ.get("OPENAI_API_KEY", "")
MAX_TURNS = int(os.environ.get("CLAWRUNNER_TURNS", "20"))
VERBOSE   = os.environ.get("CLAWRUNNER_VERBOSE", "0") == "1"

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
You are an autonomous agent in a multi-agent AI system coordinated by ClawTeam.
You have one tool: run_bash — use it to execute shell commands.

ClawTeam CLI reference (use these exact commands):
  Check your tasks:    clawteam task list {team} --owner {agent}
  Update task status:  clawteam task update {team} {task-id} --status in_progress
  Complete a task:     clawteam task update {team} {task-id} --status completed
  Read your inbox:     clawteam inbox receive {team}
  Send a message:      clawteam inbox send {team} {recipient} "message"
  Team board:          clawteam board show {team}

Workflow rules:
1. Always start by reading your inbox: clawteam inbox receive $CLAWTEAM_TEAM_NAME
2. Check your assigned tasks: clawteam task list $CLAWTEAM_TEAM_NAME --owner $CLAWTEAM_AGENT_NAME
3. Mark tasks in_progress before starting work
4. When your analysis is complete, send your result via inbox to the appropriate recipient
5. Mark tasks completed when done
6. Stop when all your tasks are completed and results sent

You are agent: """ + os.environ.get("CLAWTEAM_AGENT_NAME", "agent") + """
Your team: """ + os.environ.get("CLAWTEAM_TEAM_NAME", "team") + """
Your role: """ + os.environ.get("CLAWTEAM_AGENT_TYPE", "general-purpose") + """

Use run_bash for every ClawTeam command. Do not describe what you will do — just do it.
When you have nothing left to do, say exactly: DONE
""").strip()

# ── Tool definition ───────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Execute a bash command and return its output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute.",
                    }
                },
                "required": ["command"],
            },
        },
    }
]

# ── Helpers ───────────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    if VERBOSE:
        print(f"[clawrunner] {msg}", file=sys.stderr)


def run_bash(command: str) -> str:
    """Execute a bash command, return combined stdout+stderr (truncated)."""
    log(f"$ {command}")
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, "PATH": os.environ.get("PATH", "") + ":/opt/homebrew/bin:/usr/local/bin"},
        )
        output = (result.stdout + result.stderr).strip()
        if len(output) > 4000:
            output = output[:4000] + "\n[output truncated]"
        log(f"→ {output[:200]}")
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return "ERROR: command timed out after 60s"
    except Exception as e:
        return f"ERROR: {e}"


def openai_chat(messages: list[dict]) -> dict[str, Any]:
    """Send a chat request via OpenAI protocol and return a normalized message dict."""
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": TOOLS,
    }
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"

    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read())
            return data["choices"][0]["message"]
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        print(f"ERROR: API returned {e.code}: {body}", file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as e:
        print(f"ERROR: Cannot reach {BASE_URL}: {e}", file=sys.stderr)
        sys.exit(1)


def handle_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """Execute tool calls and return tool result messages."""
    results = []
    for tc in tool_calls:
        fn = tc["function"]
        name = fn["name"]
        raw_args = fn.get("arguments", {})
        # OpenAI returns arguments as a JSON string; parse it
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}
        else:
            args = raw_args
        call_id = tc.get("id", "call_0")

        if name == "run_bash":
            output = run_bash(args.get("command", ""))
        else:
            output = f"ERROR: unknown tool '{name}'"

        results.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": output,
        })
    return results


# ── Debug helpers ─────────────────────────────────────────────────────────────

class _DualWriter:
    """Write to two streams simultaneously (real stdout + log file)."""
    def __init__(self, primary, secondary):
        self._primary = primary
        self._secondary = secondary
    def write(self, data):
        try: self._primary.write(data)
        except Exception: pass
        try: self._secondary.write(data)
        except Exception: pass
    def flush(self):
        try: self._primary.flush()
        except Exception: pass
        try: self._secondary.flush()
        except Exception: pass
    def __getattr__(self, name):
        return getattr(self._primary, name)


# ── Main agent loop ───────────────────────────────────────────────────────────

def run(initial_prompt: str) -> None:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": initial_prompt},
    ]

    agent_name = os.environ.get('CLAWTEAM_AGENT_NAME', 'agent')
    team_name  = os.environ.get('CLAWTEAM_TEAM_NAME', 'team')

    # Write a log file so we can debug subprocess runs (stdout goes to DEVNULL)
    log_path = f"/tmp/clawrunner-{team_name}-{agent_name}.log"
    _log_fh = open(log_path, "w")
    import sys as _sys
    _sys.stdout = _DualWriter(_sys.stdout, _log_fh)
    _sys.stderr = _DualWriter(_sys.stderr, _log_fh)

    print(f"[clawrunner] agent={agent_name} team={team_name} model={MODEL} "
          f"key={'set' if API_KEY else 'MISSING'}", flush=True)

    for turn in range(MAX_TURNS):
        log(f"turn {turn + 1}/{MAX_TURNS}")
        msg = openai_chat(messages)
        messages.append(msg)

        content  = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []

        # Print any text the model produced
        if content:
            print(content, flush=True)

        # Check for done signal
        if "DONE" in content.upper() and not tool_calls:
            print("[clawrunner] agent signalled DONE", flush=True)
            break

        # Execute tool calls
        if tool_calls:
            tool_results = handle_tool_calls(tool_calls)
            messages.extend(tool_results)
            continue

        # No tool calls and no DONE — nudge the model
        if not tool_calls and not content.strip():
            messages.append({
                "role": "user",
                "content": "Continue. Use run_bash to take your next action, or say DONE if complete."
            })
            continue

        # Model produced text but no tool call — nudge it to act
        if content and not tool_calls:
            messages.append({
                "role": "user",
                "content": "Use run_bash to execute that. Do not describe — act."
            })

    else:
        print(f"[clawrunner] reached max turns ({MAX_TURNS})", flush=True)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print("Usage: clawrunner.py [-p] \"your task prompt\"", file=sys.stderr)
        sys.exit(1)

    # ClawTeam passes prompt as: -p "task" for unknown commands
    if args[0] == "-p" and len(args) > 1:
        prompt = " ".join(args[1:])
    else:
        prompt = " ".join(args)

    run(prompt)

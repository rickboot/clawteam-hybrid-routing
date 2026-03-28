#!/usr/bin/env python3
"""
clawrunner — ClawTeam-compatible agent runner for local Ollama models.

Replaces `claude` CLI as the agent runner in ClawTeam. Speaks OpenAI protocol
directly to Ollama, executes bash tool calls autonomously, and maintains a
multi-turn conversation loop until the agent signals it is done.

Usage (ClawTeam spawns this):
    clawrunner "Your task prompt here"

Environment variables (set by ClawTeam or env.sh):
    OLLAMA_BASE_URL     Ollama endpoint (default: http://localhost:11434)
    CLAWRUNNER_MODEL    Model to use (default: gpt-oss)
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

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
MODEL           = os.environ.get("CLAWRUNNER_MODEL", "gpt-oss")
MAX_TURNS       = int(os.environ.get("CLAWRUNNER_TURNS", "20"))
VERBOSE         = os.environ.get("CLAWRUNNER_VERBOSE", "0") == "1"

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


def ollama_chat(messages: list[dict]) -> dict[str, Any]:
    """Send a chat request to Ollama and return the response message."""
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": TOOLS,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read())["message"]
    except urllib.error.URLError as e:
        print(f"ERROR: Cannot reach Ollama at {OLLAMA_BASE_URL}: {e}", file=sys.stderr)
        sys.exit(1)


def handle_tool_calls(tool_calls: list[dict]) -> list[dict]:
    """Execute tool calls and return tool result messages."""
    results = []
    for tc in tool_calls:
        fn = tc["function"]
        name = fn["name"]
        args = fn.get("arguments", {})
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


# ── Main agent loop ───────────────────────────────────────────────────────────

def run(initial_prompt: str) -> None:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": initial_prompt},
    ]

    print(f"[clawrunner] agent={os.environ.get('CLAWTEAM_AGENT_NAME', 'agent')} "
          f"team={os.environ.get('CLAWTEAM_TEAM_NAME', 'team')} "
          f"model={MODEL}", flush=True)

    for turn in range(MAX_TURNS):
        log(f"turn {turn + 1}/{MAX_TURNS}")
        msg = ollama_chat(messages)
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

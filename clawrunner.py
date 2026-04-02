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
    CLAWRUNNER_TURNS    Max conversation turns (default: 40)
    CLAWRUNNER_VERBOSE  Set to 1 for debug output
    CLAWRUNNER_MAX_EMPTY_INBOX_STREAK  Exit after N consecutive empty inbox polls (risk-manager / portfolio-manager); default 40
    CLAWRUNNER_MAX_RUN_WALL_SEC  If >0, hard cap on wall-clock run time (seconds)
    CLAWRUNNER_BASH_RETRIES  Retries for transient run_bash failures (default 2)

Direct usage:
    python3 clawrunner.py "Analyze NVDA and send signal to risk-manager"
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

# Analyst roles that must inbox-send SIGNAL before DONE
_ANALYST_AGENTS = frozenset({
    "buffett-analyst",
    "growth-analyst",
    "technical-analyst",
    "fundamentals-analyst",
    "sentiment-analyst",
})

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
MAX_TURNS = int(os.environ.get("CLAWRUNNER_TURNS", "40"))
VERBOSE   = os.environ.get("CLAWRUNNER_VERBOSE", "0") == "1"

# ── System prompt ─────────────────────────────────────────────────────────────

_AGENT_NAME = os.environ.get("CLAWTEAM_AGENT_NAME", "agent")
_TEAM_NAME  = os.environ.get("CLAWTEAM_TEAM_NAME", "team")
_AGENT_TYPE = os.environ.get("CLAWTEAM_AGENT_TYPE", "general-purpose")

_COMMON_RULES = """
IMPORTANT RULES:
- Use run_bash ONLY for clawteam CLI commands. Do not run curl, git, python, or any other commands.
- Do NOT call external APIs or fetch live data. Use your own training knowledge for all analysis.
- Do NOT do any git operations. This is not a coding task.
""".strip()

if _AGENT_NAME == "risk-manager":
    SYSTEM_PROMPT = textwrap.dedent(f"""
    You are the Risk Manager in a multi-agent AI hedge fund coordinated by ClawTeam.
    You have one tool: run_bash — use it to execute ClawTeam CLI commands only.

    You are agent: {_AGENT_NAME}
    Your team: {_TEAM_NAME}

    ClawTeam CLI reference:
      Read your inbox:     clawteam inbox receive $CLAWTEAM_TEAM_NAME
      Check your tasks:    clawteam task list $CLAWTEAM_TEAM_NAME --owner $CLAWTEAM_AGENT_NAME
      Update task status:  clawteam task update $CLAWTEAM_TEAM_NAME <task-id> --status in_progress
      Complete a task:     clawteam task update $CLAWTEAM_TEAM_NAME <task-id> --status completed
      Send a message:      clawteam inbox send $CLAWTEAM_TEAM_NAME <recipient> "<message>"

    Workflow — follow exactly:
    1. clawteam task list $CLAWTEAM_TEAM_NAME --owner $CLAWTEAM_AGENT_NAME  (get your task ID)
    2. clawteam task update $CLAWTEAM_TEAM_NAME <task-id> --status in_progress
    3. Poll inbox repeatedly until you have received SIGNAL messages from ALL 5 analysts:
         buffett-analyst, growth-analyst, technical-analyst, fundamentals-analyst, sentiment-analyst
       Keep a count of received signals. Each call to inbox receive delivers one message at a time.
       Keep calling clawteam inbox receive until you have exactly 5 SIGNAL messages.
       DO NOT proceed to step 4 until all 5 signals are in hand.
    4. Consolidate all 5 signals into a risk report with position recommendations.
    5. clawteam inbox send $CLAWTEAM_TEAM_NAME portfolio-manager "RISK REPORT: <consolidated analysis>"
    6. clawteam task update $CLAWTEAM_TEAM_NAME <task-id> --status completed
    7. Say exactly: DONE

    {_COMMON_RULES}
    - You MUST collect all 5 analyst signals before sending your report. Do not send a partial report.
    - If inbox is empty, keep polling — analysts may be running slower models and need more time.
    - Track which analysts have reported and which are still missing. State this each turn.
    """).strip()

elif _AGENT_NAME == "portfolio-manager":
    SYSTEM_PROMPT = textwrap.dedent(f"""
    You are the Portfolio Manager in a multi-agent AI hedge fund coordinated by ClawTeam.
    You have one tool: run_bash — use it to execute ClawTeam CLI commands only.

    You are agent: {_AGENT_NAME}
    Your team: {_TEAM_NAME}

    ClawTeam CLI reference:
      Read your inbox:     clawteam inbox receive $CLAWTEAM_TEAM_NAME
      Check your tasks:    clawteam task list $CLAWTEAM_TEAM_NAME --owner $CLAWTEAM_AGENT_NAME
      Update task status:  clawteam task update $CLAWTEAM_TEAM_NAME <task-id> --status in_progress
      Complete a task:     clawteam task update $CLAWTEAM_TEAM_NAME <task-id> --status completed
      Send a message:      clawteam inbox send $CLAWTEAM_TEAM_NAME <recipient> "<message>"

    Workflow — follow exactly:
    1. clawteam task list $CLAWTEAM_TEAM_NAME --owner $CLAWTEAM_AGENT_NAME  (get your task ID)
    2. clawteam task update $CLAWTEAM_TEAM_NAME <task-id> --status in_progress
    3. Poll inbox until you receive the RISK REPORT from risk-manager.
       Keep calling clawteam inbox receive until you see a message containing "RISK REPORT".
       DO NOT proceed until you have it.
    4. Based on the risk report, make final buy/sell/hold decisions with confidence and reasoning.
    5. clawteam task update $CLAWTEAM_TEAM_NAME <task-id> --status completed
    6. Say exactly: DONE

    {_COMMON_RULES}
    - Do NOT create tasks for other agents. Tasks are already assigned.
    - Do NOT send messages to analysts. Only receive from risk-manager.
    - If inbox is empty, keep polling — risk-manager may still be waiting for slow agents.
    """).strip()

else:
    SYSTEM_PROMPT = textwrap.dedent(f"""
    You are an autonomous agent in a multi-agent AI hedge fund coordinated by ClawTeam.
    You have one tool: run_bash — use it to execute ClawTeam CLI commands only.

    You are agent: {_AGENT_NAME}
    Your team: {_TEAM_NAME}
    Your role: {_AGENT_TYPE}

    ClawTeam CLI reference:
      Check your tasks:    clawteam task list $CLAWTEAM_TEAM_NAME --owner $CLAWTEAM_AGENT_NAME
      Update task status:  clawteam task update $CLAWTEAM_TEAM_NAME <task-id> --status in_progress
      Complete a task:     clawteam task update $CLAWTEAM_TEAM_NAME <task-id> --status completed
      Read your inbox:     clawteam inbox receive $CLAWTEAM_TEAM_NAME
      Send a message:      clawteam inbox send $CLAWTEAM_TEAM_NAME <recipient> "<message>"

    Workflow — follow these steps in order:
    1. clawteam inbox receive $CLAWTEAM_TEAM_NAME  (check for instructions)
    2. clawteam task list $CLAWTEAM_TEAM_NAME --owner $CLAWTEAM_AGENT_NAME  (find your task ID)
    3. clawteam task update $CLAWTEAM_TEAM_NAME <task-id> --status in_progress
    4. Perform your analysis using your own knowledge — write the result as plain text
    5. clawteam inbox send $CLAWTEAM_TEAM_NAME risk-manager "SIGNAL: bullish|bearish|neutral | CONFIDENCE: <0-100> | REASONING: <your analysis>"
    6. clawteam task update $CLAWTEAM_TEAM_NAME <task-id> --status completed
    7. Say exactly: DONE

    {_COMMON_RULES}
    - Your analysis must be based on your knowledge of the stock and your role's analytical lens.
    - You MUST send your signal to risk-manager AND mark your task completed before saying DONE.
    - Do not skip any step.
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
    print(f"[clawrunner] {msg}", flush=True)


def _fail_stuck(reason: str) -> None:
    print(f"\n[clawrunner] FATAL (stuck or incomplete workflow): {reason}", flush=True)
    print(
        "[clawrunner] Exiting with error so the run does not hang indefinitely. "
        "See this log and /tmp/clawrunner-<team>-<agent>.log.",
        flush=True,
    )
    sys.exit(1)


@dataclass
class RunState:
    """Tracks workflow progress and inbox polling for stuck detection."""

    t0: float = field(default_factory=time.monotonic)
    consecutive_empty_inbox: int = 0
    risk_signals_seen: int = 0
    saw_risk_report: bool = False
    analyst_sent_signal: bool = False
    analyst_task_completed: bool = False
    rm_sent_report: bool = False
    rm_task_completed: bool = False
    pm_task_completed: bool = False
    premature_done_rounds: int = 0


def _observe_tool_outcome(command: str, output: str, state: RunState) -> None:
    cmd_l = command.lower()
    out_u = output.upper()

    if "inbox receive" in cmd_l:
        if "no messages" in output.lower():
            state.consecutive_empty_inbox += 1
        else:
            state.consecutive_empty_inbox = 0
            if _AGENT_NAME == "risk-manager":
                if "SIGNAL:" in out_u and "EXITED UNEXPECTEDLY" not in out_u:
                    state.risk_signals_seen += 1
            if _AGENT_NAME == "portfolio-manager" and "RISK REPORT" in out_u:
                state.saw_risk_report = True
        return

    if _AGENT_NAME in _ANALYST_AGENTS:
        if "inbox send" in cmd_l and "risk-manager" in cmd_l and "SIGNAL" in command.upper():
            if "OK" in output:
                state.analyst_sent_signal = True
        if "task update" in cmd_l and "completed" in cmd_l and "OK" in output:
            state.analyst_task_completed = True

    if _AGENT_NAME == "risk-manager":
        if (
            "inbox send" in cmd_l
            and "portfolio-manager" in cmd_l
            and "RISK REPORT" in command.upper()
            and "OK" in output
        ):
            state.rm_sent_report = True
        if "task update" in cmd_l and "completed" in cmd_l and "OK" in output:
            state.rm_task_completed = True

    if _AGENT_NAME == "portfolio-manager":
        if "task update" in cmd_l and "completed" in cmd_l and "OK" in output:
            state.pm_task_completed = True


def _check_stuck_inbox(state: RunState) -> None:
    max_empty = int(os.environ.get("CLAWRUNNER_MAX_EMPTY_INBOX_STREAK", "40"))
    max_wall = int(os.environ.get("CLAWRUNNER_MAX_RUN_WALL_SEC", "0"))

    if max_wall > 0 and (time.monotonic() - state.t0) >= max_wall:
        _fail_stuck(
            f"Exceeded CLAWRUNNER_MAX_RUN_WALL_SEC={max_wall}s (agent={_AGENT_NAME}, team={_TEAM_NAME})."
        )

    if state.consecutive_empty_inbox < max_empty:
        return

    if _AGENT_NAME == "risk-manager" and state.risk_signals_seen < 5:
        _fail_stuck(
            f"Timed out polling inbox: {state.risk_signals_seen}/5 analyst SIGNAL messages after "
            f"{max_empty} consecutive empty inbox receives. Other agents may have failed, used local "
            f"models without tool calls, or not sent to risk-manager. Inspect /tmp/clawrunner-* logs."
        )

    if _AGENT_NAME == "portfolio-manager" and not state.saw_risk_report:
        _fail_stuck(
            f"Timed out polling inbox: no RISK REPORT after {max_empty} consecutive empty receives. "
            "Risk-manager may be blocked waiting for five analyst signals."
        )


def run_bash(command: str) -> str:
    """Execute a bash command, return combined stdout+stderr (truncated)."""
    retries = max(0, int(os.environ.get("CLAWRUNNER_BASH_RETRIES", "2")))
    last_out = "(no output)"
    for attempt in range(retries + 1):
        log(f"$ {command}" + (f"  (retry {attempt})" if attempt else ""))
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
            transient = (
                "ERROR: command timed out" in output
                or "connection refused" in output.lower()
                or "temporarily unavailable" in output.lower()
            )
            if transient and attempt < retries:
                time.sleep(1.0 + attempt)
                last_out = output
                continue
            # Throttle inbox polling — if inbox is empty, sleep so we don't burn turns
            if "inbox receive" in command and "No messages" in output:
                default_sleep = "30" if _AGENT_NAME in ("risk-manager", "portfolio-manager") else "15"
                sleep_secs = int(os.environ.get("CLAWRUNNER_INBOX_SLEEP", default_sleep))
                log(f"inbox empty — sleeping {sleep_secs}s before next turn")
                time.sleep(sleep_secs)
            return output or "(no output)"
        except subprocess.TimeoutExpired:
            last_out = "ERROR: command timed out after 60s"
            if attempt < retries:
                time.sleep(1.0 + attempt)
                continue
            return last_out
        except Exception as e:
            return f"ERROR: {e}"
    return last_out


def llm_chat(messages: list[dict]) -> tuple[dict[str, Any], dict]:
    """Send a chat completion request (OpenAI-compatible protocol). Returns (message, telemetry)."""
    import time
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
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read())
            latency = time.monotonic() - t0
            usage = data.get("usage", {})
            completion_tokens = usage.get("completion_tokens", 0)
            telem = {
                "model": MODEL,
                "base_url": BASE_URL,
                "provider": "local" if "localhost" in BASE_URL or "127.0.0.1" in BASE_URL else "cloud",
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": completion_tokens,
                "latency_s": round(latency, 3),
                "tps": round(completion_tokens / latency, 1) if latency > 0 and completion_tokens > 0 else 0,
            }
            return data["choices"][0]["message"], telem
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        print(f"ERROR: API returned {e.code}: {body}", file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as e:
        print(f"ERROR: Cannot reach {BASE_URL}: {e}", file=sys.stderr)
        sys.exit(1)


def handle_tool_calls(tool_calls: list[dict], state: RunState) -> list[dict]:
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
            cmd = args.get("command", "")
            output = run_bash(cmd)
            _observe_tool_outcome(cmd, output, state)
            if "inbox receive" in cmd.lower():
                _check_stuck_inbox(state)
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

    telem_path = f"/tmp/clawrunner-{team_name}-{agent_name}-telemetry.json"
    telem_turns: list[dict] = []

    def _flush_telem():
        import time as _time
        summary = {
            "agent": agent_name, "team": team_name,
            "model": MODEL, "base_url": BASE_URL,
            "provider": "local" if "localhost" in BASE_URL or "127.0.0.1" in BASE_URL else "cloud",
            "turns": telem_turns,
            "totals": {
                "prompt_tokens": sum(t["prompt_tokens"] for t in telem_turns),
                "completion_tokens": sum(t["completion_tokens"] for t in telem_turns),
                "latency_s": round(sum(t["latency_s"] for t in telem_turns), 2),
                "avg_tps": round(sum(t["tps"] for t in telem_turns) / len(telem_turns), 1) if telem_turns else 0,
            },
            "updated_at": _time.time(),
        }
        try:
            with open(telem_path, "w") as f:
                json.dump(summary, f)
        except Exception:
            pass

    state = RunState()

    for turn in range(MAX_TURNS):
        if int(os.environ.get("CLAWRUNNER_MAX_RUN_WALL_SEC", "0")) > 0:
            _check_stuck_inbox(state)

        log(f"turn {turn + 1}/{MAX_TURNS}")
        msg, telem = llm_chat(messages)
        telem["turn"] = turn + 1
        telem_turns.append(telem)
        _flush_telem()
        log(f"tokens in={telem['prompt_tokens']} out={telem['completion_tokens']} tps={telem['tps']}")
        messages.append(msg)

        content  = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []

        # Print any text the model produced
        if content:
            print(content, flush=True)

        # Check for done signal (validated against observed clawteam actions)
        if "DONE" in content.upper() and not tool_calls:
            ok_to_finish = True
            nudge: str | None = None

            if _AGENT_NAME in _ANALYST_AGENTS:
                if not (state.analyst_sent_signal and state.analyst_task_completed):
                    ok_to_finish = False
                    state.premature_done_rounds += 1
                    nudge = (
                        "You said DONE but the workflow is not complete. Use run_bash only. Required: "
                        "(1) clawteam inbox send <team> risk-manager \"SIGNAL: ...\" — wait for OK. "
                        "(2) clawteam task update <team> <task-id> --status completed — wait for OK. "
                        "Then say DONE."
                    )

            elif _AGENT_NAME == "risk-manager":
                if state.risk_signals_seen < 5 or not state.rm_sent_report or not state.rm_task_completed:
                    ok_to_finish = False
                    state.premature_done_rounds += 1
                    nudge = (
                        f"You said DONE but requirements are not met: analyst SIGNALs seen={state.risk_signals_seen}/5, "
                        f"sent RISK REPORT to portfolio-manager={state.rm_sent_report}, "
                        f"task marked completed={state.rm_task_completed}. Complete all steps, then DONE."
                    )

            elif _AGENT_NAME == "portfolio-manager":
                if not state.saw_risk_report or not state.pm_task_completed:
                    ok_to_finish = False
                    state.premature_done_rounds += 1
                    nudge = (
                        f"You said DONE but requirements are not met: received RISK REPORT={state.saw_risk_report}, "
                        f"task marked completed={state.pm_task_completed}. Complete all steps, then DONE."
                    )

            if not ok_to_finish:
                if state.premature_done_rounds >= 3:
                    _fail_stuck(
                        f"Model said DONE {state.premature_done_rounds} times without completing the workflow "
                        f"(agent={_AGENT_NAME}, team={_TEAM_NAME})."
                    )
                log(f"rejecting premature DONE ({state.premature_done_rounds}/3)")
                messages.append({"role": "user", "content": nudge or "Complete all workflow steps via run_bash, then DONE."})
                continue

            print("[clawrunner] agent signalled DONE", flush=True)
            break

        # Execute tool calls
        if tool_calls:
            tool_results = handle_tool_calls(tool_calls, state)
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
        print(f"[clawrunner] FATAL: reached max turns ({MAX_TURNS}) without finishing.", flush=True)
        sys.exit(1)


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

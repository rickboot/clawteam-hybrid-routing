#!/usr/bin/env python3
"""
board_server.py — ClawTeam board + per-agent model config UI, combined.

Drop-in replacement for `clawteam board serve --port 8080`.
Adds a "Model Config" button to the board header that opens /config.

Usage:
    python3 board_server.py [--port 8080] [--team <name>]
    open http://localhost:8080
"""

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from clawteam.board.collector import BoardCollector
from clawteam.board.server import BoardHandler, TeamSnapshotCache
from http.server import ThreadingHTTPServer

# ── Paths & constants ──────────────────────────────────────────────────────────

HERE        = Path(__file__).parent
CONFIG_FILE = HERE / "agent-models.json"
OLLAMA_URL  = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")

CLOUD_MODELS = [
    {"id": "gpt-4o",        "label": "GPT-4o",         "tier": "cloud-large"},
    {"id": "gpt-4o-mini",   "label": "GPT-4o mini",    "tier": "cloud-small"},
    {"id": "gpt-4-turbo",   "label": "GPT-4 Turbo",    "tier": "cloud-large"},
    {"id": "o1-mini",       "label": "o1-mini",         "tier": "cloud-large"},
    {"id": "o3-mini",       "label": "o3-mini",         "tier": "cloud-large"},
]

AGENTS = [
    {"name": "portfolio-manager",    "role": "Coordinates team, synthesizes final decisions",      "recommended": "large"},
    {"name": "risk-manager",         "role": "Consolidates signals, assesses portfolio risk",      "recommended": "large"},
    {"name": "buffett-analyst",      "role": "Value investing — moat, DCF, intrinsic value",      "recommended": "medium"},
    {"name": "growth-analyst",       "role": "Revenue growth, TAM, expansion metrics",            "recommended": "small"},
    {"name": "fundamentals-analyst", "role": "P/E, EPS, balance sheet health",                    "recommended": "small"},
    {"name": "technical-analyst",    "role": "RSI, MACD, moving averages — rule-based",           "recommended": "small"},
    {"name": "sentiment-analyst",    "role": "News tone, insider sentiment — classification",     "recommended": "small"},
]

DEFAULT_CONFIG = {a["name"]: {
    "model": "gpt-4o-mini",
    "base_url": "https://api.openai.com/v1",
    "provider": "openai",
} for a in AGENTS}

# ── Helpers ────────────────────────────────────────────────────────────────────

def fetch_ollama_models():
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read())
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


def read_config():
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text())
        except Exception:
            pass
    return dict(DEFAULT_CONFIG)


def write_config(cfg):
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))

# ── Config page HTML ───────────────────────────────────────────────────────────

CONFIG_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Model Config — ClawTeam</title>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #050505;
    --surface: rgba(20,20,20,0.8);
    --surface-hover: rgba(35,35,35,0.9);
    --border: rgba(255,255,255,0.08);
    --border-hover: rgba(255,255,255,0.15);
    --text: #ffffff;
    --text-sec: #9ca3af;
    --text-ter: #6b7280;
    --accent: #6366f1;
    --accent-glow: rgba(99,102,241,0.3);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: 'Outfit', sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    padding: 40px 28px;
  }

  .ambient {
    position: fixed; top: 0; left: 0; right: 0; bottom: 0;
    z-index: -1; pointer-events: none; overflow: hidden;
  }
  .orb {
    position: absolute; border-radius: 50%;
    filter: blur(140px); opacity: 0.12;
  }
  .orb1 { width: 600px; height: 600px; top: -200px; left: -100px; background: #6366f1; }
  .orb2 { width: 400px; height: 400px; bottom: -100px; right: -100px; background: #8b5cf6; }

  .back {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 13px; color: var(--text-ter);
    text-decoration: none; margin-bottom: 28px;
    transition: color 0.15s;
  }
  .back:hover { color: var(--text-sec); }

  h1 {
    font-size: 32px; font-weight: 700; letter-spacing: -0.02em;
    margin-bottom: 6px;
  }
  .subtitle {
    font-size: 14px; color: var(--text-sec); margin-bottom: 32px;
  }

  .ollama-pill {
    display: inline-flex; align-items: center; gap: 7px;
    font-size: 12px; color: var(--text-ter);
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 20px; padding: 5px 12px; margin-bottom: 28px;
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; }
  .dot.green { background: #10b981; box-shadow: 0 0 6px #10b981; }
  .dot.red   { background: #ef4444; box-shadow: 0 0 6px #ef4444; }

  table {
    width: 100%; max-width: 900px;
    border-collapse: separate; border-spacing: 0;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px; overflow: hidden;
  }
  thead th {
    padding: 12px 20px; font-size: 11px; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.8px;
    color: var(--text-ter); text-align: left;
    border-bottom: 1px solid var(--border); background: rgba(0,0,0,0.2);
  }
  tbody tr {
    border-bottom: 1px solid var(--border);
    transition: background 0.1s;
  }
  tbody tr:last-child { border-bottom: none; }
  tbody tr:hover { background: var(--surface-hover); }
  td { padding: 14px 20px; vertical-align: middle; }

  .agent-name { font-size: 13px; font-weight: 600; color: #c7d2fe; }
  .agent-role { font-size: 11px; color: var(--text-ter); margin-top: 3px; line-height: 1.4; }

  .badge {
    display: inline-block; font-size: 10px; font-weight: 600;
    padding: 2px 8px; border-radius: 4px; text-transform: uppercase;
    letter-spacing: 0.4px; margin-top: 5px;
  }
  .badge.large  { background: #312e81; color: #a5b4fc; }
  .badge.medium { background: #1e3a5f; color: #7dd3fc; }
  .badge.small  { background: #14532d; color: #86efac; }

  .provider-toggle {
    display: inline-flex; border: 1px solid var(--border);
    border-radius: 7px; overflow: hidden; margin-bottom: 8px;
  }
  .ptab {
    padding: 5px 14px; font-size: 11px; font-weight: 600;
    cursor: pointer; border: none; background: transparent;
    color: var(--text-ter); transition: all 0.12s; letter-spacing: 0.3px;
  }
  .ptab.active-cloud { background: rgba(59,130,246,0.2); color: #93c5fd; }
  .ptab.active-local { background: rgba(16,185,129,0.2); color: #6ee7b7; }
  .ptab:disabled { opacity: 0.35; cursor: not-allowed; }

  select {
    background: rgba(0,0,0,0.4); border: 1px solid var(--border);
    border-radius: 8px; color: var(--text);
    font-family: 'Outfit', sans-serif; font-size: 13px;
    padding: 7px 32px 7px 11px; width: 240px; cursor: pointer;
    outline: none; appearance: none;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%236b7280' stroke-width='2'%3E%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E");
    background-repeat: no-repeat; background-position: right 10px center;
    transition: border-color 0.12s;
  }
  select:focus { border-color: var(--accent); }
  select option { background: #111; }

  .endpoint {
    font-size: 10px; font-family: 'SF Mono', monospace;
    margin-top: 5px; white-space: nowrap;
  }
  .endpoint.cloud { color: #3b82f6; }
  .endpoint.local { color: #10b981; }

  .actions {
    max-width: 900px; margin-top: 24px;
    display: flex; align-items: center; gap: 10px;
  }

  .btn-primary {
    background: var(--accent); color: white;
    border: none; border-radius: 10px;
    padding: 10px 24px; font-size: 13px; font-weight: 600;
    font-family: 'Outfit', sans-serif;
    cursor: pointer; transition: background 0.12s;
    box-shadow: 0 0 20px var(--accent-glow);
  }
  .btn-primary:hover { background: #4f46e5; }

  .btn-secondary {
    background: transparent; color: var(--text-ter);
    border: 1px solid var(--border); border-radius: 10px;
    padding: 10px 18px; font-size: 13px;
    font-family: 'Outfit', sans-serif;
    cursor: pointer; transition: all 0.12s;
  }
  .btn-secondary:hover { border-color: var(--border-hover); color: var(--text-sec); }

  .toast {
    margin-left: auto; font-size: 12px;
    padding: 8px 16px; border-radius: 8px;
    opacity: 0; transition: opacity 0.2s;
  }
  .toast.show { opacity: 1; }
  .toast.ok  { background: rgba(16,185,129,0.15); color: #6ee7b7;
               border: 1px solid rgba(16,185,129,0.3); }
  .toast.err { background: rgba(239,68,68,0.15); color: #fca5a5;
               border: 1px solid rgba(239,68,68,0.3); }
</style>
</head>
<body>
<div class="ambient">
  <div class="orb orb1"></div>
  <div class="orb orb2"></div>
</div>

<a class="back" href="/">← Back to Board</a>

<h1>Model Configuration</h1>
<p class="subtitle">Assign cloud or local models per agent. Saved to <code>agent-models.json</code> — picked up on next team launch.</p>

<div class="ollama-pill">
  <div class="dot" id="odot"></div>
  <span id="otext">Checking Ollama...</span>
</div>

<table>
  <thead>
    <tr>
      <th>Agent</th>
      <th>Provider &amp; Model</th>
    </tr>
  </thead>
  <tbody id="tbody"></tbody>
</table>

<div class="actions">
  <button class="btn-primary" onclick="save()">Save Config</button>
  <button class="btn-secondary" onclick="resetDefaults()">Reset Defaults</button>
  <div class="toast" id="toast"></div>
</div>

<script>
const CLOUD = __CLOUD_MODELS__;
const AGENTS = __AGENTS__;
const DEFAULT_CFG = __DEFAULT_CFG__;
const OLLAMA_BASE = __OLLAMA_BASE__;

let cfg = {};
let localModels = [];
let ollamaOk = false;

async function init() {
  const [mr, cr] = await Promise.all([fetch("/api/models"), fetch("/api/config")]);
  const md = await mr.json();
  const cd = await cr.json();
  localModels = md.local;
  ollamaOk = md.ollama_online;
  cfg = cd;

  document.getElementById("odot").className = "dot " + (ollamaOk ? "green" : "red");
  document.getElementById("otext").textContent = ollamaOk
    ? `Ollama online — ${localModels.length} local model${localModels.length !== 1 ? "s" : ""}`
    : "Ollama offline — local models unavailable";

  render();
}

function render() {
  const tb = document.getElementById("tbody");
  tb.innerHTML = AGENTS.map(a => {
    const ac = cfg[a.name] || DEFAULT_CFG[a.name];
    const p = ac.provider || "openai";
    return `<tr>
      <td>
        <div class="agent-name">${a.name}</div>
        <div class="agent-role">${a.role}</div>
        <span class="badge ${a.recommended}">${a.recommended}</span>
      </td>
      <td>
        <div class="provider-toggle">
          <button class="ptab ${p==='openai'?'active-cloud':''}"
            onclick="setProvider('${a.name}','openai')">Cloud</button>
          <button class="ptab ${p==='ollama'?'active-local':''}"
            onclick="setProvider('${a.name}','ollama')"
            ${!ollamaOk ? 'disabled title="Ollama offline"' : ""}>Local</button>
        </div><br>
        ${renderSelect(a.name, ac, p)}
      </td>
    </tr>`;
  }).join("");
}

function renderSelect(name, ac, p) {
  if (p === "openai") {
    const opts = CLOUD.map(m =>
      `<option value="${m.id}" ${ac.model===m.id?"selected":""}>${m.label}</option>`
    ).join("");
    return `<select onchange="setModel('${name}',this.value)">${opts}</select>
            <div class="endpoint cloud">api.openai.com/v1</div>`;
  }
  const opts = localModels.length
    ? localModels.map(m => `<option value="${m}" ${ac.model===m?"selected":""}>${m}</option>`).join("")
    : `<option disabled>No local models</option>`;
  const ep = OLLAMA_BASE.replace(/^https?:\/\//, "");
  return `<select onchange="setModel('${name}',this.value)">${opts}</select>
          <div class="endpoint local">${ep}</div>`;
}

function setProvider(name, p) {
  cfg[name] = {
    model: p === "openai" ? CLOUD[1].id : (localModels[0] || ""),
    base_url: p === "openai" ? "https://api.openai.com/v1" : OLLAMA_BASE,
    provider: p,
  };
  render();
}

function setModel(name, model) { cfg[name].model = model; }

async function save() {
  const r = await fetch("/api/config", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(cfg),
  });
  const d = await r.json();
  toast(d.ok ? "Config saved" : "Error: " + d.error, d.ok ? "ok" : "err");
}

function resetDefaults() { cfg = JSON.parse(JSON.stringify(DEFAULT_CFG)); render(); }

function toast(msg, type) {
  const t = document.getElementById("toast");
  t.textContent = msg; t.className = `toast ${type} show`;
  setTimeout(() => { t.className = "toast"; }, 2800);
}

init();
</script>
</body>
</html>"""

# ── Button to inject into the ClawTeam board header ───────────────────────────

# Injected into the nav's right-side flex div, before the status dot
SETTINGS_BUTTON = """<a href="/config" style="display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:600;color:rgba(255,255,255,0.45);background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);border-radius:8px;padding:6px 13px;text-decoration:none;margin-right:12px;transition:all 0.15s;" onmouseover="this.style.color='rgba(255,255,255,0.8)';this.style.borderColor='rgba(255,255,255,0.2)'" onmouseout="this.style.color='rgba(255,255,255,0.45)';this.style.borderColor='rgba(255,255,255,0.1)'"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>Model Config</a>"""

# The inject_after string targets the nav's right-side flex div
_INJECT_AFTER = "<div style={{display:'flex',alignItems:'center',marginLeft:'auto'}}>"

# ── Extended board handler ─────────────────────────────────────────────────────

class ExtendedBoardHandler(BoardHandler):

    def do_GET(self):
        path = self.path.split("?")[0]

        if path == "/config":
            page = (
                CONFIG_PAGE
                .replace("__CLOUD_MODELS__", json.dumps(CLOUD_MODELS))
                .replace("__AGENTS__", json.dumps(AGENTS))
                .replace("__DEFAULT_CFG__", json.dumps(DEFAULT_CONFIG))
                .replace("__OLLAMA_BASE__", json.dumps(f"{OLLAMA_URL}/v1"))
            )
            body = page.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif path == "/api/models":
            local = fetch_ollama_models()
            self._serve_json({
                "cloud": CLOUD_MODELS,
                "local": local,
                "ollama_online": bool(local),
            })

        elif path == "/api/config":
            self._serve_json(read_config())

        elif path == "/" or path == "/index.html":
            # Serve the board's index.html with our Settings button injected
            from clawteam.board.server import _STATIC_DIR
            filepath = _STATIC_DIR / "index.html"
            html = filepath.read_text()
            html = html.replace(_INJECT_AFTER, _INJECT_AFTER + SETTINGS_BUTTON, 1)
            body = html.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        else:
            super().do_GET()

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/api/config":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                write_config(json.loads(body))
                self._serve_json({"ok": True})
            except Exception as e:
                self._serve_json({"ok": False, "error": str(e)}, 400)
        else:
            super().do_POST()

    def _serve_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ClawTeam board + model config UI")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--team", default="")
    parser.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()

    collector = BoardCollector()
    ExtendedBoardHandler.collector = collector
    ExtendedBoardHandler.default_team = args.team
    ExtendedBoardHandler.interval = args.interval
    ExtendedBoardHandler.team_cache = TeamSnapshotCache(ttl_seconds=args.interval)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), ExtendedBoardHandler)
    print(f"Board + Config UI → http://localhost:{args.port}")
    print(f"Model config      → http://localhost:{args.port}/config")
    print(f"Config file       → {CONFIG_FILE}")
    print("Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")

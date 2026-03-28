#!/usr/bin/env python3
"""
config_ui.py — Per-agent model configuration UI for the AiDaptiv hedge fund demo.

Serves a web UI on http://localhost:7700 for assigning cloud or local models
to each ClawTeam hedge fund agent.

Writes/reads: agent-models.json (same directory as this script)

Usage:
    python3 config_ui.py
    open http://localhost:7700
"""

import json
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

PORT = 7700
HERE = Path(__file__).parent
CONFIG_FILE = HERE / "agent-models.json"
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

CLOUD_MODELS = [
    {"id": "gpt-4o",       "label": "GPT-4o",        "tier": "cloud-large"},
    {"id": "gpt-4o-mini",  "label": "GPT-4o mini",   "tier": "cloud-small"},
    {"id": "gpt-4-turbo",  "label": "GPT-4 Turbo",   "tier": "cloud-large"},
    {"id": "o1-mini",      "label": "o1-mini",        "tier": "cloud-large"},
    {"id": "o3-mini",      "label": "o3-mini",        "tier": "cloud-large"},
]

AGENTS = [
    {"name": "portfolio-manager",    "role": "Coordinates team, routes tasks, synthesizes final decisions",  "recommended": "large"},
    {"name": "risk-manager",         "role": "Consolidates signals, assesses portfolio risk",                "recommended": "large"},
    {"name": "buffett-analyst",      "role": "Value investing — moat, DCF, intrinsic value",                "recommended": "medium"},
    {"name": "growth-analyst",       "role": "Revenue growth, TAM, expansion metrics",                      "recommended": "small"},
    {"name": "fundamentals-analyst", "role": "P/E, EPS, balance sheet health",                              "recommended": "small"},
    {"name": "technical-analyst",    "role": "RSI, MACD, moving averages — rule-based patterns",            "recommended": "small"},
    {"name": "sentiment-analyst",    "role": "News tone, insider trading signals — classification",          "recommended": "small"},
]

DEFAULT_CONFIG = {a["name"]: {
    "model": "gpt-4o-mini",
    "base_url": "https://api.openai.com/v1",
    "provider": "openai",
} for a in AGENTS}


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
        return json.loads(CONFIG_FILE.read_text())
    return DEFAULT_CONFIG


def write_config(cfg):
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AiDaptiv — Agent Model Config</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: #0f1117;
    color: #e2e8f0;
    min-height: 100vh;
    padding: 32px 24px;
  }

  header {
    max-width: 860px;
    margin: 0 auto 32px;
  }
  header h1 {
    font-size: 22px;
    font-weight: 600;
    letter-spacing: -0.3px;
    color: #f8fafc;
  }
  header p {
    margin-top: 6px;
    font-size: 13px;
    color: #64748b;
  }

  .card {
    max-width: 860px;
    margin: 0 auto 16px;
    background: #1a1f2e;
    border: 1px solid #1e293b;
    border-radius: 12px;
    overflow: hidden;
  }

  .agent-row {
    display: grid;
    grid-template-columns: 200px 1fr auto;
    align-items: center;
    gap: 16px;
    padding: 16px 20px;
    border-bottom: 1px solid #1e293b;
    transition: background 0.1s;
  }
  .agent-row:last-child { border-bottom: none; }
  .agent-row:hover { background: #1e2536; }

  .agent-info .name {
    font-size: 13px;
    font-weight: 600;
    color: #c7d2fe;
  }
  .agent-info .role {
    font-size: 11px;
    color: #475569;
    margin-top: 3px;
    line-height: 1.4;
  }

  .badge {
    display: inline-block;
    font-size: 10px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 4px;
    margin-top: 5px;
    letter-spacing: 0.3px;
    text-transform: uppercase;
  }
  .badge.large  { background: #312e81; color: #a5b4fc; }
  .badge.medium { background: #1e3a5f; color: #7dd3fc; }
  .badge.small  { background: #14532d; color: #86efac; }

  .model-select-wrap {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .provider-tabs {
    display: flex;
    gap: 6px;
  }
  .provider-tab {
    padding: 4px 12px;
    border-radius: 6px;
    border: 1px solid #2d3748;
    background: transparent;
    color: #64748b;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.1s;
    letter-spacing: 0.3px;
  }
  .provider-tab.active-cloud {
    background: #1a365d;
    border-color: #3182ce;
    color: #90cdf4;
  }
  .provider-tab.active-local {
    background: #1c4532;
    border-color: #38a169;
    color: #9ae6b4;
  }
  .provider-tab:hover:not(.active-cloud):not(.active-local) {
    border-color: #4a5568;
    color: #a0aec0;
  }

  select {
    background: #0f172a;
    border: 1px solid #2d3748;
    border-radius: 7px;
    color: #e2e8f0;
    font-size: 13px;
    padding: 7px 10px;
    width: 260px;
    cursor: pointer;
    outline: none;
    appearance: none;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%2364748b' stroke-width='2'%3E%3Cpolyline points='6 9 12 15 18 9'%3E%3C/polyline%3E%3C/svg%3E");
    background-repeat: no-repeat;
    background-position: right 10px center;
    padding-right: 32px;
    transition: border-color 0.1s;
  }
  select:focus { border-color: #4f46e5; }
  select option { background: #1a1f2e; }

  optgroup { color: #64748b; font-size: 11px; }

  .endpoint-label {
    font-size: 10px;
    color: #475569;
    font-family: "SF Mono", monospace;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 260px;
  }
  .endpoint-label.cloud { color: #3b82f6; }
  .endpoint-label.local { color: #22c55e; }

  .actions {
    max-width: 860px;
    margin: 24px auto 0;
    display: flex;
    gap: 10px;
    align-items: center;
  }

  button.primary {
    background: #4f46e5;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 22px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.1s;
  }
  button.primary:hover { background: #4338ca; }

  button.secondary {
    background: transparent;
    color: #64748b;
    border: 1px solid #2d3748;
    border-radius: 8px;
    padding: 10px 18px;
    font-size: 13px;
    cursor: pointer;
    transition: all 0.1s;
  }
  button.secondary:hover { border-color: #4a5568; color: #94a3b8; }

  .toast {
    margin-left: auto;
    font-size: 12px;
    padding: 8px 14px;
    border-radius: 7px;
    opacity: 0;
    transition: opacity 0.2s;
  }
  .toast.show { opacity: 1; }
  .toast.ok  { background: #14532d; color: #86efac; }
  .toast.err { background: #7f1d1d; color: #fca5a5; }

  .section-label {
    max-width: 860px;
    margin: 0 auto 10px;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #475569;
    padding: 0 4px;
  }

  .ollama-status {
    max-width: 860px;
    margin: 0 auto 20px;
    font-size: 11px;
    color: #475569;
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 0 4px;
  }
  .dot { width: 6px; height: 6px; border-radius: 50%; }
  .dot.green { background: #22c55e; }
  .dot.red   { background: #ef4444; }
</style>
</head>
<body>

<header>
  <h1>Agent Model Configuration</h1>
  <p>Assign cloud or local models to each hedge fund agent. Changes write to <code>agent-models.json</code> and are picked up on next team launch.</p>
</header>

<div class="ollama-status" id="ollama-status">
  <div class="dot" id="ollama-dot"></div>
  <span id="ollama-text">Checking Ollama...</span>
</div>

<div class="section-label">Agents</div>
<div class="card" id="agent-table"></div>

<div class="actions">
  <button class="primary" onclick="save()">Save Config</button>
  <button class="secondary" onclick="resetDefaults()">Reset to Defaults</button>
  <div class="toast" id="toast"></div>
</div>

<script>
const CLOUD_MODELS = __CLOUD_MODELS__;
const AGENTS = __AGENTS__;
const DEFAULT_CONFIG = __DEFAULT_CONFIG__;

let currentConfig = {};
let localModels = [];
let ollamaOnline = false;

async function init() {
  const [modelsResp, configResp] = await Promise.all([
    fetch("/api/models"),
    fetch("/api/config"),
  ]);
  const modelsData = await modelsResp.json();
  const configData = await configResp.json();

  localModels = modelsData.local;
  ollamaOnline = modelsData.ollama_online;
  currentConfig = configData;

  const dot = document.getElementById("ollama-dot");
  const text = document.getElementById("ollama-text");
  if (ollamaOnline) {
    dot.className = "dot green";
    text.textContent = `Ollama online — ${localModels.length} local model${localModels.length !== 1 ? "s" : ""} available`;
  } else {
    dot.className = "dot red";
    text.textContent = "Ollama offline — local models unavailable";
  }

  renderTable();
}

function renderTable() {
  const table = document.getElementById("agent-table");
  table.innerHTML = AGENTS.map(agent => {
    const cfg = currentConfig[agent.name] || DEFAULT_CONFIG[agent.name];
    const provider = cfg.provider || "openai";
    return `
    <div class="agent-row" id="row-${agent.name}">
      <div class="agent-info">
        <div class="name">${agent.name}</div>
        <div class="role">${agent.role}</div>
        <span class="badge ${agent.recommended}">Rec: ${agent.recommended}</span>
      </div>
      <div class="model-select-wrap">
        <div class="provider-tabs">
          <button class="provider-tab ${provider === 'openai' ? 'active-cloud' : ''}"
            onclick="setProvider('${agent.name}', 'openai')">Cloud</button>
          <button class="provider-tab ${provider === 'ollama' ? 'active-local' : ''}"
            onclick="setProvider('${agent.name}', 'ollama')"
            ${!ollamaOnline ? 'disabled title="Ollama offline"' : ''}>Local</button>
        </div>
        ${renderSelect(agent.name, cfg, provider)}
      </div>
    </div>`;
  }).join("");
}

function renderSelect(agentName, cfg, provider) {
  if (provider === "openai") {
    const opts = CLOUD_MODELS.map(m =>
      `<option value="${m.id}" ${cfg.model === m.id ? "selected" : ""}>${m.label}</option>`
    ).join("");
    return `
      <select onchange="setModel('${agentName}', this.value)">${opts}</select>
      <div class="endpoint-label cloud">api.openai.com/v1</div>`;
  } else {
    const opts = localModels.length
      ? localModels.map(m =>
          `<option value="${m}" ${cfg.model === m ? "selected" : ""}>${m}</option>`
        ).join("")
      : `<option disabled>No local models found</option>`;
    const endpt = (window.__OLLAMA_HOST__ || "localhost:11434").replace(/^https?:\/\//, "");
    return `
      <select onchange="setModel('${agentName}', this.value)">${opts}</select>
      <div class="endpoint-label local">${endpt}/v1</div>`;
  }
}

function setProvider(agentName, provider) {
  const isCloud = provider === "openai";
  const defaultModel = isCloud
    ? CLOUD_MODELS[1].id  // gpt-4o-mini
    : (localModels[0] || "");
  currentConfig[agentName] = {
    model: defaultModel,
    base_url: isCloud ? "https://api.openai.com/v1" : __OLLAMA_BASE__,
    provider,
  };
  renderTable();
}

function setModel(agentName, model) {
  currentConfig[agentName].model = model;
}

async function save() {
  const resp = await fetch("/api/config", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(currentConfig),
  });
  const data = await resp.json();
  showToast(data.ok ? "Saved" : "Error: " + data.error, data.ok ? "ok" : "err");
}

function resetDefaults() {
  currentConfig = JSON.parse(JSON.stringify(DEFAULT_CONFIG));
  renderTable();
}

function showToast(msg, type) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.className = `toast ${type} show`;
  setTimeout(() => { t.className = "toast"; }, 2500);
}

init();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # suppress access logs

    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            ollama_base = f"{OLLAMA_URL}/v1"
            page = (
                HTML
                .replace("__CLOUD_MODELS__", json.dumps(CLOUD_MODELS))
                .replace("__AGENTS__", json.dumps(AGENTS))
                .replace("__DEFAULT_CONFIG__", json.dumps(DEFAULT_CONFIG))
                .replace("__OLLAMA_BASE__", json.dumps(ollama_base))
                .replace("__OLLAMA_HOST__", json.dumps(OLLAMA_URL))
            )
            body = page.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", len(body))
            self.end_headers()
            self.wfile.write(body)

        elif self.path == "/api/models":
            local = fetch_ollama_models()
            self.send_json({
                "cloud": CLOUD_MODELS,
                "local": local,
                "ollama_online": bool(local),
            })

        elif self.path == "/api/config":
            self.send_json(read_config())

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/api/config":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                cfg = json.loads(body)
                write_config(cfg)
                self.send_json({"ok": True})
            except Exception as e:
                self.send_json({"ok": False, "error": str(e)}, 400)
        else:
            self.send_response(404)
            self.end_headers()


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Config UI → http://localhost:{PORT}")
    print(f"Config file: {CONFIG_FILE}")
    print("Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")

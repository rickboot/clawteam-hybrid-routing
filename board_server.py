#!/usr/bin/env python3
"""
board_server.py — ClawTeam board + per-agent model config UI, combined.

Drop-in replacement for `clawteam board serve --port 8080`.
Adds a "Model Config" button to the board header that opens /config.
Serves board_static/index.html and telemetry.html when present (telemetry in a movable pop-out).

Usage:
    python3 board_server.py [--port 8080] [--team <name>]
    open http://localhost:8080
"""

import argparse
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from clawteam.board.collector import BoardCollector
from clawteam.board.server import BoardHandler, TeamSnapshotCache
from http.server import ThreadingHTTPServer

# ── Paths & constants ──────────────────────────────────────────────────────────

HERE            = Path(__file__).parent
BOARD_STATIC_DIR = HERE / "board_static"
CONFIG_FILE     = HERE / "agent-models.json"
ROUTING_POLICY_FILE = HERE / "routing-policy.json"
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

DEFAULT_ROUTING_POLICY = {
    "sticky_team_local": True,
    "local_endpoints": [
        {"host": "http://localhost:11434", "models": ["qwen2.5:14b", "qwen2.5:7b", "llama3.1:8b"]},
    ],
    "fallback": {"base_url": "http://localhost:11434/v1", "model": "qwen2.5:7b"},
}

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


def _normalize_routing(data: dict) -> dict:
    """Merge user routing dict onto defaults; drop UI-only keys."""
    base = json.loads(json.dumps(DEFAULT_ROUTING_POLICY))
    if not isinstance(data, dict):
        return base
    base["sticky_team_local"] = bool(data.get("sticky_team_local", base["sticky_team_local"]))
    eps = data.get("local_endpoints")
    if isinstance(eps, list):
        norm = []
        for e in eps:
            if not isinstance(e, dict):
                continue
            host = str(e.get("host", "")).strip()
            models = e.get("models") or []
            if isinstance(models, str):
                models = [x.strip() for x in models.split(",") if x.strip()]
            elif isinstance(models, list):
                models = [str(x).strip() for x in models if str(x).strip()]
            else:
                models = []
            norm.append({"host": host, "models": models})
        norm = [e for e in norm if e["host"]]
        if not norm:
            norm = json.loads(json.dumps(DEFAULT_ROUTING_POLICY["local_endpoints"]))
        base["local_endpoints"] = norm
    fb = data.get("fallback")
    if isinstance(fb, dict):
        base["fallback"] = {
            "base_url": str(fb.get("base_url") or base["fallback"]["base_url"]).strip(),
            "model": str(fb.get("model") or base["fallback"]["model"]).strip(),
        }
    return base


def read_routing_policy() -> dict:
    if ROUTING_POLICY_FILE.is_file():
        try:
            loaded = json.loads(ROUTING_POLICY_FILE.read_text())
            return _normalize_routing(loaded)
        except Exception:
            pass
    return json.loads(json.dumps(DEFAULT_ROUTING_POLICY))


def write_routing_policy(data: dict) -> None:
    ROUTING_POLICY_FILE.write_text(json.dumps(_normalize_routing(data), indent=2))


def read_config_bundle() -> dict:
    return {"agents": read_config(), "routing": read_routing_policy()}

# ── Config page HTML ───────────────────────────────────────────────────────────

CONFIG_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Model &amp; routing — ClawTeam</title>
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

  .routing-wrap {
    max-width: 900px; margin-bottom: 28px; padding: 22px 22px 20px;
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px;
  }
  .routing-h2 {
    font-size: 17px; font-weight: 600; letter-spacing: -0.01em;
    margin-bottom: 8px; color: #e0e7ff;
  }
  .routing-lead {
    font-size: 12px; color: var(--text-ter); line-height: 1.55;
    margin-bottom: 16px; max-width: 820px;
  }
  .routing-lead code { font-size: 11px; color: var(--text-sec); }
  .check-line {
    display: flex; align-items: center; gap: 8px;
    font-size: 13px; color: var(--text-sec); cursor: pointer;
    margin-bottom: 14px; user-select: none;
  }
  .check-line input { accent-color: var(--accent); cursor: pointer; }
  .routing-section-label {
    font-size: 11px; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.6px; color: var(--text-ter); margin-bottom: 8px;
  }
  .routing-row {
    display: grid; grid-template-columns: minmax(180px, 1.2fr) minmax(200px, 1.4fr) auto;
    gap: 10px; align-items: center; margin-bottom: 8px;
  }
  .routing-row input {
    background: rgba(0,0,0,0.4); border: 1px solid var(--border);
    border-radius: 8px; color: var(--text);
    font-family: ui-monospace, 'SF Mono', monospace; font-size: 12px;
    padding: 8px 10px; width: 100%; outline: none; transition: border-color 0.12s;
  }
  .routing-row input:focus { border-color: var(--accent); }
  .fallback-grid {
    display: grid; grid-template-columns: minmax(200px, 2fr) minmax(120px, 1fr);
    gap: 10px; max-width: 720px;
  }
  .fallback-grid input {
    background: rgba(0,0,0,0.4); border: 1px solid var(--border);
    border-radius: 8px; color: var(--text);
    font-family: ui-monospace, 'SF Mono', monospace; font-size: 12px;
    padding: 8px 10px; width: 100%; outline: none;
  }
  .fallback-grid input:focus { border-color: var(--accent); }
  .btn-small {
    padding: 6px 14px; font-size: 12px; margin-top: 4px;
  }
  .manual-line {
    display: flex; align-items: center; gap: 8px;
    font-size: 12px; color: var(--text-sec); margin: 8px 0 6px;
    user-select: none; cursor: pointer;
  }
  .manual-line input { accent-color: var(--accent); cursor: pointer; }
  .base-url-in {
    width: 100%; max-width: 420px;
    background: rgba(0,0,0,0.4); border: 1px solid var(--border);
    border-radius: 8px; color: var(--text);
    font-family: ui-monospace, 'SF Mono', monospace; font-size: 12px;
    padding: 8px 10px; margin-bottom: 8px; outline: none;
  }
  .base-url-in:focus { border-color: var(--accent); }
  .hint-local {
    font-size: 10px; color: var(--text-ter); margin-top: 4px; line-height: 1.4;
  }
</style>
</head>
<body>
<div class="ambient">
  <div class="orb orb1"></div>
  <div class="orb orb2"></div>
</div>

<a class="back" href="/">← Back to Board</a>

<h1>Model &amp; routing</h1>
<p class="subtitle">Per-agent cloud/local models, <strong>team local routing</strong> (LAN host order + sticky), and optional <strong>manual host</strong> per agent. Saves <code>agent-models.json</code> + <code>routing-policy.json</code> — next launch picks them up.</p>

<div class="ollama-pill">
  <div class="dot" id="odot"></div>
  <span id="otext">Checking Ollama...</span>
</div>

<div class="routing-wrap">
  <h2 class="routing-h2">Local routing (team)</h2>
  <p class="routing-lead">For agents set to <strong>Local</strong> without <em>Manual host</em>, the whole team shares one Ollama URL and model: hosts below are tried in order, and the first reachable host that has a listed model wins. To force a new pick after changing this list, clear the sticky file or set <code>CLAWRUNNER_STICKY_RESET=1</code> before launch.</p>
  <label class="check-line"><input type="checkbox" id="stickyTeamCb" onchange="setStickyTeam(this.checked)"> One local host per team (sticky)</label>
  <div class="routing-section-label">Ollama hosts (priority order)</div>
  <div id="epRows"></div>
  <button type="button" class="btn-secondary btn-small" onclick="addEndpoint()">+ Add host</button>
  <div class="routing-section-label" style="margin-top:18px">Fallback (no host matched)</div>
  <div class="fallback-grid">
    <input type="text" id="fbBase" placeholder="http://localhost:11434/v1">
    <input type="text" id="fbModel" placeholder="model name">
  </div>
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
const DEF_R = __DEFAULT_ROUTING__;

let cfg = {};
let routing = {};
let localModels = [];
let ollamaOk = false;

function escAttr(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/</g, "&lt;");
}

async function init() {
  const [mr, cr] = await Promise.all([fetch("/api/models"), fetch("/api/config")]);
  const md = await mr.json();
  const cd = await cr.json();
  localModels = md.local;
  ollamaOk = md.ollama_online;
  if (cd.agents) {
    cfg = cd.agents;
    routing = cd.routing ? JSON.parse(JSON.stringify(cd.routing)) : JSON.parse(JSON.stringify(DEF_R));
  } else {
    cfg = cd;
    routing = JSON.parse(JSON.stringify(DEF_R));
  }

  document.getElementById("odot").className = "dot " + (ollamaOk ? "green" : "red");
  document.getElementById("otext").textContent = ollamaOk
    ? `Ollama online — ${localModels.length} local model${localModels.length !== 1 ? "s" : ""}`
    : "Ollama offline — local models unavailable";

  render();
}

function setStickyTeam(v) { routing.sticky_team_local = v; }

function readFallbackFromDom() {
  const fb = DEF_R.fallback || { base_url: "http://localhost:11434/v1", model: "qwen2.5:7b" };
  routing.fallback = {
    base_url: document.getElementById("fbBase").value.trim() || fb.base_url,
    model: document.getElementById("fbModel").value.trim() || fb.model,
  };
}

function renderEndpoints() {
  const wrap = document.getElementById("epRows");
  const eps = routing.local_endpoints || [];
  wrap.innerHTML = eps.map((ep, i) => `
    <div class="routing-row">
      <input type="text" value="${escAttr(ep.host || "")}" placeholder="http://host:11434"
        onchange="setEpHost(${i}, this.value)">
      <input type="text" value="${escAttr((ep.models || []).join(", "))}" placeholder="model_a, model_b"
        onchange="setEpModels(${i}, this.value)">
      <button type="button" class="btn-secondary btn-small" onclick="removeEndpoint(${i})">Remove</button>
    </div>
  `).join("");
  document.getElementById("stickyTeamCb").checked = !!routing.sticky_team_local;
  const f = routing.fallback || DEF_R.fallback;
  document.getElementById("fbBase").value = f.base_url || "";
  document.getElementById("fbModel").value = f.model || "";
}

function setEpHost(i, v) {
  if (!routing.local_endpoints[i]) return;
  routing.local_endpoints[i].host = v.trim();
}

function setEpModels(i, v) {
  if (!routing.local_endpoints[i]) return;
  routing.local_endpoints[i].models = v.split(",").map(s => s.trim()).filter(Boolean);
}

function removeEndpoint(i) {
  routing.local_endpoints.splice(i, 1);
  render();
}

function addEndpoint() {
  routing.local_endpoints = routing.local_endpoints || [];
  routing.local_endpoints.push({ host: "http://localhost:11434", models: [] });
  render();
}

function render() {
  renderEndpoints();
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
  const manual = ac.manual === true;
  const opts = localModels.length
    ? localModels.map(m => `<option value="${m}" ${ac.model===m?"selected":""}>${m}</option>`).join("")
    : `<option disabled>No local models</option>`;
  const bu = ac.base_url || OLLAMA_BASE;
  const manualBlock = manual
    ? `<input type="text" class="base-url-in" value="${escAttr(bu)}"
         placeholder="http://192.168.1.50:11434/v1"
         onchange="setBaseUrl('${name}', this.value)">`
    : "";
  const hint = manual
    ? `<div class="hint-local">Uses this base URL and model (ignores team routing above).</div>`
    : `<div class="hint-local">Uses <strong>Local routing</strong> above — one shared host + model per team when sticky is on.</div>`;
  return `
    <label class="manual-line"><input type="checkbox" ${manual ? "checked" : ""}
      onchange="toggleManual('${name}', this.checked)"> Manual host (override team routing)</label>
    ${manualBlock}
    <select onchange="setModel('${name}',this.value)">${opts}</select>
    ${hint}`;
}

function setProvider(name, p) {
  cfg[name] = {
    model: p === "openai" ? CLOUD[1].id : (localModels[0] || ""),
    base_url: p === "openai" ? "https://api.openai.com/v1" : OLLAMA_BASE,
    provider: p,
  };
  render();
}

function toggleManual(name, on) {
  const c = cfg[name];
  if (!c || c.provider !== "ollama") return;
  if (on) {
    c.manual = true;
    if (!c.base_url) c.base_url = OLLAMA_BASE;
  } else {
    delete c.manual;
    c.base_url = OLLAMA_BASE;
  }
  render();
}

function setBaseUrl(name, url) {
  const c = cfg[name];
  if (!c) return;
  let u = url.trim();
  if (u && !u.endsWith("/v1")) u = u.replace(/\/+$/, "") + "/v1";
  c.base_url = u || OLLAMA_BASE;
}

function setModel(name, model) { cfg[name].model = model; }

async function save() {
  readFallbackFromDom();
  const r = await fetch("/api/config", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ agents: cfg, routing: routing }),
  });
  const d = await r.json();
  toast(d.ok ? "Config saved" : "Error: " + d.error, d.ok ? "ok" : "err");
}

function resetDefaults() {
  cfg = JSON.parse(JSON.stringify(DEFAULT_CFG));
  routing = JSON.parse(JSON.stringify(DEF_R));
  render();
}

function toast(msg, type) {
  const t = document.getElementById("toast");
  t.textContent = msg; t.className = `toast ${type} show`;
  setTimeout(() => { t.className = "toast"; }, 2800);
}

init();
</script>
</body>
</html>"""

CLAWTEAM_BIN = os.environ.get("CLAWTEAM_BIN", "clawteam")

LAUNCH_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>New Analysis — ClawTeam</title>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #050505; --surface: rgba(20,20,20,0.8); --border: rgba(255,255,255,0.08);
    --border-hover: rgba(255,255,255,0.15); --text: #ffffff; --text-sec: #9ca3af;
    --text-ter: #6b7280; --accent: #6366f1; --accent-glow: rgba(99,102,241,0.3);
    --green: #10b981;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Outfit', sans-serif; background: var(--bg); color: var(--text);
         min-height: 100vh; padding: 40px 28px; }
  .ambient { position: fixed; top: 0; left: 0; right: 0; bottom: 0; z-index: -1;
             pointer-events: none; overflow: hidden; }
  .orb { position: absolute; border-radius: 50%; filter: blur(140px); opacity: 0.12; }
  .orb1 { width: 600px; height: 600px; top: -200px; left: -100px; background: #6366f1; }
  .orb2 { width: 400px; height: 400px; bottom: -100px; right: -100px; background: #8b5cf6; }
  .back { display: inline-flex; align-items: center; gap: 6px; font-size: 13px;
          color: var(--text-ter); text-decoration: none; margin-bottom: 28px; transition: color 0.15s; }
  .back:hover { color: var(--text-sec); }
  h1 { font-size: 32px; font-weight: 700; letter-spacing: -0.02em; margin-bottom: 6px; }
  .subtitle { font-size: 14px; color: var(--text-sec); margin-bottom: 36px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 16px;
          padding: 28px; max-width: 600px; }
  label { display: block; font-size: 12px; font-weight: 600; color: var(--text-sec);
          text-transform: uppercase; letter-spacing: 0.6px; margin-bottom: 8px; }
  .hint { font-size: 11px; color: var(--text-ter); margin-top: 5px; }
  .field { margin-bottom: 24px; }
  textarea, input[type=text] {
    width: 100%; background: rgba(0,0,0,0.4); border: 1px solid var(--border);
    border-radius: 10px; color: var(--text); font-family: 'Outfit', sans-serif;
    font-size: 14px; padding: 12px 14px; outline: none; transition: border-color 0.12s;
    resize: vertical;
  }
  textarea:focus, input[type=text]:focus { border-color: var(--accent); }
  .chips { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }
  .chip { padding: 6px 14px; border-radius: 20px; font-size: 12px; font-weight: 600;
          cursor: pointer; border: 1px solid var(--border); background: transparent;
          color: var(--text-ter); transition: all 0.12s; }
  .chip:hover { border-color: var(--border-hover); color: var(--text-sec); }
  .chip.active { background: rgba(99,102,241,0.2); border-color: var(--accent); color: #c7d2fe; }
  .actions { display: flex; align-items: center; gap: 12px; margin-top: 4px; }
  .btn-launch { background: var(--accent); color: white; border: none; border-radius: 10px;
                padding: 11px 28px; font-size: 14px; font-weight: 600;
                font-family: 'Outfit', sans-serif; cursor: pointer;
                box-shadow: 0 0 20px var(--accent-glow); transition: background 0.12s; }
  .btn-launch:hover { background: #4f46e5; }
  .btn-launch:disabled { opacity: 0.5; cursor: not-allowed; }
  .status { font-size: 13px; color: var(--text-ter); }
  .status.ok { color: var(--green); }
  .status.err { color: #ef4444; }
</style>
</head>
<body>
<div class="ambient"><div class="orb orb1"></div><div class="orb orb2"></div></div>
<a class="back" href="/">← Back to Board</a>
<h1>New Analysis</h1>
<p class="subtitle">Launch a fresh 7-agent team. The board will update live once agents start.</p>
<div class="card">
  <div class="field">
    <label>Stock / Goal</label>
    <div class="chips" id="chips"></div>
    <textarea id="goal" rows="3">Analyze NVDA — provide a buy/sell/hold decision with reasoning</textarea>
    <p class="hint">Agents will use their own knowledge to analyze. No live data required.</p>
  </div>
  <div class="field">
    <label>Team Name <span style="color:var(--text-ter);font-weight:400;text-transform:none">(auto-generated if blank)</span></label>
    <input type="text" id="teamName" placeholder="e.g. hf-demo-1">
  </div>
  <div class="actions">
    <button class="btn-launch" id="launchBtn" onclick="launch()">▶ Launch Analysis</button>
    <span class="status" id="status"></span>
  </div>
</div>

<script>
const PRESETS = [
  { label: "NVDA", goal: "Analyze NVDA — provide a buy/sell/hold decision with reasoning" },
  { label: "AAPL", goal: "Analyze AAPL — provide a buy/sell/hold decision with reasoning" },
  { label: "MSFT", goal: "Analyze MSFT — provide a buy/sell/hold decision with reasoning" },
  { label: "TSLA", goal: "Analyze TSLA — provide a buy/sell/hold decision with reasoning" },
  { label: "AMZN", goal: "Analyze AMZN — provide a buy/sell/hold decision with reasoning" },
];

const chips = document.getElementById("chips");
PRESETS.forEach(p => {
  const b = document.createElement("button");
  b.className = "chip" + (p.label === "NVDA" ? " active" : "");
  b.textContent = p.label;
  b.onclick = () => {
    document.querySelectorAll(".chip").forEach(c => c.classList.remove("active"));
    b.classList.add("active");
    document.getElementById("goal").value = p.goal;
  };
  chips.appendChild(b);
});

async function launch() {
  const goal = document.getElementById("goal").value.trim();
  const teamName = document.getElementById("teamName").value.trim();
  if (!goal) { setStatus("Enter a goal first", "err"); return; }
  const btn = document.getElementById("launchBtn");
  btn.disabled = true;
  setStatus("Launching...", "");
  try {
    const r = await fetch("/api/launch", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ goal, team_name: teamName }),
    });
    const d = await r.json();
    if (d.ok) {
      setStatus(`✓ Launched team "${d.team_name}"`, "ok");
      setTimeout(() => { window.location.href = "/"; }, 1500);
    } else {
      setStatus("Error: " + d.error, "err");
      btn.disabled = false;
    }
  } catch(e) {
    setStatus("Request failed: " + e.message, "err");
    btn.disabled = false;
  }
}

function setStatus(msg, cls) {
  const s = document.getElementById("status");
  s.textContent = msg; s.className = "status " + cls;
}
</script>
</body>
</html>"""

# ── Extended board handler ─────────────────────────────────────────────────────

class ExtendedBoardHandler(BoardHandler):

    def _serve_board_html(self, file_path: Path) -> None:
        if not file_path.is_file():
            self.send_error(404, "Not found")
            return
        body = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]

        if path in ("/", "/index.html"):
            idx = BOARD_STATIC_DIR / "index.html"
            if idx.is_file():
                self._serve_board_html(idx)
                return
        elif path == "/telemetry.html":
            telem = BOARD_STATIC_DIR / "telemetry.html"
            if telem.is_file():
                self._serve_board_html(telem)
                return

        if path.startswith("/api/telemetry/"):
            team = path[len("/api/telemetry/"):]
            PRICING = {
                "gpt-4o":       {"input": 2.50,  "output": 10.00},
                "gpt-4o-mini":  {"input": 0.15,  "output": 0.60},
                "gpt-4-turbo":  {"input": 10.00, "output": 30.00},
                "o1-mini":      {"input": 1.10,  "output": 4.40},
                "o3-mini":      {"input": 1.10,  "output": 4.40},
            }
            CLOUD_EQUIV_MODEL = "gpt-4o-mini"
            equiv_price = PRICING[CLOUD_EQUIV_MODEL]

            by_model = {}
            total_prompt = total_completion = 0
            total_actual_cost = 0.0

            import glob
            for fpath in glob.glob(f"/tmp/clawrunner-{team}-*-telemetry.json"):
                try:
                    with open(fpath) as f:
                        ag = json.load(f)
                except Exception:
                    continue
                model = ag.get("model", "unknown")
                provider = ag.get("provider", "cloud")
                pt = ag["totals"]["prompt_tokens"]
                ct = ag["totals"]["completion_tokens"]
                price = PRICING.get(model, {"input": 0, "output": 0})
                cost = (pt * price["input"] + ct * price["output"]) / 1_000_000
                avg_tps = ag["totals"].get("avg_tps", 0)

                if model not in by_model:
                    by_model[model] = {"model": model, "provider": provider,
                                       "agents": 0, "prompt_tokens": 0,
                                       "completion_tokens": 0, "cost_usd": 0.0,
                                       "avg_tps": 0.0, "tps_samples": 0}
                by_model[model]["agents"] += 1
                by_model[model]["prompt_tokens"] += pt
                by_model[model]["completion_tokens"] += ct
                by_model[model]["cost_usd"] += cost
                by_model[model]["avg_tps"] = (
                    (by_model[model]["avg_tps"] * by_model[model]["tps_samples"] + avg_tps)
                    / (by_model[model]["tps_samples"] + 1)
                )
                by_model[model]["tps_samples"] += 1
                total_prompt += pt
                total_completion += ct
                total_actual_cost += cost

            cloud_equiv = (total_prompt * equiv_price["input"] + total_completion * equiv_price["output"]) / 1_000_000
            savings = cloud_equiv - total_actual_cost
            savings_pct = round(savings / cloud_equiv * 100) if cloud_equiv > 0 else 0

            for m in by_model.values():
                m["cost_usd"] = round(m["cost_usd"], 6)
                m["avg_tps"] = round(m["avg_tps"], 1)
                del m["tps_samples"]

            self._serve_json({
                "by_model": list(by_model.values()),
                "totals": {
                    "prompt_tokens": total_prompt,
                    "completion_tokens": total_completion,
                    "actual_cost_usd": round(total_actual_cost, 6),
                    "cloud_equiv_usd": round(cloud_equiv, 6),
                    "savings_usd": round(savings, 6),
                    "savings_pct": savings_pct,
                    "cloud_equiv_model": CLOUD_EQUIV_MODEL,
                },
            })

        elif path == "/api/status":
            import signal
            result = subprocess.run(['pgrep', '-f', 'clawrunner.py'], capture_output=True, text=True)
            pids = [int(p) for p in result.stdout.split() if p.strip()]
            self._serve_json({"running": len(pids), "pids": pids})

        elif path == "/api/overview":
            from clawteam.team.models import get_data_dir
            teams = self.collector.collect_overview()
            teams_dir = get_data_dir() / "teams"
            def team_mtime(t):
                d = teams_dir / t["name"]
                return d.stat().st_mtime if d.exists() else 0
            teams.sort(key=team_mtime)
            self._serve_json(teams)

        elif path == "/launch":
            body = LAUNCH_PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        elif path == "/config":
            page = (
                CONFIG_PAGE
                .replace("__CLOUD_MODELS__", json.dumps(CLOUD_MODELS))
                .replace("__AGENTS__", json.dumps(AGENTS))
                .replace("__DEFAULT_CFG__", json.dumps(DEFAULT_CONFIG))
                .replace("__OLLAMA_BASE__", json.dumps(f"{OLLAMA_URL}/v1"))
                .replace("__DEFAULT_ROUTING__", json.dumps(DEFAULT_ROUTING_POLICY))
            )
            body = page.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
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
            self._serve_json(read_config_bundle())

        else:
            super().do_GET()

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/api/stop":
            result = subprocess.run(['pkill', '-f', 'clawrunner.py'], capture_output=True)
            self._serve_json({"ok": True, "killed": result.returncode == 0})

        elif path == "/api/launch":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            goal = body.get("goal", "").strip()
            team_name = body.get("team_name", "").strip() or f"hf-{int(time.time()) % 100000}"
            if not goal:
                self._serve_json({"ok": False, "error": "goal is required"}, 400)
                return
            launch_log = Path(f"/tmp/clawteam-launch-{team_name}.log")
            try:
                with open(launch_log, "w") as lf:
                    r = subprocess.run(
                        [CLAWTEAM_BIN, "launch", "hedge-fund",
                         "--goal", goal,
                         "--team-name", team_name,
                         "--profile", "openai",
                         "--backend", "subprocess"],
                        env=os.environ.copy(),
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        timeout=120,
                    )
            except subprocess.TimeoutExpired:
                try:
                    with open(launch_log, "a") as lf:
                        lf.write("\n[board_server] clawteam launch timed out after 120s\n")
                except OSError:
                    pass
                self._serve_json({
                    "ok": False,
                    "error": f"Launch timed out (120s). Log: {launch_log}",
                }, 504)
                return
            except Exception as e:
                self._serve_json({"ok": False, "error": str(e)}, 500)
                return

            if r.returncode != 0:
                try:
                    tail = launch_log.read_text()[-2000:]
                except OSError:
                    tail = "(could not read log)"
                self._serve_json({
                    "ok": False,
                    "error": (
                        f"clawteam launch failed (exit {r.returncode}). "
                        f"See {launch_log}. Last output:\n{tail}"
                    ),
                }, 500)
                return

            self._serve_json({"ok": True, "team_name": team_name})

        elif path == "/api/config":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                data = json.loads(body)
                if isinstance(data, dict) and "agents" in data:
                    write_config(data["agents"])
                    if "routing" in data:
                        write_routing_policy(data["routing"])
                else:
                    write_config(data)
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
    print(f"Routing policy    → {ROUTING_POLICY_FILE}")
    print("Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")

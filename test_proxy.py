#!/usr/bin/env python3
"""
Test LiteLLM proxy is working before touching ClawTeam.
Sends a single Anthropic-protocol message to localhost:4000 → Ollama → qwen2.5:7b.
"""

import sys
import json
import urllib.request
import urllib.error

PROXY_URL = "http://localhost:4000/v1/messages"
API_KEY   = "ollama"
MODEL     = "qwen2.5:7b"

payload = {
    "model": MODEL,
    "max_tokens": 64,
    "messages": [
        {"role": "user", "content": "Reply with exactly: PROXY_OK"}
    ]
}

req = urllib.request.Request(
    PROXY_URL,
    data=json.dumps(payload).encode(),
    headers={
        "Content-Type": "application/json",
        "x-api-key": API_KEY,
        "anthropic-version": "2023-06-01",
    },
    method="POST",
)

print(f"POST {PROXY_URL}")
print(f"Model: {MODEL}")
print("-" * 40)

try:
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read())
        text = body["content"][0]["text"]
        print(f"STATUS: {resp.status} OK")
        print(f"RESPONSE: {text}")
        print("-" * 40)
        print("PROXY IS WORKING.")
        sys.exit(0)
except urllib.error.HTTPError as e:
    body = e.read().decode()
    print(f"HTTP ERROR {e.code}: {body}", file=sys.stderr)
    sys.exit(1)
except urllib.error.URLError as e:
    print(f"CONNECTION ERROR: {e.reason}", file=sys.stderr)
    print("Is LiteLLM running?  litellm --config litellm-config.yaml --port 4000", file=sys.stderr)
    sys.exit(1)
except KeyError as e:
    print(f"UNEXPECTED RESPONSE SHAPE — missing key {e}", file=sys.stderr)
    print(json.dumps(body, indent=2), file=sys.stderr)
    sys.exit(1)

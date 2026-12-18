#!/usr/bin/env bash
set -euo pipefail

BASE="${1:-http://127.0.0.1:8080}"
KEY_FILE="${API_KEY_FILE:-/etc/llama/api-key}"
AUTH=()
if [[ -f "$KEY_FILE" ]]; then
  AUTH=(-H "Authorization: Bearer $(cat "$KEY_FILE")")
fi

echo "=== 1. /health ==="
curl -sf "$BASE/health" | python3 -m json.tool

echo "=== 2. Quick German & Math Smoke Test (effort=low) ==="
curl -sf "$BASE/v1/chat/completions" \
  "${AUTH[@]}" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-5-nano",
    "messages": [{"role": "user", "content": "Antworte in genau einem Satz auf Deutsch: Was ist 17 mal 23?"}],
    "max_tokens": 256,
    "temperature": 0,
    "reasoning_effort": "low"
  }' | python3 -c '
import json, sys
d = json.load(sys.stdin)
msg = d["choices"][0]["message"]
print("model:  ", d.get("model"))
print("content:", msg.get("content"))
print("usage:  ", d.get("usage"))
assert "391" in (msg.get("content") or ""), "Expected 391 in answer!"
print("SMOKE TEST PASS")
'

echo "=== 3. /health (post-load) ==="
curl -sf "$BASE/health" | python3 -m json.tool

#!/usr/bin/env bash
# 引擎冒烟测试：健康检查 → memory status → 采样 → capture flush → 热加载计时。
set -euo pipefail
BASE=${MOEMEM_API_BASE:-http://127.0.0.1:8081}
MODEL=${MOEMEM_MODEL:-qwen4-35b-a3b-custom-qwen4-35b-a3b-abliterated-ud-iq4-xs}
STATE=${MOEMEM_STATE_DIR:-$HOME/.local/share/moemem}
CAPTURE_DIR=${CAPTURE_DIR:-/tmp/moemem-smoke-capture}

echo "== health"
curl -sf "$BASE/health" >/dev/null && echo ok

echo "== memory status"
curl -sf "$BASE/v1/memory/status" | python3 -m json.tool

echo "== chat sample (capture)"
curl -sf "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d "{
  \"model\": \"$MODEL\",
  \"messages\": [{\"role\":\"user\",\"content\":\"用一句话介绍你自己\"}],
  \"max_tokens\": 8
}" >/dev/null

echo "== capture flush -> $CAPTURE_DIR"
CAPTURE_ON=$(curl -sf "$BASE/v1/memory/status" | python3 -c 'import json,sys; print(1 if json.load(sys.stdin).get("capture") else 0)')
if [ "$CAPTURE_ON" = "1" ]; then
  rm -rf "$CAPTURE_DIR"
  curl -sf "$BASE/v1/memory/capture/flush" -H 'Content-Type: application/json' \
    -d "{\"dir\":\"$CAPTURE_DIR\"}" | python3 -m json.tool
  ls "$CAPTURE_DIR" | head -3
  python3 - "$CAPTURE_DIR" <<'PY'
import sys, glob, struct, os
d = sys.argv[1]
f = sorted(glob.glob(os.path.join(d, 'cap_*.f32')))[0]
vals = struct.unpack('<%df' % (os.path.getsize(f)//4), open(f,'rb').read())
print(os.path.basename(f), 'n=%d max_abs=%.4f norm=%.3f' % (len(vals), max(abs(v) for v in vals), sum(v*v for v in vals)**0.5))
PY
else
  echo "capture 未开启，跳过（用 CAPTURE=1 bash engine/scripts/restart.sh 以 capture 模式重启后再测）"
fi

echo "== hot reload"
python3 - "$BASE" "$STATE/memory.safetensors" <<'PY'
import json, sys, time, urllib.request
base, path = sys.argv[1], sys.argv[2]
req = urllib.request.Request(base + '/v1/memory/reload',
    data=json.dumps({'path': path}).encode(), headers={'Content-Type': 'application/json'})
t0 = time.time()
with urllib.request.urlopen(req, timeout=60) as r:
    out = json.loads(r.read())
print('reload:', out, 'wall_ms=%.0f' % ((time.time()-t0)*1000))
PY

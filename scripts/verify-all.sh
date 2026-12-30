#!/usr/bin/env bash
# 运行单元测试与引擎冒烟测试。
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
echo "== gateway tests"
(cd "$ROOT/gateway" && node --test test/*.test.js)
echo "== trainer tests"
(cd "$ROOT/trainer" && python3 -m pytest -q)
echo "== engine smoke"
bash "$ROOT/scripts/smoke-engine.sh"

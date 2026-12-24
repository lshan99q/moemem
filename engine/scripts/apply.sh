#!/usr/bin/env bash
# 对本地 Strata 源码与 Python server 打 MoEMem 补丁并构建引擎。
set -euo pipefail
SRC=${STRATA_SRC:-/data3/strata-src}
BUILD=${STRATA_BUILD:-/data3/strata-build}
SERVER_DIR=${STRATA_SERVER_DIR:-/home/lshan/.local/share/strata/terminal/0.1.74.4/serve}
PATCH_DIR=$(cd "$(dirname "$0")/.." && pwd)/patches
SERVER_PATCH="$PATCH_DIR/strata-server-moemem.patch"

if [ ! -d "$SRC/engine" ]; then
  echo "ERROR: 找不到 Strata 源码目录 $SRC" >&2
  exit 1
fi

if git -C "$SRC" apply --reverse --check "$PATCH_DIR/moemem-strata.patch" >/dev/null 2>&1; then
  echo "引擎补丁已应用，跳过"
else
  git -C "$SRC" apply "$PATCH_DIR/moemem-strata.patch"
  echo "已应用引擎补丁"
fi

if [ -f "$SERVER_PATCH" ] && [ -f "$SERVER_DIR/server.py" ]; then
  if [ -f "$SERVER_DIR/server.py.bak-moemem" ] && patch -p0 --dry-run "$SERVER_DIR/server.py" < "$SERVER_PATCH" >/dev/null 2>&1; then
    patch -p0 "$SERVER_DIR/server.py" < "$SERVER_PATCH"
    echo "已应用 server.py 补丁"
  else
    echo "server.py 补丁已应用或无法应用（检查 $SERVER_DIR/server.py.bak-moemem）"
  fi
fi

cmake --build "$BUILD" --target strata -j "${JOBS:-$(nproc)}"
echo "构建完成：$BUILD/strata"

#!/usr/bin/env bash
# 重启 DFlash2 服务；CAPTURE=1 时以 capture 模式启动，DISABLE=1 时只采集不应用。
set -euo pipefail
WORK=${DFLASH2_WORK:-/data3/dflash2}
"$WORK/stop-dflash2.sh" || true
sleep 2
if [ "${CAPTURE:-0}" = "1" ]; then
  STRATA_MOEMEM_CAPTURE=1 STRATA_MOEMEM_DISABLE=${DISABLE:-0} "$WORK/start-dflash2.sh"
else
  "$WORK/switch-to-dflash2.sh"
fi
"$WORK/status.sh"

#!/usr/bin/env bash
# proposal04 run A1 (reliable + religious only, same optimizer steps as A2). Start it after the A2 smoke passed;
# P04_RUN_SMOKE=1 runs the smoke first anyway.
set -euo pipefail
cd "$(dirname "$0")/../.."
source bash/experiments/proposal04_common.sh
if [ -z "${FONGBE_RESUME:-}" ] && [ "${P04_RUN_SMOKE:-0}" = "1" ]; then
  p04_smoke
fi
p04_train proposal04_a1

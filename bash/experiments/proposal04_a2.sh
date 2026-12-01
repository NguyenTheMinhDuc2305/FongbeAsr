#!/usr/bin/env bash
# proposal04 run A2 (all labels). A fresh session first runs the mandatory smoke (same audio download) and
# only starts A2 if every gate passes; continuation sessions (FONGBE_RESUME set) go straight to training.
# P04_SKIP_SMOKE=1 skips it (only when a passing smoke report of the same commit exists).
set -euo pipefail
cd "$(dirname "$0")/../.."
source bash/experiments/proposal04_common.sh
if [ -z "${FONGBE_RESUME:-}" ] && [ "${P04_SKIP_SMOKE:-0}" != "1" ]; then
  p04_smoke
fi
p04_train proposal04_a2

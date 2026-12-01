#!/usr/bin/env bash
# proposal04 GPU smoke only (Kaggle 2xT4, real audio): ~100 updates + resume check + one validation.
set -euo pipefail
cd "$(dirname "$0")/../.."
source bash/experiments/proposal04_common.sh
p04_smoke

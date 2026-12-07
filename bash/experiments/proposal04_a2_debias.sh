#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source bash/experiments/proposal04_common.sh
p04_train proposal04_a2_debias

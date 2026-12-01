#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Usage: bash bash/run.sh [experiment]   (default proposal01; see bash/experiments/*.sh)
EXPERIMENT="${1:-proposal01}"
bash "bash/experiments/${EXPERIMENT}.sh"

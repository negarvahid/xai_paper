#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DATA_PATH="${1:-"$ROOT_DIR/Database_Negar.xlsx"}"
SEED="${2:-42}"

python "$ROOT_DIR/working_version.py" --data "$DATA_PATH" --seed "$SEED"


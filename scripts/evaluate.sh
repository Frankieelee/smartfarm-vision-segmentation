#!/bin/bash
# Evaluate K-Fold model
# Usage: ./scripts/evaluate.sh leaf
#        ./scripts/evaluate.sh tray

set -e

TARGET=${1:?Usage: ./scripts/evaluate.sh <leaf|tray>}
CONFIG="configs/${TARGET}.yaml"

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$SCRIPT_DIR"

echo "Evaluating ${TARGET} model with config: ${CONFIG}"
python main.py evaluate --config "$CONFIG" --target "$TARGET"

#!/bin/bash
# Train K-Fold model
# Usage: ./scripts/train.sh leaf
#        ./scripts/train.sh tray

set -e

TARGET=${1:?Usage: ./scripts/train.sh <leaf|tray>}
CONFIG="configs/${TARGET}.yaml"

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$SCRIPT_DIR"

echo "Training ${TARGET} model with config: ${CONFIG}"
python training/train_kfold.py --config "$CONFIG" --target "$TARGET"

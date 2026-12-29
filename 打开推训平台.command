#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
STOREPICK_LAB="$(python3 studio_paths.py)"
export STOREPICK_LAB
if [[ ! -x "$STOREPICK_LAB/.venv/bin/python" || ! -f "$STOREPICK_LAB/runs/first/dpo_slow/stage.json" ]]; then
  echo "请先按照 llm-lab/README.md 准备环境和起点权重。"
  exit 1
fi
exec "$STOREPICK_LAB/.venv/bin/python" serve.py --open "$@"

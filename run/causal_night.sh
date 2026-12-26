#!/usr/bin/env bash
# Qwen, часть C, по очереди на одной карте: остальные слои SAE, сводка по всем 11 слоям, опыт 2. Около часа.
# Запускать после опыта 1 на части C: сводке нужны его результаты.
#
#   GPU=0 bash run/causal_night.sh
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."

SPLIT=C SET=rest LAYERS=13,15,16,17,19,20,22 bash run/causal_ablate.sh
SPLIT=C bash run/causal_selectivity.sh
uv run --frozen python -m causal.metrics --model qwen --out results/causal --tag qwen_C_all \
  --runs data/causal/qwen/ablate_C data/causal/qwen/ablate_C_rest \
  --scores results/causal/scores_qwen.csv results/causal/scores_qwen_rest.csv

#!/usr/bin/env bash
# Шаг 0а: нарезка Pile на части A/B/C/pilot. Только CPU и сеть, GPU не нужен.
#
#   bash run/causal_data.sh                 # полный набор для Qwen1.5-MoE
#   SCALE=0.01 bash run/causal_data.sh      # быстрая проба в отдельную папку
#
# Env: MODEL (qwen | olmoe | gpt-oss), SCALE — множитель объёма, HF_HOME — кэш моделей и данных.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."

MODEL="${MODEL:-qwen}"
SCALE="${SCALE:-1}"
export HF_HOME="${HF_HOME:-$HOME/l.boroday/.hf}"
OUT="data/causal/$MODEL/windows"
[[ "$SCALE" == 1 ]] || OUT="${OUT}_x$SCALE"

uv run --frozen python -m causal.data --model "$MODEL" --scale "$SCALE" --out "$OUT"

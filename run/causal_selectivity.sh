#!/usr/bin/env bash
# Опыт 2: удаление сразу 6 экспертов, важных для домена. Одна карта, около 40 ГБ.
#
#   GPU=0 bash run/causal_selectivity.sh
#
# Env: GPU — индекс карты, обязателен; MODEL; SPLIT; LAYERS; BATCH; DATA; HF_HOME.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."

: "${GPU:?укажи GPU=<индекс свободной карты>}"
MODEL="${MODEL:-qwen}"
SPLIT="${SPLIT:-C}"
SCORES="results/causal/scores_$MODEL.csv"
export HF_HOME="${HF_HOME:-$HOME/l.boroday/.hf}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" TORCH_DEVICE=cuda:0
export PYTORCH_ALLOC_CONF=expandable_segments:True
git ls-files --error-unmatch "$SCORES" >/dev/null && git diff --quiet HEAD -- "$SCORES" ||
  { echo "$SCORES должен быть закоммичен и не изменён: предсказания замораживаются до удалений" >&2; exit 1; }

uv run --frozen python -m causal.selectivity --model "$MODEL" --data "${DATA:-data/causal/$MODEL/windows}" --scores "$SCORES" \
  --out "data/causal/$MODEL/selectivity_$SPLIT" --results results/causal --split "$SPLIT" \
  --batch-size "${BATCH:-64}" ${LAYERS:+--layers "$LAYERS"}

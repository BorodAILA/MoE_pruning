#!/usr/bin/env bash
# Опыт 2: удаление сразу 6 экспертов, важных для домена. Одна карта: Qwen около 40 ГБ, gpt-oss около 51, OLMoE около 18.
# Если памяти на карте не хватает, скрипт ждёт. Готовые слои при повторном запуске не пересчитываются.
#
#   GPU=0 bash run/causal_selectivity.sh
#   GPU=0 MODEL=olmoe bash run/causal_selectivity.sh
#   GPU=0 MODEL=gpt-oss bash run/causal_selectivity.sh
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

case "$MODEL" in olmoe) NEED=25000 ;; gpt-oss) NEED=58000 ;; *) NEED=45000 ;; esac  # МБ, с запасом к измеренному пику
until (( $(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits) >= NEED )); do
  echo "$(date +%T) на карте $GPU меньше $NEED МБ свободно, жду"; sleep 120
done
echo "$(date +%T) $MODEL: избирательность, карта $GPU, commit $(git rev-parse --short HEAD)"

uv run --frozen python -m causal.selectivity --model "$MODEL" --data "${DATA:-data/causal/$MODEL/windows}" --scores "$SCORES" \
  --out "data/causal/$MODEL/selectivity_$SPLIT" --results results/causal --split "$SPLIT" \
  --batch-size "${BATCH:-64}" ${LAYERS:+--layers "$LAYERS"}
echo "$(date +%T) $MODEL: избирательность посчитана"

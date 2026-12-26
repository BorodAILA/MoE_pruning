#!/usr/bin/env bash
# Опыт 1: удаление экспертов по одному и сравнение с замороженными предсказаниями. Одна карта, около 40 ГБ.
# По умолчанию — пилот: слой 21, часть pilot. Прерванный запуск продолжается той же командой.
#
#   GPU=0 bash run/causal_ablate.sh                               # пилот
#   GPU=0 SPLIT=C LAYERS=14,18,21,23 bash run/causal_ablate.sh    # полный опыт, только после решения по пилоту
#   GPU=0 SPLIT=C SET=rest LAYERS=13,15,16,17,19,20,22 bash run/causal_ablate.sh   # остальные слои, свои предсказания и папки
#
# Env: GPU — индекс карты, обязателен; MODEL; SPLIT; LAYERS; SET — отдельная группа слоёв; BATCH; DATA; HF_HOME.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."

: "${GPU:?укажи GPU=<индекс свободной карты>}"
MODEL="${MODEL:-qwen}"
SPLIT="${SPLIT:-pilot}"
LAYERS="${LAYERS:-21}"
DATA="${DATA:-data/causal/$MODEL/windows}"
SET="${SET:+_$SET}"
SCORES="results/causal/scores_$MODEL$SET.csv"
RUNS="data/causal/$MODEL/ablate_$SPLIT$SET"
export HF_HOME="${HF_HOME:-$HOME/l.boroday/.hf}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" TORCH_DEVICE=cuda:0
export PYTORCH_ALLOC_CONF=expandable_segments:True
git ls-files --error-unmatch "$SCORES" >/dev/null && git diff --quiet HEAD -- "$SCORES" ||
  { echo "$SCORES должен быть закоммичен и не изменён: предсказания замораживаются до удалений" >&2; exit 1; }

uv run --frozen python -m causal.ablate --model "$MODEL" --data "$DATA" --out "$RUNS" --split "$SPLIT" \
  --layers "$LAYERS" --batch-size "${BATCH:-64}"
uv run --frozen python -m causal.metrics --model "$MODEL" --runs "$RUNS" --scores "$SCORES" \
  --out results/causal --tag "${MODEL}_$SPLIT$SET"

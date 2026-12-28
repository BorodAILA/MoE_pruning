#!/usr/bin/env bash
# Опыт 4: прунинг Qwen1.5-MoE, доля RATIO (по умолчанию 0.3), слои 13-23, задачи GSM8K и FinQA. Одна карта, от 44 ГБ; чем больше, тем крупнее батч.
# Нужна статистика из run/causal_collect.sh. Готовые прогоны при повторном запуске пропускаются.
# Модель без удаления от доли не зависит: её прогоны берутся из prune_0.3, если они там есть.
#
#   GPU=0 bash run/causal_prune.sh
#   GPU=1 METHODS=load,sae bash run/causal_prune.sh      # часть методов; остальные — на другой карте той же командой
#   GPU=1 RATIO=0.2 bash run/causal_prune.sh             # другая доля
#
# Env: GPU — индекс карты, обязателен; METHODS; RATIO; SAE — папка с layers.N; LIMIT — вопросов на задачу, для пробы; HF_HOME.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."

: "${GPU:?укажи GPU=<индекс свободной карты>}"
RATIO="${RATIO:-0.3}"
SAE="${SAE:-$HOME/f.zakharov/.sae_moe_archive/archive/sae_trainig_2/checkpoints/Qwen1.5_SlimPajama_6B}"   # только чтение
export HF_HOME="${HF_HOME:-$HOME/l.boroday/.hf}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" TORCH_DEVICE=cuda:0
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false

until (( $(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits) >= 44000 )); do
  echo "$(date +%T) на карте $GPU меньше 44 ГБ свободно, жду"; sleep 120
done
OUT="data/causal/qwen/prune_$RATIO${LIMIT:+_try_$LIMIT}"
if [[ -z "${LIMIT:-}" && "$RATIO" != 0.3 ]]; then
  mkdir -p "$OUT"
  for task in finqa_custom gsm8k; do
    done_run="data/causal/qwen/prune_0.3/${task}_none.json"
    if [[ -f "$done_run" && ! -e "$OUT/${task}_none.json" ]]; then cp "$done_run" "$OUT/"; fi
  done
fi
uv run --frozen --extra eval python -m causal.prune --stats data/causal/qwen/stats --sae "$SAE" --ratio "$RATIO" \
  --out "$OUT" --results "results/causal${LIMIT:+/try}" ${LIMIT:+--limit "$LIMIT"} ${METHODS:+--methods "$METHODS"}
echo "прунинг: всё посчитано"

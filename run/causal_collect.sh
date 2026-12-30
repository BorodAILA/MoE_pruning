#!/usr/bin/env bash
# Шаг 0в: статистика экспертов и доменов на частях A и B. Одна карта.
# Для Qwen по умолчанию сразу слои 13-23: кроме опыта 1 они нужны прунингу (опыт 4), второй сбор не понадобится.
#
#   GPU=0 bash run/causal_collect.sh
#
# Env: GPU — индекс карты, обязателен; MODEL; LAYERS; SAE — папка с layers.N; BATCH; DATA; HF_HOME.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."

: "${GPU:?укажи GPU=<индекс свободной карты>}"
MODEL="${MODEL:-qwen}"
[[ "$MODEL" == qwen ]] && LAYERS="${LAYERS:-13-23}"
DATA="${DATA:-data/causal/$MODEL/windows}"
[[ "$MODEL" == qwen ]] && SAE="${SAE:-$HOME/f.zakharov/.sae_moe_archive/archive/sae_trainig_2/checkpoints/Qwen1.5_SlimPajama_6B}"   # только чтение
[[ "$MODEL" == gpt-oss || "$MODEL" == olmoe ]] && SAE="${SAE:-data/causal/$MODEL/sae}"
: "${SAE:?для MODEL=$MODEL укажи SAE=<папка>}"
export HF_HOME="${HF_HOME:-$HOME/l.boroday/.hf}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" TORCH_DEVICE=cuda:0
export PYTORCH_ALLOC_CONF=expandable_segments:True

uv run --frozen python -m causal.collect --model "$MODEL" --data "$DATA" --sae "$SAE" \
  --out "data/causal/$MODEL/stats" --quality "results/causal/sae_quality_$MODEL.csv" \
  --batch-size "${BATCH:-16}" ${LAYERS:+--layers "$LAYERS"}

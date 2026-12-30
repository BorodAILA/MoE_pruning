#!/usr/bin/env bash
# Шаг 0б: обязательные проверки из раздела 6 плана на настоящей модели. Одна карта, около 40 ГБ.
# Нужны окна из run/causal_data.sh. Код возврата 1, если проверка не прошла.
#
#   GPU=0 bash run/causal_checks.sh
#
# Env: GPU — индекс карты, обязателен; MODEL; LAYERS (по умолчанию из плана); SAE — папка с layers.N;
#      WINDOWS — окон на домен; DATA — папка с окнами; HF_HOME.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."

: "${GPU:?укажи GPU=<индекс свободной карты>}"
MODEL="${MODEL:-qwen}"
DATA="${DATA:-data/causal/$MODEL/windows}"
[[ "$MODEL" == qwen ]] && SAE="${SAE:-$HOME/f.zakharov/.sae_moe_archive/archive/sae_trainig_2/checkpoints/Qwen1.5_SlimPajama_6B}"   # только чтение
[[ "$MODEL" == gpt-oss || "$MODEL" == olmoe ]] && SAE="${SAE:-data/causal/$MODEL/sae}"
: "${SAE:?для MODEL=$MODEL укажи SAE=<папка>}"
export HF_HOME="${HF_HOME:-$HOME/l.boroday/.hf}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" TORCH_DEVICE=cuda:0
export PYTORCH_ALLOC_CONF=expandable_segments:True

uv run --frozen python -m causal.checks --model "$MODEL" --data "$DATA" --sae "$SAE" \
  --out "data/causal/$MODEL/checks" --windows "${WINDOWS:-8}" ${LAYERS:+--layers "$LAYERS"}

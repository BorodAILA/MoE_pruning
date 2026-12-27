#!/usr/bin/env bash
# Диагностика gpt-oss: почему SAE плохо восстанавливает активации. Одна карта, около 65 ГБ, несколько минут.
#
#   GPU=0 bash run/causal_diagnose.sh
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
: "${GPU:?укажи GPU=<индекс свободной карты>}"
export HF_HOME="${HF_HOME:-$HOME/l.boroday/.hf}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" TORCH_DEVICE=cuda:0
export PYTORCH_ALLOC_CONF=expandable_segments:True
HERE=data/causal/gpt-oss
uv run --frozen python -m causal.diagnose --data $HERE/windows --sae $HERE/sae --out $HERE/diagnose

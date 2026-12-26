#!/usr/bin/env bash
# Ночная очередь, часть C. На одной карте по очереди: остальные слои SAE у Qwen, опыт 2, сводка по всем 11 слоям. Около часа.
# Одновременно без GPU готовится gpt-oss, лог в logs/gpt_oss_prepare.log.
# Запускать после опыта 1 на части C: сводке нужны его результаты.
#
#   GPU=0 bash run/causal_night.sh
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
: "${GPU:?укажи GPU=<индекс свободной карты>}"
export GPU

bash run/causal_prepare_gpt_oss.sh > logs/gpt_oss_prepare.log 2>&1 &
prepare=$!
trap 'wait $prepare && echo "gpt-oss готов" || echo "gpt-oss: ошибка, см. logs/gpt_oss_prepare.log"' EXIT  # иначе tmux закроется и оборвёт скачивание

# Карта общая: за время ожидания её могли занять
until (( $(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits) >= 45000 )); do
  echo "$(date +%T) на карте $GPU меньше 45 ГБ свободно, жду"; sleep 120
done

SPLIT=C SET=rest LAYERS=13,15,16,17,19,20,22 bash run/causal_ablate.sh
SPLIT=C bash run/causal_selectivity.sh
uv run --frozen python -m causal.metrics --model qwen --out results/causal --tag qwen_C_all \
  --runs data/causal/qwen/ablate_C data/causal/qwen/ablate_C_rest \
  --scores results/causal/scores_qwen.csv results/causal/scores_qwen_rest.csv
echo "ночная очередь закончена"

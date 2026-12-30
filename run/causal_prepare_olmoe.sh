#!/usr/bin/env bash
# Подготовка третьей модели: веса OLMoE-1B-7B-0125 (26 ГБ, хранятся в float32) и нарезка Pile её токенизатором.
# Только сеть, диск и CPU, GPU не нужен. Прерванное скачивание продолжается той же командой.
# SAE сюда не входят: папки layers.2, layers.6, layers.10, layers.14 кладутся в data/causal/olmoe/sae отдельно.
#
#   bash run/causal_prepare_olmoe.sh
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$HOME/l.boroday/.hf}" HF_HUB_DISABLE_PROGRESS_BARS=1

free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
(( free_gb >= 100 )) || { echo "на диске свободно $free_gb ГБ, для общего раздела это мало: ничего не скачиваю" >&2; exit 1; }

uv run --frozen hf download allenai/OLMoE-1B-7B-0125 --include config.json generation_config.json "tokenizer*" special_tokens_map.json "model*"
MODEL=olmoe bash run/causal_data.sh
du -sh data/causal/olmoe "$HF_HOME"
echo "olmoe: подготовка закончена"

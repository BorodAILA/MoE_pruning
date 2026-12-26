#!/usr/bin/env bash
# Подготовка второй модели: веса gpt-oss-20b (14 ГБ), SAE слоёв 3, 7, 11, 15, 19 (15 ГБ), нарезка Pile её токенизатором.
# Только сеть, диск и CPU, GPU не нужен. Прерванное скачивание продолжается той же командой.
#
#   bash run/causal_prepare_gpt_oss.sh
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$HOME/l.boroday/.hf}" HF_HUB_DISABLE_PROGRESS_BARS=1

free_gb=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
(( free_gb >= 100 )) || { echo "на диске свободно $free_gb ГБ, для общего раздела это мало: ничего не скачиваю" >&2; exit 1; }

uv run --frozen hf download openai/gpt-oss-20b --include config.json generation_config.json "tokenizer*" special_tokens_map.json "model*"
uv run --frozen hf download andyrdt/saes-gpt-oss-20b --include "resid_post_layer_*/trainer_0/*" --exclude "resid_post_layer_23/*" \
  --local-dir data/causal/gpt-oss/sae
MODEL=gpt-oss bash run/causal_data.sh
du -sh data/causal/gpt-oss "$HF_HOME"
echo "gpt-oss: подготовка закончена"

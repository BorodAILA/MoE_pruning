#!/usr/bin/env bash
# Опыт 4: прунинг Qwen1.5-MoE, доля RATIO (по умолчанию 0.3), слои 13-23, задачи GSM8K и FinQA. Одна карта, от 44 ГБ; чем больше, тем крупнее батч.
# Нужна статистика из run/causal_collect.sh. Готовые прогоны при повторном запуске пропускаются.
# Модель без удаления от доли не зависит: её прогоны берутся из prune_0.3, если они там есть.
#
#   GPU=0 bash run/causal_prune.sh
#   GPU=1 METHODS=load,sae bash run/causal_prune.sh      # часть методов; остальные — на другой карте той же командой
#   GPU=1 RATIO=0.2 bash run/causal_prune.sh             # другая доля
#   GPU=auto RATIO=0.4 bash run/causal_prune.sh          # карту выбирает скрипт, заново перед каждым методом
#
# Env: GPU — индекс карты или auto, обязателен; METHODS; RATIO; SAE — папка с layers.N; LIMIT — вопросов на задачу, для пробы; HF_HOME.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."

: "${GPU:?укажи GPU=<индекс свободной карты>}"
RATIO="${RATIO:-0.3}"
SAE="${SAE:-$HOME/f.zakharov/.sae_moe_archive/archive/sae_trainig_2/checkpoints/Qwen1.5_SlimPajama_6B}"   # только чтение
export HF_HOME="${HF_HOME:-$HOME/l.boroday/.hf}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID TORCH_DEVICE=cuda:0
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false

OUT="data/causal/qwen/prune_$RATIO${LIMIT:+_try_$LIMIT}"
if [[ -z "${LIMIT:-}" && "$RATIO" != 0.3 ]]; then
  mkdir -p "$OUT"
  for task in finqa_custom gsm8k; do
    done_run="data/causal/qwen/prune_0.3/${task}_none.json"
    if [[ -f "$done_run" && ! -e "$OUT/${task}_none.json" ]]; then cp "$done_run" "$OUT/"; fi
  done
fi

# Наименее загруженная за минуту карта, где всё это время было от 44 ГБ свободно; пусто, если такой нет.
# Карты с загрузкой выше 90% не берём: рядом с такой чужой задачей прогон шёл в 10-15 раз медленнее
pick_card() {
  for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits
    sleep "${SAMPLE:-5}"
  done | awk -F', *' '{ if (!($1 in low) || $2 < low[$1]) low[$1] = $2; load[$1] += $3; n[$1]++ }
    END { for (c in low) if (low[c] >= 44000 && load[c] <= 90 * n[c] && (best == "" || load[c] < load[best] || (load[c] == load[best] && low[c] > low[best]))) best = c; print best }'
}

prune() {  # карта, методы через запятую (пусто — все)
  CUDA_VISIBLE_DEVICES="$1" uv run --frozen --extra eval python -m causal.prune --stats data/causal/qwen/stats --sae "$SAE" --ratio "$RATIO" \
    --out "$OUT" --results "results/causal${LIMIT:+/try}" ${LIMIT:+--limit "$LIMIT"} ${2:+--methods "$2"}
}

if [[ "$GPU" == auto ]]; then
  IFS=, read -ra methods <<< "${METHODS:-none,load,domain_freq,sae,domain_freq_p,random_21,random_3,random_7}"
  for method in "${methods[@]}"; do
    if [[ -f "$OUT/finqa_custom_$method.json" && -f "$OUT/gsm8k_$method.json" ]]; then continue; fi
    for attempt in 1 2 3 4 5; do   # карту могут занять, пока грузится модель
      until card="$(pick_card)"; [[ -n "$card" ]]; do
        echo "$(date '+%F %T') нет карты с 44 ГБ и загрузкой до 90%, жду"; sleep 60
      done
      echo "$(date '+%F %T') $method: карта $card"
      if prune "$card" "$method"; then continue 2; fi
      echo "$(date '+%F %T') $method: попытка $attempt из 5 не удалась"
    done
    exit 1
  done
else
  until (( $(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits) >= 44000 )); do
    echo "$(date +%T) на карте $GPU меньше 44 ГБ свободно, жду"; sleep 120
  done
  prune "$GPU" "${METHODS:-}"
fi
echo "прунинг: всё посчитано"

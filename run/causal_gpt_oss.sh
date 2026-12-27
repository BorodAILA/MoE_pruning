#!/usr/bin/env bash
# Опыт 1 на gpt-oss-20b целиком, на одной карте: проверки раздела 6, сбор статистики, предсказания, удаление экспертов.
# Нужны данные из run/causal_prepare_gpt_oss.sh. Памяти: до 70 ГБ на проверках и сборе, около 55 ГБ на удалении.
#
# Между предсказаниями и удалением скрипт ждёт, пока тот же scores_gpt-oss.csv появится в GitHub:
# предсказания замораживаются до того, как измерен ущерб. Карту он в это время не держит.
# Если проверка не прошла, скрипт останавливается. Готовые шаги при повторном запуске пропускаются.
#
#   GPU=0 bash run/causal_gpt_oss.sh
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
: "${GPU:?укажи GPU=<индекс свободной карты>}"
export GPU MODEL=gpt-oss
HERE=data/causal/gpt-oss
SCORES=results/causal/scores_gpt-oss.csv
BRANCH=origin/feat/causal-profiles

wait_card() {  # карта общая: ждём, пока освободится $1 МБ
  until (( $(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits) >= $1 )); do
    echo "$(date +%T) на карте $GPU меньше $1 МБ свободно, жду"; sleep 120
  done
}

if [[ ! -f $HERE/frozen/scores_gpt-oss.csv ]]; then
  wait_card 70000
  echo "$(date +%T) проверки"
  bash run/causal_checks.sh
  echo "$(date +%T) сбор"
  BATCH="${BATCH:-32}" bash run/causal_collect.sh
  mkdir -p $HERE/frozen
  mv results/causal/sae_quality_gpt-oss.csv $HERE/frozen/   # иначе помешает git pull
  uv run --frozen python -m causal.predict --model gpt-oss --stats $HERE/stats --out $HERE/frozen/scores.tmp.csv
  mv $HERE/frozen/scores.tmp.csv $HERE/frozen/scores_gpt-oss.csv
fi
echo "$(date +%T) предсказания готовы, жду их в GitHub: $(sha256sum < $HERE/frozen/scores_gpt-oss.csv)"
until git fetch -q origin && git show "$BRANCH:$SCORES" 2>/dev/null | cmp -s - $HERE/frozen/scores_gpt-oss.csv; do sleep 60; done
git pull -q --ff-only

wait_card 55000
echo "$(date +%T) удаление экспертов"
SPLIT=C LAYERS=4,8,12,16,20 bash run/causal_ablate.sh
uv run --frozen python -m causal.robustness --damage results/causal/damage_gpt-oss_C.csv --metrics results/causal/metrics_gpt-oss_C.csv \
  --scores $SCORES --out results/causal/robustness_gpt-oss_C.csv
echo "gpt-oss: всё посчитано"

#!/usr/bin/env bash
# Опыт 1 на второй или третьей модели целиком, на одной карте: проверки раздела 6, сбор статистики, предсказания, удаление экспертов.
# Сначала нужна подготовка: run/causal_prepare_gpt_oss.sh или run/causal_prepare_olmoe.sh.
#
# Между предсказаниями и удалением скрипт ждёт, пока тот же scores_<модель>.csv появится в GitHub:
# предсказания замораживаются до того, как измерен ущерб. Карту он в это время не держит.
# Если проверка не прошла, скрипт останавливается. Готовые шаги при повторном запуске пропускаются.
#
#   GPU=0 MODEL=olmoe bash run/causal_model.sh
#   GPU=0 MODEL=gpt-oss bash run/causal_model.sh
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
: "${GPU:?укажи GPU=<индекс свободной карты>}"
: "${MODEL:?укажи MODEL=olmoe или MODEL=gpt-oss}"
case "$MODEL" in  # слои роутеров из плана; сколько МБ должно быть свободно на сборе и на удалении
  gpt-oss) LAYERS=4,8,12,16,20 COLLECT_MB=70000 ABLATE_MB=55000 SAE_FILES=(resid_post_layer_{3,7,11,15,19}/trainer_0/ae.pt) ;;
  olmoe) LAYERS=3,7,11,15 COLLECT_MB=35000 ABLATE_MB=35000 SAE_FILES=(layers.{2,6,10,14}/sae.safetensors) ;;  # оценка с запасом, ещё не измерено
  *) echo "нет настроек для MODEL=$MODEL" >&2; exit 1 ;;
esac
export GPU MODEL
HERE=data/causal/$MODEL
SCORES=results/causal/scores_$MODEL.csv
BRANCH=origin/feat/causal-profiles

wait_card() {  # карта общая: ждём, пока освободится $1 МБ
  until (( $(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits) >= $1 )); do
    echo "$(date +%T) на карте $GPU меньше $1 МБ свободно, жду"; sleep 120
  done
}

if [[ ! -f $HERE/frozen/scores_$MODEL.csv ]]; then
  [[ -f $HERE/windows/windows.npz ]] || { echo "нет $HERE/windows: сначала подготовка модели" >&2; exit 1; }
  for ((i = 0; ; i++)); do  # SAE могут ещё копироваться: ждём до трёх часов
    missing=()
    for file in "${SAE_FILES[@]}"; do [[ -f $HERE/sae/$file ]] || missing+=("$file"); done
    (( ${#missing[@]} )) || break
    (( i < ${SAE_WAIT:-180} )) || { echo "нет SAE в $HERE/sae: ${missing[*]}" >&2; exit 1; }
    echo "$(date +%T) жду SAE: ${missing[*]}"; sleep 60
  done
  wait_card $COLLECT_MB
  echo "$(date +%T) проверки"
  bash run/causal_checks.sh
  echo "$(date +%T) сбор"
  BATCH="${BATCH:-32}" bash run/causal_collect.sh
  mkdir -p "$HERE/frozen"
  mv "results/causal/sae_quality_$MODEL.csv" "$HERE/frozen/"   # иначе помешает git pull
  uv run --frozen python -m causal.predict --model "$MODEL" --stats "$HERE/stats" --out "$HERE/frozen/scores.tmp.csv"
  mv "$HERE/frozen/scores.tmp.csv" "$HERE/frozen/scores_$MODEL.csv"
fi
echo "$(date +%T) предсказания готовы, жду их в GitHub: $(sha256sum < "$HERE/frozen/scores_$MODEL.csv")"
until git fetch -q origin && git show "$BRANCH:$SCORES" 2>/dev/null | cmp -s - "$HERE/frozen/scores_$MODEL.csv"; do sleep 60; done
git pull -q --ff-only

wait_card $ABLATE_MB
echo "$(date +%T) удаление экспертов"
SPLIT=C LAYERS=$LAYERS bash run/causal_ablate.sh
uv run --frozen python -m causal.robustness --damage "results/causal/damage_${MODEL}_C.csv" --metrics "results/causal/metrics_${MODEL}_C.csv" \
  --scores "$SCORES" --out "results/causal/robustness_${MODEL}_C.csv"
echo "$MODEL: всё посчитано"

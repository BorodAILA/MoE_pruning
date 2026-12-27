#!/usr/bin/env bash
# Очередь на прунинг: ждёт, пока в GitHub появится run/causal_prune.sh, и запускает его на одной карте.
# Запуская этот скрипт, ты разрешаешь выполнить код, который ещё не дописан. Он запустит только этот один файл и только один раз.
# Работает в отдельной копии проекта рядом, чтобы не менять код под уже идущими задачами. Не дождался за HOURS часов — выходит.
#
#   GPU=3 bash run/causal_queue_prune.sh
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
: "${GPU:?укажи GPU=<индекс свободной карты>}"
export GPU HF_HOME="${HF_HOME:-$HOME/l.boroday/.hf}"
BRANCH=feat/causal-profiles
MAIN=$PWD
COPY="${COPY:-${MAIN}_prune}"
URL=$(git remote get-url origin)

[[ -d $COPY/.git ]] || git clone -q --branch "$BRANCH" "$URL" "$COPY"
cd "$COPY"
[[ -e data ]] || ln -s "$MAIN/data" data
echo "$(date '+%F %T') жду run/causal_prune.sh в GitHub, не дольше ${HOURS:=6} ч"
deadline=$((SECONDS + HOURS * 3600))
until git pull -q --ff-only && [[ -f run/causal_prune.sh ]]; do
  (( SECONDS < deadline )) || { echo "$(date '+%F %T') код не появился, выхожу: ничего не запускал"; exit 0; }
  sleep "${EVERY:-120}"
done
echo "$(date '+%F %T') запускаю прунинг, commit $(git rev-parse --short HEAD)"
bash run/causal_prune.sh

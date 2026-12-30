"""SAE для OLMoE-1B-7B-0125 авторов RouterInterp: слои 2, 6, 10, 14, TopK, k=32, 32768 признаков, 2.1 ГБ.

Источник — открытый проект W&B moe-interp/routerinterp, версия v0, аккаунт не нужен. Каждый файл сверяется по MD5.
Готовые файлы не скачиваются заново, обрывы продолжаются с того же места. С сервера W&B отвечает 403, поэтому запускать на своём компьютере.

  python run/fetch_olmoe_sae.py data/causal/olmoe/sae
"""

import base64
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

NAME = "layers.2-layers.6-layers.10-layers.14-32-16:v0"
DIGEST = "9184192abaee00dd811bf595cc2954e6"  # вся версия целиком; другая версия — другие SAE
ATTEMPTS = 200
QUERY = '{project(name:"routerinterp",entityName:"moe-interp"){artifact(name:"%s"){digest files(first:50){edges{node{name sizeBytes md5 directUrl}}}}}}' % NAME


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as file:
        while block := file.read(1 << 22):
            digest.update(block)
    return base64.b64encode(digest.digest()).decode()


def artifact() -> dict:
    request = urllib.request.Request("https://api.wandb.ai/graphql", json.dumps({"query": QUERY}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as reply:
        found = json.load(reply)["data"]["project"]["artifact"]
    if found["digest"] != DIGEST:
        raise RuntimeError(f"На W&B другая версия SAE: {found['digest']}")
    return {edge["node"]["name"]: edge["node"] for edge in found["files"]["edges"]}


def fetch(root: Path, node: dict) -> str:
    """Скачивает один файл; после обрыва продолжает с того же места."""
    name, size = node["name"], node["sizeBytes"]
    path = root / name
    if path.exists() and md5(path) == node["md5"]:
        return f"уже есть  {name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    for attempt in range(ATTEMPTS):
        done = partial.stat().st_size if partial.exists() else 0
        if done >= size:
            break
        try:
            if attempt:
                time.sleep(3)
                node = artifact()[name]  # ссылка живёт час
            request = urllib.request.Request(node["directUrl"], headers={"Range": f"bytes={done}-"})
            with urllib.request.urlopen(request, timeout=20) as source, open(partial, "ab") as target:
                if source.status != 206:
                    raise RuntimeError(f"{name}: сервер не умеет продолжать с середины")
                while block := source.read(1 << 18):
                    target.write(block)
        except OSError as error:  # обрыв, таймаут, ошибка HTTP
            print(f"{time.strftime('%T')} {name}: обрыв на {partial.stat().st_size / 2**20 if partial.exists() else 0:.0f} МиБ, продолжаю ({error})", flush=True)
    if partial.stat().st_size != size or md5(partial) != node["md5"]:
        if partial.stat().st_size >= size:
            partial.unlink()  # испорчен, докачивать нечего
        raise RuntimeError(f"{name}: не скачался, запусти ещё раз")
    partial.replace(path)
    return f"скачан    {name}, {size / 2**20:.0f} МиБ, MD5 совпал"


def main() -> None:
    root = Path(sys.argv[1])
    with ThreadPoolExecutor(4) as pool:
        for job in as_completed([pool.submit(fetch, root, node) for node in artifact().values()]):
            print(job.result(), flush=True)
    print("SAE для OLMoE: всё на месте")


if __name__ == "__main__":
    main()

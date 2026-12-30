"""SAE для OLMoE-1B-7B-0125 авторов RouterInterp: слои 2, 6, 10, 14, TopK, k=32, 32768 признаков, 2.1 ГБ.

Источник — открытый проект W&B moe-interp/routerinterp, версия v0, аккаунт не нужен. Каждый файл сверяется по MD5.
Готовые файлы не скачиваются заново. С сервера W&B отвечает 403, поэтому запускать на своём компьютере.

  python run/fetch_olmoe_sae.py data/causal/olmoe/sae
"""

import base64
import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NAME = "layers.2-layers.6-layers.10-layers.14-32-16:v0"
DIGEST = "9184192abaee00dd811bf595cc2954e6"  # вся версия целиком; другая версия — другие SAE
QUERY = '{project(name:"routerinterp",entityName:"moe-interp"){artifact(name:"%s"){digest files(first:50){edges{node{name sizeBytes md5 directUrl}}}}}}' % NAME


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as file:
        while block := file.read(1 << 22):
            digest.update(block)
    return base64.b64encode(digest.digest()).decode()


def fetch(root: Path, node: dict) -> str:
    path = root / node["name"]
    if path.exists() and md5(path) == node["md5"]:
        return f"уже есть  {node['name']}"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with urllib.request.urlopen(node["directUrl"], timeout=60) as source, open(partial, "wb") as target:
        while block := source.read(1 << 20):
            target.write(block)
    if partial.stat().st_size != node["sizeBytes"] or md5(partial) != node["md5"]:
        raise RuntimeError(f"{node['name']}: файл скачан с ошибкой, запусти ещё раз")
    partial.replace(path)
    return f"скачан    {node['name']}, {node['sizeBytes'] / 2**20:.0f} МиБ, MD5 совпал"


def main() -> None:
    root = Path(sys.argv[1])
    request = urllib.request.Request("https://api.wandb.ai/graphql", json.dumps({"query": QUERY}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as reply:
        artifact = json.load(reply)["data"]["project"]["artifact"]
    if artifact["digest"] != DIGEST:
        raise RuntimeError(f"На W&B другая версия SAE: {artifact['digest']}")
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(lambda edge: fetch(root, edge["node"]), artifact["files"]["edges"]):
            print(line, flush=True)
    print("SAE для OLMoE: всё на месте")


if __name__ == "__main__":
    main()

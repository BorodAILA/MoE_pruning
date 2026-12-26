"""Нарезка Pile на непересекающиеся по документам части: A, B, C и pilot.

  A      профили экспертов
  B      профили доменов
  C      измерение ущерба, больше ни для чего
  pilot  проверки и настройка, чтобы не трогать C

Часть и окно документа определяются хешем текста, а не порядком в потоке. Поэтому одинаковые
тексты не попадут в разные части, а увеличение цели только дописывает документы.
Из документа берётся не больше одного окна: иначе 100k токенов ArXiv — это десяток статей.
Короткие документы не склеиваются, а дополняются паддингом.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from causal.models import SPECS
from causal.runinfo import save_run_info

DATASET = "monology/pile-uncopyrighted"
DOMAINS = (
    "Github",
    "DM Mathematics",
    "ArXiv",
    "PubMed Abstracts",
    "FreeLaw",
    "Wikipedia (en)",
    "HackerNews",
    "StackExchange",
)
SPLITS = ("A", "B", "C", "pilot")
# Токенов на домен. A: 5M на все домены поровну.
TARGETS = {"A": 625_000, "B": 200_000, "C": 100_000, "pilot": 100_000}
# Доли документов по частям. Не менять: от них зависит, куда попадёт документ.
SHARES = {"A": 0.55, "B": 0.20, "C": 0.15, "pilot": 0.10}


def assign(text: str, seed: int) -> tuple[str, str, int]:
    """(id документа, часть, случайное число для выбора окна) — функция только текста и seed."""
    digest = hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=24, key=str(seed).encode()).digest()
    doc_id = hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()
    point = int.from_bytes(digest[:8], "big") / 2**64
    edge = 0.0
    for split in SPLITS:
        edge += SHARES[split]
        if point < edge:
            break
    return doc_id, split, int.from_bytes(digest[8:16], "big")


def build_splits(
    stream: Iterable[dict],
    tokenize: Callable[[list[str]], list[list[int]]],
    targets: dict[str, int] = TARGETS,
    window: int = 512,
    min_tokens: int = 64,
    seed: int = 21,
    max_chars: int = 400_000,
    batch: int = 256,
    log: Callable[[str], None] = print,
) -> tuple[list[list[int]], list[dict]]:
    """Набирает окна, пока каждая пара (домен, часть) не достигнет цели."""
    have = {(domain, split): 0 for domain in DOMAINS for split in SPLITS}
    seen: set[str] = set()
    windows: list[list[int]] = []
    docs: list[dict] = []
    pending: list[tuple[dict, str, int]] = []

    def short(domain: str, split: str) -> bool:
        return have[domain, split] < targets[split]

    def flush() -> None:
        if not pending:  # токенизатор HF падает на пустом списке
            return
        for (doc, _, pick), ids in zip(pending, tokenize([text for _, text, _ in pending])):
            if len(ids) < min_tokens or not short(doc["domain"], doc["split"]):
                continue
            start = pick % max(len(ids) // window, 1) * window
            piece = ids[start : start + window]
            have[doc["domain"], doc["split"]] += len(piece)
            windows.append(piece)
            docs.append({**doc, "start": start, "n_tokens": len(piece), "doc_tokens": len(ids)})
        pending.clear()

    index = -1
    for index, row in enumerate(stream):
        if index and index % 100_000 == 0:
            left = {f"{d}/{s}": targets[s] - n for (d, s), n in have.items() if n < targets[s]}
            log(f"{index:,} документов просмотрено, не добрано: {left}")
        domain = row["meta"]["pile_set_name"]
        if (domain, "A") not in have:
            continue
        text = row["text"][:max_chars]
        doc_id, split, pick = assign(text, seed)
        if doc_id in seen or not short(domain, split):
            continue
        seen.add(doc_id)
        pending.append(({"id": doc_id, "index": index, "domain": domain, "split": split}, text, pick))
        if len(pending) == batch:
            flush()
            if not any(short(d, s) for d, s in have):
                break
    flush()

    missing = {f"{d}/{s}": n for (d, s), n in have.items() if n < targets[s]}
    if missing:
        raise RuntimeError(f"Поток кончился после {index + 1:,} документов, не хватило: {missing}")
    return windows, docs


def save_splits(out: Path, windows: list[list[int]], docs: list[dict], window: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ids = np.zeros((len(windows), window), dtype=np.int32)
    for row, piece in enumerate(windows):
        ids[row, : len(piece)] = piece
    np.savez(
        out / "windows.npz",
        input_ids=ids,
        length=np.array([len(piece) for piece in windows], dtype=np.int64),
        domain=np.array([DOMAINS.index(doc["domain"]) for doc in docs], dtype=np.int64),
        split=np.array([SPLITS.index(doc["split"]) for doc in docs], dtype=np.int64),
    )
    with open(out / "docs.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs)


def load_split(path: Path, split: str, limit_per_domain: int | None = None) -> dict[str, np.ndarray]:
    """Окна одной части, длинные вперёд (меньше паддинга в батче); row — строка в docs.jsonl."""
    with np.load(path / "windows.npz") as z:
        data = {key: z[key] for key in z.files}
    rows = np.flatnonzero(data["split"] == SPLITS.index(split))
    if limit_per_domain is not None:
        rows = np.concatenate([rows[data["domain"][rows] == d][:limit_per_domain] for d in range(len(DOMAINS))])
    rows = rows[np.argsort(-data["length"][rows], kind="stable")]
    return {"input_ids": data["input_ids"][rows], "length": data["length"][rows], "domain": data["domain"][rows], "row": rows}


def main() -> None:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=SPECS, default="qwen")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--min-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--scale", type=float, default=1.0, help="множитель всех целей, для быстрой пробы")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(SPECS[args.model].model_id)
    windows, docs = build_splits(
        load_dataset(DATASET, split="train", streaming=True),
        lambda texts: tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"],
        targets={split: int(n * args.scale) for split, n in TARGETS.items()},
        window=args.window,
        min_tokens=args.min_tokens,
        seed=args.seed,
        log=lambda message: print(message, flush=True),
    )
    save_splits(args.out, windows, docs, args.window)
    save_run_info(args.out, args)

    print(f"\n{'домен':<18}{'часть':<7}{'документов':>11}{'токенов':>10}")
    for domain in DOMAINS:
        for split in SPLITS:
            sizes = [doc["n_tokens"] for doc in docs if doc["domain"] == domain and doc["split"] == split]
            print(f"{domain:<18}{split:<7}{len(sizes):>11}{sum(sizes):>10}")


if __name__ == "__main__":
    main()

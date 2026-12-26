import itertools
import random

import numpy as np
import pytest

from causal.data import DOMAINS, SPLITS, build_splits, load_split, save_splits

TARGETS = {"A": 900, "B": 400, "C": 300, "pilot": 200}


def stream(n=8_000, seed=0):
    rng = random.Random(seed)
    for i in range(n):
        words = " ".join(str(rng.randrange(1000)) for _ in range(rng.choice([3, 30, 60, 300])))
        yield {"text": words, "meta": {"pile_set_name": rng.choice([*DOMAINS, "Enron Emails"])}}


def tokenize(texts):
    assert texts  # как у токенизатора HF: пустой список — ошибка
    return [[int(word) for word in text.split()] for text in texts]


def run(rows=None, **kwargs):
    options = {"targets": TARGETS, "window": 50, "min_tokens": 10, "batch": 16, "log": lambda message: None} | kwargs
    return build_splits(stream() if rows is None else rows, tokenize, **options)


def test_targets_reached_without_overshoot_and_documents_disjoint():
    windows, docs = run()
    assert len(windows) == len(docs) == len({doc["id"] for doc in docs})  # одно окно на документ
    for domain, split in itertools.product(DOMAINS, SPLITS):
        total = sum(doc["n_tokens"] for doc in docs if (doc["domain"], doc["split"]) == (domain, split))
        assert TARGETS[split] <= total < TARGETS[split] + 50
    assert all(10 <= len(window) <= 50 for window in windows)


@pytest.mark.parametrize("batch", [1, 16, 256])
def test_batch_size_does_not_break_the_end_of_the_queue(batch):
    windows, _ = run(batch=batch)
    assert windows


def test_window_comes_from_the_document():
    rows = list(stream())
    windows, docs = run(rows)
    for window, doc in zip(windows[:200], docs):
        ids = tokenize([rows[doc["index"]]["text"]])[0]
        assert window == ids[doc["start"] : doc["start"] + 50]
    assert any(doc["start"] > 0 for doc in docs)


def test_deterministic_and_seed_dependent():
    assert run() == run()
    assert run()[1] != run(seed=3)[1]


def test_larger_target_only_adds_documents():
    small = {(doc["id"], doc["split"]) for doc in run()[1]}
    large = {(doc["id"], doc["split"]) for doc in run(targets={**TARGETS, "C": 600})[1]}
    assert small < large


def test_duplicates_are_used_once():
    rows = list(stream())
    _, docs = run(itertools.chain.from_iterable(zip(rows, rows)))
    assert len({doc["id"] for doc in docs}) == len(docs)


def test_too_short_stream_is_an_error():
    with pytest.raises(RuntimeError, match="не хватило"):
        run(stream(100))


def test_save_and_load(tmp_path):
    windows, docs = run()
    save_splits(tmp_path, windows, docs, 50)
    loaded = load_split(tmp_path, "C")
    assert len(loaded["row"]) == sum(doc["split"] == "C" for doc in docs)
    assert (np.diff(loaded["length"]) <= 0).all()
    for i, row in enumerate(loaded["row"]):
        assert docs[row]["split"] == "C"
        assert DOMAINS[loaded["domain"][i]] == docs[row]["domain"]
        assert loaded["input_ids"][i, : loaded["length"][i]].tolist() == windows[row]
    limited = load_split(tmp_path, "C", limit_per_domain=2)
    assert np.bincount(limited["domain"]).tolist() == [2] * len(DOMAINS)

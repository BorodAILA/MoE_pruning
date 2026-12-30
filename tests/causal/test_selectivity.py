import csv
import sys

import numpy as np
import pytest
import torch
from conftest import build

from causal import selectivity
from causal.collect import write_csv
from causal.data import DOMAINS, SPLITS, load_split, save_splits
from causal.models import SPECS, ModelSpec, RouterTap, window_losses
from causal.selectivity import METHODS, TARGETS, choose, run_layer, summarize

E, D = 12, len(DOMAINS)


def make_scores(seed=0):
    rng = np.random.default_rng(seed)
    scores = {name: rng.normal(size=(E, D)) for name in METHODS}
    scores["load"] = np.repeat(rng.random((E, 1)), D, 1)
    return scores


def test_choose_takes_the_best_for_the_domain():
    scores = make_scores()
    sets = choose(scores, 14, 3)
    assert len(sets) == len(TARGETS) * (len(METHODS) + 3)
    for item in sets:
        assert len(set(item["experts"])) == 3
        if item["method"] != "random":
            column = scores[item["method"]][:, item["target"]]
            rest = np.setdiff1d(np.arange(E), item["experts"])
            assert column[item["experts"]].min() >= column[rest].max()
    assert len({tuple(s["experts"]) for s in sets if s["method"] == "load"}) == 1
    pick = lambda items: [s["experts"] for s in items if s["method"] == "random"]  # noqa: E731
    assert pick(sets) == pick(choose(make_scores(5), 14, 3))  # случайные наборы не зависят от предсказаний
    assert pick(sets) != pick(choose(scores, 18, 3))
    assert len({tuple(e) for e in pick(sets)}) > 6


def test_tables_against_loops():
    rng, sets = np.random.default_rng(4), choose(make_scores(), 1, 3)
    domain = rng.permutation(np.repeat(np.arange(D), 15))
    layers = []
    for layer in (1, 2):
        tokens = rng.integers(63, 512, size=len(domain)).astype(float)
        effect = np.where([[d == s["target"] and s["method"] == "sae" for d in domain] for s in sets], 0.05, 0.01)
        base = tokens * 2
        layers.append((layer, sets, {"loss_base": base, "loss_ablated": base + effect * tokens + rng.normal(size=effect.shape) * 0.05,
                                     "n_tokens": tokens, "domain": domain}))
    rows, summary = summarize(layers)
    assert len(rows) == 2 * len(sets)

    def direct(run, i):
        per_domain = [sum(run["loss_ablated"][i, w] - run["loss_base"][w] for w in np.flatnonzero(domain == d))
                      / sum(run["n_tokens"][w] for w in np.flatnonzero(domain == d)) for d in range(D)]
        target = per_domain.pop(sets[i]["target"])
        return target, sum(per_domain) / 7

    for i in (0, 7, len(sets) - 1):
        target, other = direct(layers[1][2], i)
        row = rows[len(sets) + i]
        assert (row["layer"], row["method"]) == (2, sets[i]["method"])
        assert float(row["growth_target"]) == pytest.approx(target)
        assert float(row["growth_other"]) == pytest.approx(other)
    table = {(r["method"], r["metric"]): r for r in summary}
    for method in ("sae", "random"):
        values = [np.subtract(*direct(run, i)) for _, _, run in layers for i, s in enumerate(sets) if s["method"] == method]
        row = table[method, "target_minus_other"]
        assert row["value"] == pytest.approx(np.mean(values))
        assert row["ci_low"] < row["value"] < row["ci_high"]
        assert row["cells"] == 2 * len(TARGETS)
    gap = table["sae minus random", "target_minus_other"]
    assert gap["value"] == pytest.approx(0.04, abs=0.003)
    assert gap["ci_low"] > 0 and gap["better_cells"] == 8
    # Разности p(e|d) считаются на тех же выборках: с sae — ровно обратный знак, с остальными — против прямого счёта
    mirror, back = table["domain_freq_p minus sae", "target_minus_other"], table["sae minus domain_freq_p", "target_minus_other"]
    assert (mirror["value"], mirror["ci_low"], mirror["ci_high"]) == pytest.approx((-back["value"], -back["ci_high"], -back["ci_low"]))
    assert mirror["better_cells"] == 0
    mean = lambda method: np.mean([np.subtract(*direct(run, i)) for _, _, run in layers for i, s in enumerate(sets) if s["method"] == method])  # noqa: E731
    for other in ("hidden", "random"):
        row = table[f"domain_freq_p minus {other}", "target_minus_other"]
        assert row["value"] == pytest.approx(mean("domain_freq_p") - mean(other))
        assert row["ci_low"] < row["value"] < row["ci_high"]
    none = table["load", "target_minus_other"]
    assert abs(none["value"]) < 0.003


def test_command_and_direct_ablation(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(21)
    windows, docs = [], []
    for domain in DOMAINS:
        for split in SPLITS:
            for _ in range(3):
                windows.append(rng.integers(0, 97, size=rng.integers(4, 20)).tolist())
                docs.append({"domain": domain, "split": split})
    save_splits(tmp_path / "windows", windows, docs, 20)
    scores = {layer: make_scores(layer) for layer in (1, 2)}
    write_csv(tmp_path / "scores.csv", [{"model": "qwen", "layer": layer, "expert": e, "domain": DOMAINS[d], "method": name, "score": repr(float(v))}
                                        for layer in scores for name, m in scores[layer].items() for (e, d), v in np.ndenumerate(m)])
    monkeypatch.setenv("TORCH_DEVICE", "cpu")
    monkeypatch.setitem(SPECS, "qwen", ModelSpec("tiny", (1, 2)))
    monkeypatch.setattr(selectivity, "load_model", lambda model_id, device: build("qwen"))
    monkeypatch.setattr(sys, "argv", ["prog", "--data", str(tmp_path / "windows"), "--scores", str(tmp_path / "scores.csv"),
                                      "--out", str(tmp_path / "runs"), "--results", str(tmp_path / "results"), "--split", "pilot", "--batch-size", "5"])
    selectivity.main()
    assert "sae minus random" in capsys.readouterr().out
    rows = list(csv.DictReader(open(tmp_path / "results/selectivity_qwen_pilot.csv", encoding="utf-8")))
    assert len(rows) == 2 * len(TARGETS) * (len(METHODS) + 3)

    model, data, sets = build("qwen"), load_split(tmp_path / "windows", "pilot"), choose(scores[2], 2)
    tap = RouterTap(model, 2)
    with np.load(tmp_path / "runs/layer_02.npz") as z:
        for i in (4, 5, 20):
            for w, length in enumerate(data["length"][:6]):
                ids = torch.from_numpy(data["input_ids"][w : w + 1, :length]).long()
                with tap.ablate(sets[i]["experts"]):
                    loss, _ = window_losses(model, ids, torch.ones_like(ids))
                assert z["loss_ablated"][i, w] == pytest.approx(loss.item(), rel=1e-4)
    before = (tmp_path / "results/selectivity_summary_qwen_pilot.csv").read_text(encoding="utf-8")
    selectivity.main()  # второй запуск берёт готовые слои
    assert "Слой 1: уже посчитан" in capsys.readouterr().out
    assert (tmp_path / "results/selectivity_summary_qwen_pilot.csv").read_text(encoding="utf-8") == before
    other = [{**s, "experts": s["experts"][::-1]} for s in sets]
    with pytest.raises(RuntimeError, match="других данных"):
        run_layer(model, 2, other, data, tmp_path / "runs/layer_02.npz", 5, "cpu")

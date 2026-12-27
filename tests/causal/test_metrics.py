import csv
import sys

import numpy as np
import pytest
from scipy.stats import rankdata, spearmanr

from causal import metrics
from causal.collect import write_csv
from causal.data import DOMAINS
from causal.metrics import compare, damage, damage_per_routed, damage_rows, evaluate, partial_spearman, reliability, spearman, summary
from causal.predict import double_center

E, D, PER_DOMAIN = 30, len(DOMAINS), 40


@pytest.fixture(autouse=True)
def fewer_repeats(monkeypatch):
    monkeypatch.setattr(metrics, "REPEATS", 60)
    monkeypatch.setattr(metrics, "HALVES", 10)


def simulate(noise, seed=21):
    """Настоящий ущерб известен: truth[e, d] на токен домена."""
    rng = np.random.default_rng(seed)
    truth = np.abs(rng.normal(size=(E, D))) * 0.01
    domain = rng.permutation(np.repeat(np.arange(D), PER_DOMAIN))
    tokens = rng.integers(63, 512, size=len(domain)).astype(float)
    base = tokens * 2
    growth = truth[:, domain] * tokens + rng.normal(size=(E, len(domain))) * noise * np.sqrt(tokens)
    routed = rng.integers(1, 60, size=(E, len(domain))).astype(float)
    return truth, {"loss_base": base, "loss_ablated": base + growth, "n_tokens": tokens, "n_routed": routed, "domain": domain, "row": np.arange(len(domain))}


def make_scores(truth, seed=0):
    rng = np.random.default_rng(seed)
    other = lambda: rng.normal(size=truth.shape)  # noqa: E731
    return {"load": np.repeat(rng.random((E, 1)), D, 1), "domain_freq": other(), "hidden": other(), "sae": truth * 100 + other() * 0.3}


def test_damage_against_loops():
    _, run = simulate(0.01)
    total, routed = damage(run), damage_per_routed(run)
    for e, d in [(0, 0), (7, 3), (E - 1, D - 1)]:
        here = [w for w in range(len(run["domain"])) if run["domain"][w] == d]
        growth = sum(run["loss_ablated"][e, w] - run["loss_base"][w] for w in here)
        assert total[e, d] == pytest.approx(growth / sum(run["n_tokens"][w] for w in here))
        assert routed[e, d] == pytest.approx(growth / sum(run["n_routed"][e, w] for w in here))


def test_correlations_against_reference():
    rng = np.random.default_rng(1)
    z = rng.normal(size=300)
    x, y = z + rng.normal(size=300), z + rng.normal(size=300)
    assert spearman(x, y) == pytest.approx(spearmanr(x, y)[0])
    rank = [rankdata(v) for v in (x, y, z)]
    residual = [v - np.polyval(np.polyfit(rank[2], v, 1), rank[2]) for v in rank[:2]]
    assert partial_spearman(x, y, z) == pytest.approx(np.corrcoef(*residual)[0, 1])
    assert abs(partial_spearman(x, y, z)) < spearman(x, y) / 2


def test_reliability_separates_signal_from_noise():
    assert reliability(simulate(0.0)[1])["reliability_centered"].min() > 0.99
    assert abs(reliability(simulate(50.0)[1])["reliability_centered"].mean()) < 0.2


def test_good_predictor_wins_and_bad_ones_do_not():
    truth, run = simulate(0.001)
    rows = {(r["method"], r["metric"]): r for r in evaluate(make_scores(truth), run)}
    sae = rows["sae", "spearman_centered"]
    assert sae["value"] == pytest.approx(spearmanr(double_center(make_scores(truth)["sae"]).ravel(), double_center(damage(run)).ravel())[0])
    assert 0.5 < sae["ci_low"] < sae["value"] < sae["ci_high"]
    assert rows["sae", "p_random"]["value"] == pytest.approx(1 / 61)
    assert rows["domain_freq", "p_random"]["value"] > 0.02
    assert rows["sae", "diff_vs_domain_freq"]["ci_low"] > 0
    assert rows["sae", "partial_given_freq"]["ci_low"] > 0
    assert abs(rows["random", "spearman_centered"]["value"]) < 0.05
    assert ("load", "spearman_centered") not in rows and ("load", "spearman_raw") in rows


def test_duplicate_of_frequency_adds_nothing():
    truth, run = simulate(0.001)
    scores = make_scores(truth)
    scores["domain_freq"] = scores["sae"] + np.random.default_rng(5).normal(size=truth.shape) * 1e-6
    out = compare(scores, damage(run))
    assert abs(out["sae", "diff_vs_domain_freq"]) < 1e-3


def test_summary_over_layers():
    store = []
    for noise, seed in [(1.0, 1), (1.0, 2), (0.001, 3), (0.001, 4)]:
        truth, run = simulate(noise, seed)
        evaluate(make_scores(truth), run, store=store)
    rows = {(r["layer"], r["method"], r["metric"]): r for r in summary(store)}
    key = ("sae", "spearman_centered")
    each = [point[key] for point, _ in store]
    mean, late = rows[("mean", *key)], rows[("late_minus_early", *key)]
    assert mean["value"] == pytest.approx(np.mean(each))
    assert late["value"] == pytest.approx(np.mean(each[2:]) - np.mean(each[:2]))
    assert mean["ci_low"] < mean["value"] < mean["ci_high"]
    assert late["ci_low"] > 0  # в «ранних» слоях ущерб зашумлён
    width = np.mean([np.ptp(np.percentile(samples[key], [2.5, 97.5])) for _, samples in store])
    assert mean["ci_high"] - mean["ci_low"] < width


def test_command(tmp_path, monkeypatch, capsys):
    truth, run = simulate(0.001)
    (tmp_path / "runs").mkdir()
    np.savez(tmp_path / "runs/layer_21.npz", **run)
    write_csv(tmp_path / "scores.csv", [{"model": "qwen", "layer": 21, "expert": e, "domain": DOMAINS[d], "method": name, "score": repr(float(v))}
                                        for name, m in make_scores(truth).items() for (e, d), v in np.ndenumerate(m)])
    argv = ["prog", "--runs", str(tmp_path / "runs"), "--scores", str(tmp_path / "scores.csv"), "--out", str(tmp_path / "out"), "--tag", "t"]
    monkeypatch.setattr(sys, "argv", argv)
    metrics.main()
    assert "Условие плана «D воспроизводится» (не ниже 0.5): да" in capsys.readouterr().out
    rows = list(csv.DictReader(open(tmp_path / "out/damage_t.csv", encoding="utf-8")))
    assert len(rows) == E * D == len(damage_rows("qwen", 21, run))
    row = rows[3 * D + 2]
    assert float(row["loss_ablated"]) - float(row["loss_base"]) == pytest.approx(damage(run)[3, 2], abs=1e-9)
    assert list(csv.DictReader(open(tmp_path / "out/metrics_t.csv", encoding="utf-8")))

    run["loss_ablated"][4] = np.nan
    np.savez(tmp_path / "runs/layer_21.npz", **run)
    with pytest.raises(ValueError, match="не все эксперты"):
        metrics.main()


def test_command_joins_folders(tmp_path, monkeypatch):
    argv = ["prog", "--out", str(tmp_path / "out"), "--tag", "all", "--runs", str(tmp_path / "a"), str(tmp_path / "b"),
            "--scores", str(tmp_path / "a.csv"), str(tmp_path / "b.csv")]
    for name, layers in (("a", (14, 18)), ("b", (13, 15))):
        (tmp_path / name).mkdir()
        rows = []
        for layer in layers:
            truth, run = simulate(0.001, layer)
            np.savez(tmp_path / name / f"layer_{layer}.npz", **run)
            rows += [{"model": "qwen", "layer": layer, "expert": e, "domain": DOMAINS[d], "method": method, "score": repr(float(v))}
                     for method, m in make_scores(truth, layer).items() for (e, d), v in np.ndenumerate(m)]
        write_csv(tmp_path / f"{name}.csv", rows)
    monkeypatch.setattr(sys, "argv", argv)
    metrics.main()
    rows = list(csv.DictReader(open(tmp_path / "out/metrics_all.csv", encoding="utf-8")))
    assert list(dict.fromkeys(row["layer"] for row in rows)) == ["13", "14", "15", "18", "mean", "late_minus_early"]
    value = {(r["layer"], r["method"], r["metric"]): float(r["value"]) for r in rows}
    truth, run = simulate(0.001, 15)
    assert value["15", "sae", "spearman_centered"] == pytest.approx(compare(make_scores(truth, 15), damage(run))["sae", "spearman_centered"])

    np.savez(tmp_path / "b/layer_14.npz", **run)
    with pytest.raises(ValueError, match="нескольких папках"):
        metrics.main()
    (tmp_path / "b/layer_14.npz").unlink()
    monkeypatch.setattr(sys, "argv", argv[:-1])
    with pytest.raises(ValueError, match="слой 13"):
        metrics.main()


def test_partial_many():
    from causal.robustness import partial_many

    def sample(seed):
        rng = np.random.default_rng(seed)
        z, w = rng.normal(size=480), rng.normal(size=480)
        return [metrics.unit_ranks(v) for v in (z + w + rng.normal(size=480), z + w + rng.normal(size=480), z, w)]

    x, y, z, w = sample(0)
    assert partial_many(x, y, [z]) == pytest.approx(metrics.partial(x @ y, x @ z, y @ z))
    draws = [sample(seed) for seed in range(100)]
    linear = np.mean([partial_many(x, y, [z, w]) for x, y, z, w in draws])
    cubic = np.mean([partial_many(x, y, [z, w], 3) for x, y, z, w in draws])
    assert linear > 0.04  # линейный контроль в рангах завышает: связи x и y помимо z и w здесь нет
    assert abs(cubic) < 0.02
    assert np.mean([partial_many(x, y, [z], 3) for x, y, z, _ in draws]) > 0.3  # настоящий вклад w не теряется

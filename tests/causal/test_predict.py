import csv
import sys

import numpy as np
import pytest
from safetensors.numpy import save_file

from causal import predict as module
from causal.data import DOMAINS
from causal.predict import double_center, predict

E, D, H, F, TOP_K = 12, len(DOMAINS), 60, 150, 3


def simulate(seed=21, n=6000, strength=3.0):
    """Токены, у которых вход и признаки зависят от домена, а эксперт e любит домен e % D."""
    rng = np.random.default_rng(seed)
    centers, features = rng.normal(size=(D, H)), rng.random((D, F)) < 0.1
    out = {}
    for split in "AB":
        domain = rng.integers(0, D, n)
        x = centers[domain] + rng.normal(size=(n, H)) + 5
        acts = rng.random((n, F)) * (rng.random((n, F)) < np.where(features[domain], 0.6, 0.05))
        acts[:, 0] = 0  # мёртвый признак
        logits = rng.gumbel(size=(n, E)) + strength * (np.arange(E)[None] % D == domain[:, None])
        chosen = np.zeros((n, E))
        np.put_along_axis(chosen, np.argsort(-logits, 1)[:, :TOP_K], 1, 1)
        onehot = np.eye(D)[domain]
        out[split] = {"domain": domain, "x": x, "acts": acts, "chosen": chosen, "onehot": onehot}
    a, b = out["A"], out["B"]
    stats = {"A_count": a["chosen"].T @ a["onehot"], "A_domain_n": a["onehot"].sum(0), "A_domain_hidden": a["onehot"].T @ a["x"],
             "A_hidden_sum": a["chosen"].T @ a["x"], "A_hidden_cov": a["x"].T @ a["x"], "A_sae_sum": a["chosen"].T @ a["acts"],
             "A_sae_sq": a["chosen"].T @ a["acts"] ** 2, "B_domain_n": b["onehot"].sum(0), "B_domain_hidden": b["onehot"].T @ b["x"],
             "B_domain_sae": b["onehot"].T @ b["acts"]}
    return stats, a, b


def cos(a, b):
    return a @ b / np.linalg.norm(a) / np.linalg.norm(b)


def test_against_definitions_on_raw_tokens():
    stats, a, b = simulate()
    scores = predict(stats)
    mu, live = a["x"].mean(0), a["acts"].std(0) > 0
    sae_mu, sae_std = a["acts"].mean(0)[live], a["acts"].std(0)[live]
    _, _, axes = np.linalg.svd(a["x"] - mu, full_matrices=False)
    for e in range(E):
        mine = a["chosen"][:, e] == 1
        z = (a["acts"][mine][:, live].mean(0) - sae_mu) / sae_std
        best = np.argsort(-z)[:100]
        for d in range(D):
            here = b["domain"] == d
            p_ed, p_e = mine[a["domain"] == d].mean(), mine.mean()
            h_e, h_d = a["x"][mine].mean(0) - mu, b["x"][here].mean(0) - mu
            z_d = (b["acts"][here][:, live].mean(0) - sae_mu) / sae_std
            expected = {"load": p_e, "domain_freq_p": p_ed, "hidden": cos(h_e, h_d), "hidden_pca": cos(axes[:50] @ h_e, axes[:50] @ h_d),
                        "sae": cos(z, z_d), "sae_top100": cos(z[best], z_d[best])}
            for name, value in expected.items():
                assert scores[name][e, d] == pytest.approx(value, abs=1e-6), name
            if p_ed > 0.02:
                assert scores["domain_freq"][e, d] == pytest.approx(np.log(p_ed / p_e), abs=0.05)


def test_planted_preference_is_found():
    scores = predict(simulate()[0])
    for name in set(scores) - {"load"}:
        assert (double_center(scores[name]).argmax(1) == np.arange(E) % D).all(), name
    assert np.ptp(scores["load"], axis=1).max() == 0


def test_double_center_removes_rows_and_columns():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(E, D))
    np.testing.assert_allclose(double_center(m + rng.normal(size=(E, 1)) + rng.normal(size=(1, D))), double_center(m), atol=1e-12)


def test_unused_expert_is_an_error():
    stats, *_ = simulate()
    stats["A_count"][3] = 0
    with pytest.raises(ValueError, match="3"):
        predict(stats)


def test_command_writes_every_cell_once(tmp_path, monkeypatch):
    (tmp_path / "stats").mkdir()
    for layer in (14, 18):
        save_file({k: np.ascontiguousarray(v) for k, v in simulate(layer)[0].items()}, tmp_path / f"stats/layer_{layer}.safetensors")
    out = tmp_path / "scores.csv"
    monkeypatch.setattr(sys, "argv", ["prog", "--stats", str(tmp_path / "stats"), "--out", str(out), "--layers", "14,18"])
    module.main()
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    keys = {(r["layer"], r["expert"], r["domain"], r["method"]) for r in rows}
    assert len(rows) == len(keys) == 2 * E * D * 8
    expected = predict(simulate(18)[0])["sae"][5, 2]
    [value] = [float(r["score"]) for r in rows if (r["layer"], r["expert"], r["domain"], r["method"]) == ("18", "5", DOMAINS[2], "sae")]
    assert value == expected

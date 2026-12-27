"""Разведочная проверка, вне плана: что остаётся от вклада SAE, если строже учесть частоту и шум ущерба. Только CPU.

Частная корреляция score с D (ранги после центрирования) при контроле:
  freq             domain_freq, как в основной метрике
  freq_both        domain_freq и domain_freq_p: частота в обеих формах
  freq_both_hidden обе формы частоты и hidden
  *_cubic          то же, но с кубическим многочленом от контролей
Линейный контроль в рангах завышает результат: если score и D зависят от двух контролей и больше ничем не связаны,
получается около +0.07 вместо нуля (tests/causal/test_metrics.py). Многочлен это убирает, поэтому выводы — по *_cubic.
Каждое число даётся и с поправкой на шум: делится на корень из надёжности D (Спирмен-Браун по половинам документов).
Интервалы — bootstrap по экспертам внутри слоя, 95%.
"""

from __future__ import annotations

import argparse
import csv
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from causal.collect import write_csv
from causal.data import DOMAINS
from causal.metrics import find_scores, unit_ranks
from causal.predict import double_center

CONTROLS = {name + suffix: (names, degree) for suffix, degree in (("", 1), ("_cubic", 3)) for name, names in {
    "freq": ["domain_freq"], "freq_both": ["domain_freq", "domain_freq_p"], "freq_both_hidden": ["domain_freq", "domain_freq_p", "hidden"]}.items()}
METHODS = ("sae", "sae_top100")
REPEATS = 500


def partial_many(x: np.ndarray, y: np.ndarray, controls: list[np.ndarray], degree: int = 1) -> float:
    unit = [z / np.abs(z).max() for z in controls]
    z = np.column_stack([np.prod(term, axis=0) for power in range(degree + 1) for term in combinations_with_replacement(unit, power)
                         if term] + [np.ones(len(x))])
    x, y = (v - z @ np.linalg.lstsq(z, v, rcond=None)[0] for v in (x, y))
    return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))


def layer_values(scores: dict[str, np.ndarray], damage: np.ndarray, pick: np.ndarray) -> list[float]:
    ranks = {name: unit_ranks(double_center(scores[name][pick]).ravel()) for name in (*METHODS, "domain_freq", "domain_freq_p", "hidden")}
    target = unit_ranks(double_center(damage[pick]).ravel())
    return [partial_many(ranks[method], target, [ranks[name] for name in names], degree)
            for method in METHODS for names, degree in CONTROLS.values()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--damage", type=Path, required=True, help="damage_<tag>.csv")
    parser.add_argument("--metrics", type=Path, required=True, help="metrics_<tag>.csv того же запуска")
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    growth: dict[int, dict] = {}
    with open(args.damage, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            growth.setdefault(int(row["layer"]), {})[int(row["expert"]), DOMAINS.index(row["domain"])] = float(row["loss_ablated"]) - float(row["loss_base"])
    with open(args.metrics, encoding="utf-8") as f:
        half = {int(row["layer"]): float(row["value"]) for row in csv.DictReader(f) if row["metric"] == "reliability_centered"}
    layers = sorted(growth)
    damage = {layer: np.array([[cells[e, d] for d in range(len(DOMAINS))] for e in range(len(cells) // len(DOMAINS))]) for layer, cells in growth.items()}
    scores = {layer: find_scores(args.scores, layer) for layer in layers}
    ceiling = np.array([(2 * half[layer] / (1 + half[layer])) ** 0.5 for layer in layers])

    rng = np.random.default_rng(21)
    point = np.array([layer_values(scores[layer], damage[layer], np.arange(len(damage[layer]))) for layer in layers])
    draws = np.array([[layer_values(scores[layer], damage[layer], rng.integers(0, len(damage[layer]), len(damage[layer]))) for layer in layers] for _ in range(REPEATS)])

    side = len(layers) // 2
    weights = {str(layer): np.eye(len(layers))[i] for i, layer in enumerate(layers)}
    weights["mean"] = np.full(len(layers), 1 / len(layers))
    weights["late_minus_early"] = np.array([-1 / side] * side + [0] * (len(layers) - 2 * side) + [1 / side] * side)
    rows = []
    for name, weight in weights.items():
        for corrected in (False, True):
            w = weight / ceiling if corrected else weight
            low, high = np.percentile(np.einsum("l,blk->bk", w, draws), [2.5, 97.5], axis=0)
            for i, (method, control) in enumerate((m, c) for m in METHODS for c in CONTROLS):
                rows.append({"layer": name, "method": method, "control": control, "noise_corrected": int(corrected),
                             "value": float(w @ point[:, i]), "ci_low": low[i], "ci_high": high[i]})
    write_csv(args.out, rows)
    for row in rows:
        if row["layer"] in ("mean", "late_minus_early"):
            print("{layer:<18}{method:<12}{control:<24}{noise_corrected}  {value:+.2f} [{ci_low:+.2f}, {ci_high:+.2f}]".format(**row))


if __name__ == "__main__":
    main()

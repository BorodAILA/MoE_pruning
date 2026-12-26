"""Сравнение предсказаний с ущербом D[e, d] (раздел 8 плана). Только CPU.

D — средний loss на токен домена после удаления эксперта минус до.

  spearman_centered   основная: обе матрицы без средних по строкам и столбцам — угадан ли именно домен
  spearman_raw        без центрирования, здесь участвует и load
  partial_given_freq  центрированный Spearman с D при контроле domain_freq
  diff_vs_<метод>     разность spearman_centered: sae минус бейзлайн, на одних и тех же выборках
  p_random            доля перестановок экспертов (1000), где spearman_centered не ниже настоящего
  *_routed            вне плана: то же, но D на один токен, попавший к эксперту. Обычный D усредняется
                      по всем токенам домена и потому сам зависит от частоты выбора
  reliability_*       корреляция D между случайными половинами документов, среднее и разброс по 100 разбиениям

Интервалы — bootstrap по экспертам, 1000 повторов, 95%.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from causal.collect import write_csv
from causal.data import DOMAINS
from causal.models import SPECS
from causal.predict import double_center

REPEATS = 1000
HALVES = 100


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a, b = rankdata(a), rankdata(b)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def partial_spearman(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> float:
    xy, xz, yz = spearman(x, y), spearman(x, control), spearman(y, control)
    rest = (1 - xz**2) * (1 - yz**2)
    return (xy - xz * yz) / rest**0.5 if rest > 1e-12 else float("nan")


def by_domain(values: np.ndarray, domain: np.ndarray) -> np.ndarray:
    """Сумма по окнам каждого домена: [..., W] -> [..., D]."""
    return values @ np.eye(len(DOMAINS))[domain]


def damage(run: dict[str, np.ndarray], windows: np.ndarray | None = None) -> np.ndarray:
    """D[e, d]; windows — подмножество окон."""
    pick = slice(None) if windows is None else windows
    domain = run["domain"][pick]
    growth = by_domain((run["loss_ablated"] - run["loss_base"])[:, pick], domain)
    return growth / by_domain(run["n_tokens"][pick], domain)


def damage_per_routed(run: dict[str, np.ndarray]) -> np.ndarray:
    growth = by_domain(run["loss_ablated"] - run["loss_base"], run["domain"])
    return growth / np.maximum(by_domain(run["n_routed"], run["domain"]), 1)


def reliability(run: dict[str, np.ndarray], seed: int = 21) -> dict[str, np.ndarray]:
    """Корреляции D между половинами; окно = документ, половины поровну внутри домена."""
    rng = np.random.default_rng(seed)
    out = {"reliability_centered": [], "reliability_raw": []}
    for _ in range(HALVES):
        first = np.zeros(len(run["domain"]), dtype=bool)
        for d in range(len(DOMAINS)):
            rows = rng.permutation(np.flatnonzero(run["domain"] == d))
            first[rows[: len(rows) // 2]] = True
        a, b = damage(run, np.flatnonzero(first)), damage(run, np.flatnonzero(~first))
        out["reliability_centered"].append(spearman(double_center(a).ravel(), double_center(b).ravel()))
        out["reliability_raw"].append(spearman(a.ravel(), b.ravel()))
    return {name: np.array(values) for name, values in out.items()}


def compare(scores: dict[str, np.ndarray], target: np.ndarray, suffix: str = "") -> dict[tuple[str, str], float]:
    """Все точечные метрики {(метод, метрика): значение}."""
    flat = double_center(target).ravel()
    centered = {name: double_center(matrix).ravel() for name, matrix in scores.items() if name != "load"}
    out = {}
    for name, matrix in scores.items():
        out[name, f"spearman_raw{suffix}"] = spearman(matrix.ravel(), target.ravel())
        if name in centered:
            out[name, f"spearman_centered{suffix}"] = spearman(centered[name], flat)
            if not name.startswith("domain_freq"):
                out[name, f"partial_given_freq{suffix}"] = partial_spearman(centered[name], flat, centered["domain_freq"])
    for name in centered:
        if name != "sae":
            out["sae", f"diff_vs_{name}{suffix}"] = out["sae", f"spearman_centered{suffix}"] - out[name, f"spearman_centered{suffix}"]
    return out


def evaluate(scores: dict[str, np.ndarray], run: dict[str, np.ndarray], seed: int = 21) -> list[dict]:
    """Строки metrics.csv для одного слоя."""
    targets = {"": damage(run), "_routed": damage_per_routed(run)}
    point = {key: value for suffix, target in targets.items() for key, value in compare(scores, target, suffix).items()}

    rng, experts = np.random.default_rng(seed), len(targets[""])
    samples = defaultdict(list)
    for _ in range(REPEATS):
        pick = rng.integers(0, experts, experts)
        for suffix, target in targets.items():
            for key, value in compare({name: m[pick] for name, m in scores.items()}, target[pick], suffix).items():
                samples[key].append(value)
    rows = []
    for (method, metric), value in point.items():
        low, high = np.nanpercentile(samples[method, metric], [2.5, 97.5])
        rows.append({"method": method, "metric": metric, "value": value, "ci_low": low, "ci_high": high})

    flat = double_center(targets[""]).ravel()
    for method, matrix in scores.items():
        if method == "load":
            continue
        centered = double_center(matrix)
        null = np.array([spearman(centered[rng.permutation(experts)].ravel(), flat) for _ in range(REPEATS)])
        p = (1 + (null >= point[method, "spearman_centered"]).sum()) / (1 + REPEATS)
        rows.append({"method": method, "metric": "p_random", "value": p, "ci_low": "", "ci_high": ""})
        if method == "sae":
            low, high = np.percentile(null, [2.5, 97.5])
            rows.append({"method": "random", "metric": "spearman_centered", "value": null.mean(), "ci_low": low, "ci_high": high})
    for name, values in reliability(run, seed).items():
        low, high = np.percentile(values, [2.5, 97.5])
        rows.append({"method": "D", "metric": name, "value": values.mean(), "ci_low": low, "ci_high": high})
    return rows


def read_scores(path: Path, layer: int) -> dict[str, np.ndarray]:
    cells = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["layer"]) == layer:
                cells[row["method"]][int(row["expert"]), DOMAINS.index(row["domain"])] = float(row["score"])
    if not cells:
        raise ValueError(f"{path}: нет предсказаний для слоя {layer}")
    out = {}
    for method, values in cells.items():
        matrix = np.full((max(e for e, _ in values) + 1, len(DOMAINS)), np.nan)
        for cell, value in values.items():
            matrix[cell] = value
        if np.isnan(matrix).any():
            raise ValueError(f"{path}: слой {layer}, {method}: не все клетки заполнены")
        out[method] = matrix
    return out


def damage_rows(model: str, layer: int, run: dict[str, np.ndarray]) -> list[dict]:
    tokens = by_domain(run["n_tokens"], run["domain"])
    base = by_domain(run["loss_base"], run["domain"]) / tokens
    ablated, routed = by_domain(run["loss_ablated"], run["domain"]) / tokens, by_domain(run["n_routed"], run["domain"])
    return [{"model": model, "layer": layer, "expert": e, "domain": DOMAINS[d], "loss_base": repr(float(base[d])),
             "loss_ablated": repr(float(value)), "n_tokens": int(tokens[d]), "n_routed": int(routed[e, d])}
            for (e, d), value in np.ndenumerate(ablated)]


def report(layer: int, rows: list[dict]) -> None:
    value = {(row["method"], row["metric"]): row for row in rows}
    def show(method: str, metric: str) -> str:
        row = value.get((method, metric))
        return "—" if row is None else f"{row['value']:.2f} [{row['ci_low']:.2f}, {row['ci_high']:.2f}]"

    print(f"\nСлой {layer}. Ущерб между половинами документов: центрированный {show('D', 'reliability_centered')}, обычный {show('D', 'reliability_raw')}")
    print(f"{'метод':<16}{'центрированный':>22}{'p random':>10}{'обычный':>22}{'сверх частоты':>22}{'на токен эксперта':>22}")
    for method in dict.fromkeys(row["method"] for row in rows):
        if method != "D":
            p = value.get((method, "p_random"))
            print(f"{method:<16}{show(method, 'spearman_centered'):>22}{'' if p is None else format(p['value'], '.3f'):>10}{show(method, 'spearman_raw'):>22}"
                  f"{show(method, 'partial_given_freq'):>22}{show(method, 'spearman_centered_routed'):>22}")
    print(f"sae минус domain_freq: {show('sae', 'diff_vs_domain_freq')}, минус hidden: {show('sae', 'diff_vs_hidden')}")
    stable = value["D", "reliability_centered"]["value"] >= 0.5
    print(f"Условие плана «D воспроизводится» (не ниже 0.5): {'да' if stable else 'нет'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=SPECS, default="qwen")
    parser.add_argument("--runs", type=Path, required=True, help="папка из causal.ablate")
    parser.add_argument("--scores", type=Path, required=True, help="замороженный scores_{model}.csv")
    parser.add_argument("--out", type=Path, required=True, help="папка для damage_<tag>.csv и metrics_<tag>.csv")
    parser.add_argument("--tag", required=True, help="например qwen_pilot")
    args = parser.parse_args()

    damages, metrics = [], []
    for path in sorted(args.runs.glob("layer_??.npz")):
        layer = int(path.stem[-2:])
        with np.load(path) as z:
            run = {key: z[key] for key in z.files}
        if np.isnan(run["loss_ablated"]).any():
            raise ValueError(f"{path}: удалены не все эксперты, сначала закончи causal.ablate")
        rows = evaluate(read_scores(args.scores, layer), run)
        report(layer, rows)
        damages += damage_rows(args.model, layer, run)
        metrics += [{"model": args.model, "layer": layer, **row} for row in rows]
    if not metrics:
        raise FileNotFoundError(f"{args.runs}: нет layer_LL.npz")
    write_csv(args.out / f"damage_{args.tag}.csv", damages)
    write_csv(args.out / f"metrics_{args.tag}.csv", metrics)


if __name__ == "__main__":
    main()

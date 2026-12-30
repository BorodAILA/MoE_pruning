"""Опыт 2: избирательность. Удаляем сразу K экспертов слоя, самых важных для домена по мнению метода.

Для каждого слоя, целевого домена и метода измеряется рост loss на целевом домене и средний рост на остальных.
load для всех доменов выбирает одних и тех же экспертов; random — свой набор для каждого слоя, домена и seed.

  layer_LL.npz                    loss каждого окна по каждому набору, слой целиком; готовый слой не пересчитывается
  selectivity_<tag>.csv           по строке на удаление
  selectivity_summary_<tag>.csv   среднее по парам слой-домен и разности методов (PAIRS), на одних и тех же выборках

Интервалы — bootstrap по документам, 1000 повторов, 95%. better_cells — в скольких парах слой-домен первый метод разности лучше второго.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from causal.ablate import LayerRuns
from causal.collect import load_model, parse_layers, write_csv
from causal.data import DOMAINS, SPLITS, load_split
from causal.metrics import by_domain, find_scores
from causal.models import SPECS
from causal.runinfo import save_run_info

METHODS = ("load", "domain_freq", "domain_freq_p", "hidden", "sae")  # domain_freq_p — вне плана
SEEDS = (21, 3, 7)
PAIRS = [("sae", method) for method in (*METHODS[:-1], "random")] + [("domain_freq_p", method) for method in ("hidden", "sae", "random")]
TARGETS = ("Github", "DM Mathematics", "PubMed Abstracts", "HackerNews")
REMOVE = 6
REPEATS = 1000


def choose(scores: dict[str, np.ndarray], layer: int, k: int = REMOVE) -> list[dict]:
    """Наборы на удаление: {method, seed, target, experts}."""
    sets = []
    for name in TARGETS:
        target = DOMAINS.index(name)
        for method in METHODS:
            top = np.argsort(-scores[method][:, target], kind="stable")[:k]
            sets.append({"method": method, "seed": "", "target": target, "experts": sorted(top.tolist())})
        for seed in SEEDS:
            pick = np.random.default_rng([seed, layer, target]).choice(len(scores["load"]), k, replace=False)
            sets.append({"method": "random", "seed": seed, "target": target, "experts": sorted(pick.tolist())})
    return sets


def run_layer(model, layer: int, sets: list[dict], data: dict[str, np.ndarray], path: Path, batch_size: int, device, log=print) -> dict[str, np.ndarray]:
    """loss окон [наборы, W]; одинаковые наборы считаются один раз."""
    experts = np.array([item["experts"] for item in sets])
    if path.exists():
        with np.load(path) as old:
            if not np.array_equal(old["row"], data["row"]) or not np.array_equal(old["experts"], experts):
                raise RuntimeError(f"{path}: посчитан на других данных или наборах, укажи другую папку --out")
            log(f"Слой {layer}: уже посчитан")
            return {key: old[key] for key in old.files}
    runs, done, started = LayerRuns(model, layer, data, batch_size, device, log), {}, time.time()
    unique = list(dict.fromkeys(tuple(item["experts"]) for item in sets))
    for i, chosen in enumerate(unique, 1):
        done[chosen] = runs.losses(chosen)
        if i % 5 == 0 or i == len(unique):
            log(f"  слой {layer}: наборов {i} из {len(unique)}, {(time.time() - started) / i:.1f} с на набор")
    result = {**runs.base, "loss_ablated": np.array([done[tuple(item["experts"])] for item in sets]), "experts": experts}
    runs.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp.npz")
    np.savez(partial, **result)
    partial.replace(path)
    return result


def split_growth(growth: np.ndarray, targets: np.ndarray) -> dict[str, np.ndarray]:
    """growth [наборы, D, ...] -> рост на целевом домене и средний на остальных, [наборы, ...]."""
    target = growth[np.arange(len(targets)), targets]
    other = (growth.sum(1) - target) / (growth.shape[1] - 1)
    return {"target": target, "other": other, "target_minus_other": target - other}


def bootstrap_growth(run: dict[str, np.ndarray], seed: int = 21) -> np.ndarray:
    """D по выборкам документов внутри домена, [наборы, D, REPEATS]. Одни и те же выборки для всех слоёв и методов."""
    rng, growth, out = np.random.default_rng(seed), run["loss_ablated"] - run["loss_base"], []
    for d in range(len(DOMAINS)):
        here = np.flatnonzero(run["domain"] == d)
        counts = rng.multinomial(len(here), np.full(len(here), 1 / len(here)), size=REPEATS).T.astype(float)
        out.append(growth[:, here] @ counts / (run["n_tokens"][here] @ counts))
    return np.stack(out, 1)


def summarize(layers: list[tuple[int, list[dict], dict[str, np.ndarray]]]) -> tuple[list[dict], list[dict]]:
    """Строки обеих таблиц."""
    rows, cells = [], {}  # cells[метод][(слой, домен)] = [(точка, выборки) по seed]
    for layer, sets, run in layers:
        targets = np.array([item["target"] for item in sets])
        growth = by_domain(run["loss_ablated"] - run["loss_base"], run["domain"]) / by_domain(run["n_tokens"], run["domain"])
        point, draws = split_growth(growth, targets), split_growth(bootstrap_growth(run), targets)
        for i, item in enumerate(sets):
            rows.append({"layer": layer, "target": DOMAINS[item["target"]], "method": item["method"], "seed": item["seed"],
                         "experts": " ".join(map(str, item["experts"])), **{f"growth_{name}": repr(float(value[i])) for name, value in point.items()}})
            cells.setdefault(item["method"], {}).setdefault((layer, item["target"]), []).append(
                ({name: value[i] for name, value in point.items()}, {name: value[i] for name, value in draws.items()}))

    def table(method: str, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Точки [пары] и выборки [пары, REPEATS], среднее по seed."""
        items = [cells[method][key] for key in sorted(cells[method])]
        return (np.array([np.mean([p[name] for p, _ in item]) for item in items]),
                np.array([np.mean([d[name] for _, d in item], axis=0) for item in items]))

    summary = []
    for name in ("target", "other", "target_minus_other"):
        tables = {method: table(method, name) for method in cells}
        for method, (point, draws) in tables.items():
            low, high = np.percentile(draws.mean(0), [2.5, 97.5])
            summary.append({"method": method, "metric": name, "value": point.mean(), "ci_low": low, "ci_high": high, "better_cells": "", "cells": len(point)})
        for first, second in PAIRS:
            gap = tables[first][0] - tables[second][0]
            low, high = np.percentile((tables[first][1] - tables[second][1]).mean(0), [2.5, 97.5])
            summary.append({"method": f"{first} minus {second}", "metric": name, "value": gap.mean(), "ci_low": low, "ci_high": high,
                            "better_cells": int((gap > 0).sum()), "cells": len(gap)})
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=SPECS, default="qwen")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True, help="замороженный scores_{model}.csv")
    parser.add_argument("--out", type=Path, required=True, help="папка для layer_LL.npz")
    parser.add_argument("--results", type=Path, required=True, help="папка для таблиц")
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--layers", type=parse_layers, help="по умолчанию слои опыта 1")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = os.environ.get("TORCH_DEVICE", "cuda:0")
    data, started = load_split(args.data, args.split), time.time()
    sets = {layer: choose(find_scores([args.scores], layer), layer) for layer in args.layers or SPECS[args.model].routers}
    model = load_model(SPECS[args.model].model_id, device)
    layers = [(layer, chosen, run_layer(model, layer, chosen, data, args.out / f"layer_{layer:02d}.npz", args.batch_size, device,
                                        log=lambda message: print(message, flush=True))) for layer, chosen in sets.items()]
    save_run_info(args.out, args, seconds=round(time.time() - started))

    rows, summary = summarize(layers)
    tag = f"{args.model}_{args.split}"
    write_csv(args.results / f"selectivity_{tag}.csv", [{"model": args.model, **row} for row in rows])
    write_csv(args.results / f"selectivity_summary_{tag}.csv", [{"model": args.model, **row} for row in summary])
    print(f"\n{'метод':<26}{'целевой домен':>28}{'остальные':>28}{'разность':>28}{'первый лучше':>14}")
    show = {(row["method"], row["metric"]): row for row in summary}
    for method in dict.fromkeys(row["method"] for row in summary):
        cell = [show[method, name] for name in ("target", "other", "target_minus_other")]
        wins = f"{cell[2]['better_cells']} из {cell[2]['cells']}" if cell[2]["better_cells"] != "" else ""
        print(f"{method:<26}" + "".join(f"{'{value:.4f} [{ci_low:.4f}, {ci_high:.4f}]'.format(**c):>28}" for c in cell) + f"{wins:>14}")


if __name__ == "__main__":
    main()

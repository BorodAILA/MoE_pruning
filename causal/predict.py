"""Предсказания score[эксперт, домен] из статистик causal.collect (раздел 7 плана). Только CPU.

Считаются и коммитятся до удаления экспертов. Часть C здесь не используется.

  load             общая частота выбора, одинакова для всех доменов
  domain_freq      log(p(e|d) / p(e))
  domain_freq_p    p(e|d)
  hidden           косинус средних hidden state эксперта (A) и домена (B), центр — среднее по A
  hidden_pca       то же в 50 главных компонентах токенов части A
  sae              то же на SAE-активациях, признаки делятся на std по A
  sae_top100       то же по 100 признакам эксперта с наибольшим NMD
  sae_freq_extra   вне плана: среднее sae и domain_freq после центрирования и приведения к единичному std

random (перестановка экспертов) считается вместе с метриками, text — отдельный опыт.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from causal.collect import parse_layers, write_csv
from causal.data import DOMAINS
from causal.models import SPECS
from causal.runinfo import save_run_info

PCA_COMPONENTS = 50
TOP_FEATURES = 100


def double_center(matrix: np.ndarray) -> np.ndarray:
    """Вычитает средние по строкам и столбцам: остаётся только «какой домен для какого эксперта»."""
    return matrix - matrix.mean(1, keepdims=True) - matrix.mean(0, keepdims=True) + matrix.mean()


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Косинусы между строками a [E, n] и b [D, n]."""
    norms = np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None]
    return a @ b.T / np.maximum(norms, 1e-12)


def predict(stats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Все предсказатели одного слоя, каждый [E, D]."""
    t = {name: value.astype(np.float64) for name, value in stats.items()}
    count, tokens = t["A_count"], t["A_domain_n"].sum()
    expert_n = count.sum(1)
    top_k = count.sum() / tokens
    if (expert_n == 0).any():
        raise ValueError(f"Эксперты без токенов: {np.flatnonzero(expert_n == 0).tolist()}")

    p_e = expert_n / tokens
    p_ed = count / t["A_domain_n"]
    # 0.5 — поправка на нулевые счётчики, при сотнях тысяч токенов незаметна
    log_ratio = np.log((count + 0.5) / t["A_domain_n"]) - np.log(p_e)[:, None]

    mean = t["A_domain_hidden"].sum(0) / tokens
    expert_h = t["A_hidden_sum"] / expert_n[:, None] - mean
    domain_h = t["B_domain_hidden"] / t["B_domain_n"][:, None] - mean
    covariance = t["A_hidden_cov"] / tokens - np.outer(mean, mean)
    axes = np.linalg.eigh(covariance)[1][:, -PCA_COMPONENTS:]

    # Токен учтён у всех top_k экспертов, поэтому сумма по экспертам / top_k — сумма по токенам
    sae_mean = t["A_sae_sum"].sum(0) / top_k / tokens
    sae_std = np.sqrt(np.maximum(t["A_sae_sq"].sum(0) / top_k / tokens - sae_mean**2, 0))
    alive = sae_std > 0
    expert_z = (t["A_sae_sum"] / expert_n[:, None] - sae_mean)[:, alive] / sae_std[alive]  # это и есть NMD
    domain_z = (t["B_domain_sae"] / t["B_domain_n"][:, None] - sae_mean)[:, alive] / sae_std[alive]
    top = np.argsort(-expert_z, axis=1, kind="stable")[:, :TOP_FEATURES]

    scores = {
        "load": np.repeat(p_e[:, None], count.shape[1], axis=1),
        "domain_freq": log_ratio,
        "domain_freq_p": p_ed,
        "hidden": cosine(expert_h, domain_h),
        "hidden_pca": cosine(expert_h @ axes, domain_h @ axes),
        "sae": cosine(expert_z, domain_z),
        "sae_top100": np.concatenate([cosine(expert_z[e : e + 1, top[e]], domain_z[:, top[e]]) for e in range(len(top))]),
    }
    parts = [double_center(scores[name]) for name in ("sae", "domain_freq")]
    scores["sae_freq_extra"] = sum(part / part.std() for part in parts) / 2
    return scores


def main() -> None:
    from scipy.stats import spearmanr

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=SPECS, default="qwen")
    parser.add_argument("--stats", type=Path, required=True, help="папка из causal.collect")
    parser.add_argument("--out", type=Path, required=True, help="куда писать scores_{model}.csv")
    parser.add_argument("--layers", type=parse_layers, help="по умолчанию слои опыта 1")
    args = parser.parse_args()

    rows, similarity = [], []
    for layer in args.layers or SPECS[args.model].routers:
        scores = predict(load_file(args.stats / f"layer_{layer:02d}.safetensors"))
        for method, matrix in scores.items():
            if not np.isfinite(matrix).all():
                raise ValueError(f"слой {layer}, {method}: не число в предсказаниях")
            rows += [{"model": args.model, "layer": layer, "expert": e, "domain": DOMAINS[d], "method": method, "score": repr(float(value))}
                     for (e, d), value in np.ndenumerate(matrix)]
        centered = {name: double_center(matrix).ravel() for name, matrix in scores.items() if name != "load"}
        similarity.append((layer, {name: spearmanr(value, centered["domain_freq"])[0] for name, value in centered.items()}))
    write_csv(args.out, rows)
    save_run_info(args.stats.parent / "predict", args)

    names = list(similarity[0][1])
    print("Похожесть на domain_freq после центрирования (Spearman), loss здесь не участвует")
    print("слой  " + "".join(f"{re.sub('_extra$', '*', name):>15}" for name in names))
    for layer, values in similarity:
        print(f"{layer:<6}" + "".join(f"{values[name]:>15.3f}" for name in names))
    print(f"{len(rows)} строк -> {args.out}")


if __name__ == "__main__":
    main()

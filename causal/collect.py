"""Шаг 0: суммы и счётчики по экспертам и доменам. Сырые активации не сохраняются.

Для каждого слоя роутера L пишется layer_LL.safetensors (E экспертов, D доменов, F признаков):

  A_count, B_count      [E, D]  сколько токенов домена выбрали эксперта (все top-k)
  A_hidden_sum          [E, d]  сумма hidden_states[L] по токенам эксперта
  A_hidden_cov          [d, d]  сумма x x^T по токенам (для hidden_pca)
  A_sae_sum, A_sae_sq   [E, F]  суммы и суммы квадратов SAE-активаций по токенам эксперта
  {A,B}_domain_n        [D]     число токенов домена
  {A,B}_domain_hidden   [D, d]  сумма hidden_states[L] по токенам домена
  {A,B}_domain_sae      [D, F]  сумма SAE-активаций по токенам домена

Каждый токен учтён у всех top-k экспертов, поэтому сумма по экспертам / top_k = сумма по токенам.
Паддинг не учитывается. Первый токен окна в профили не входит: у него нет loss, а аномально большая
норма, обычная для первой позиции, сместила бы средние (--keep-first-token возвращает его).
Если у модели задан max_norm, так же исключаются и другие токены с огромной нормой, в каждом слое свои.
FVU считается в обоих вариантах: со всеми токенами (fvu) и без исключённых (fvu_no_first).
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import Tensor

from causal.data import DOMAINS, load_split
from causal.models import SPECS, RouterTap, sae_layer
from causal.runinfo import save_run_info
from causal.sae import TopKSae, load_sae


class SplitStats:
    """Накопители одного слоя на одной части данных. Без операций, зависящих от значений."""

    def __init__(self, num_experts: int, num_domains: int, d_model: int, num_latents: int, device, per_expert: bool,
                 max_norm: float | None = None):
        def zeros(*shape: int) -> Tensor:
            return torch.zeros(*shape, dtype=torch.float64, device=device)

        self.num_experts, self.num_domains, self.num_latents = num_experts, num_domains, num_latents
        self.per_expert, self.max_norm = per_expert, max_norm
        self.count = zeros(num_experts * num_domains)
        self.domain_n = zeros(num_domains)
        self.domain_hidden = zeros(num_domains, d_model)
        self.domain_sae = zeros(num_domains * num_latents)
        if per_expert:
            self.hidden_sum = zeros(num_experts, d_model)
            self.hidden_cov = zeros(d_model, d_model)
            self.sae_sum = zeros(num_experts * num_latents)
            self.sae_sq = zeros(num_experts * num_latents)
        self.overflow = zeros(1)  # токены, которым не хватило MAX_ACTIVE признаков (только SAE с порогом)
        self.huge = zeros(1)  # не первые токены с огромной нормой
        # Для FVU группы [первые токены и огромные | остальные] x домены
        self.err = zeros(2 * num_domains)
        self.x_sq = zeros(2 * num_domains)
        self.x_n = zeros(2 * num_domains)
        self.x_sum = zeros(2 * num_domains, d_model)

    def add(self, x: Tensor, selected: Tensor, domain: Tensor, valid: Tensor, first: Tensor, sae: TopKSae, keep_first: bool) -> None:
        """x [n, d], selected [n, top_k], domain [n], valid и first [n] bool."""
        x = x.float()
        acts, latents = sae.encode(x)
        x64 = x.double()
        every = valid.double()
        odd = first
        used = every if keep_first else every * ~first
        if self.max_norm is not None:
            norm = x.norm(dim=1)
            huge = norm > self.max_norm * norm.where(valid & ~first, float("nan")).nanmedian()
            self.huge += (huge & valid & ~first).sum()
            odd, used = first | huge, used * ~(huge & ~first)

        if sae.threshold is not None:
            self.overflow += ((acts > 0).all(1) * used).sum()
        group = domain + self.num_domains * (~odd).long()
        self.err.index_add_(0, group, (x - sae.decode(acts, latents)).double().square().sum(1) * every)
        self.x_sq.index_add_(0, group, x64.square().sum(1) * every)
        self.x_n.index_add_(0, group, every)
        self.x_sum.index_add_(0, group, x64 * every[:, None])

        top_k = selected.shape[1]
        self.count.index_add_(0, (selected * self.num_domains + domain[:, None]).flatten(), used.repeat_interleave(top_k))
        self.domain_n.index_add_(0, domain, used)
        self.domain_hidden.index_add_(0, domain, x64 * used[:, None])
        acts = acts.double() * used[:, None]
        self.domain_sae.index_add_(0, (domain[:, None] * self.num_latents + latents).flatten(), acts.flatten())

        if self.per_expert:
            weighted = x64 * used[:, None]
            self.hidden_cov += (x.T @ weighted.float()).double()
            for rank in range(top_k):
                expert = selected[:, rank]
                self.hidden_sum.index_add_(0, expert, weighted)
                index = (expert[:, None] * self.num_latents + latents).flatten()
                self.sae_sum.index_add_(0, index, acts.flatten())
                self.sae_sq.index_add_(0, index, acts.square().flatten())

    def tensors(self, prefix: str) -> dict[str, Tensor]:
        by_expert, by_domain = (self.num_experts, -1), (self.num_domains, -1)
        out = {
            "count": self.count.view(by_expert),
            "domain_n": self.domain_n,
            "domain_hidden": self.domain_hidden,
            "domain_sae": self.domain_sae.view(by_domain).float(),
        }
        if self.per_expert:
            out |= {
                "hidden_sum": self.hidden_sum,
                "hidden_cov": self.hidden_cov,
                "sae_sum": self.sae_sum.view(by_expert).float(),
                "sae_sq": self.sae_sq.view(by_expert).float(),
            }
        return {f"{prefix}_{name}": tensor.contiguous().cpu() for name, tensor in out.items()}

    def fvu(self, domain: int | None = None, with_first: bool = True) -> tuple[float, int]:
        """Доля необъяснённой дисперсии и число токенов; domain=None — все домены вместе."""
        domains = range(self.num_domains) if domain is None else [domain]
        groups = [d + self.num_domains for d in domains] + ([*domains] if with_first else [])
        n = self.x_n[groups].sum()
        variance = self.x_sq[groups].sum() - self.x_sum[groups].sum(0).square().sum() / n
        return float(self.err[groups].sum() / variance), int(n)


def batches(data: dict[str, np.ndarray], batch_size: int, device) -> Iterator[tuple[Tensor, Tensor, Tensor]]:
    """(input_ids, attention_mask, domain); окна уже отсортированы по длине."""
    for start in range(0, len(data["length"]), batch_size):
        part = slice(start, start + batch_size)
        length = torch.from_numpy(data["length"][part])
        width = int(length.max())
        ids = torch.from_numpy(data["input_ids"][part, :width]).long()
        mask = (torch.arange(width)[None] < length[:, None]).long()
        yield ids.to(device), mask.to(device), torch.from_numpy(data["domain"][part]).to(device)


@torch.no_grad()
def collect_split(model, taps: list[RouterTap], saes: list[TopKSae], data: dict, per_expert: bool, batch_size: int,
                  keep_first: bool = False, chunk: int = 4096, log=lambda message: None, max_norm: float | None = None) -> list[SplitStats]:
    device = saes[0].w_enc.device
    stats = [SplitStats(tap.num_experts, len(DOMAINS), sae.b_dec.shape[0], sae.num_latents, device, per_expert, max_norm)
             for tap, sae in zip(taps, saes)]
    total, done, started = int(data["length"].sum()), 0, time.time()
    for step, (ids, mask, domain) in enumerate(batches(data, batch_size, device)):
        model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        valid = mask.bool().flatten()
        first = (torch.arange(ids.shape[1], device=device) == 0).repeat(ids.shape[0])
        token_domain = domain.repeat_interleave(ids.shape[1])
        for tap, sae, stat in zip(taps, saes, stats):
            hidden = tap.hidden.flatten(0, 1)
            for start in range(0, len(valid), chunk):
                part = slice(start, start + chunk)
                stat.add(hidden[part], tap.selected[part], token_domain[part], valid[part], first[part], sae, keep_first)
        done += int(mask.sum())
        if step % 20 == 0:
            log(f"  {done:,} / {total:,} токенов, {done / (time.time() - started):,.0f} ток/с")
    return stats


def quality_rows(model: str, layer: int, split: str, stat: SplitStats) -> list[dict]:
    rows = []
    for domain in (None, *range(len(DOMAINS))):
        fvu, n = stat.fvu(domain)
        fvu_rest, _ = stat.fvu(domain, with_first=False)
        rows.append({"model": model, "layer": layer, "sae": f"layers.{sae_layer(layer)}", "split": split,
                     "domain": "all" if domain is None else DOMAINS[domain],
                     "fvu": f"{fvu:.4f}", "fvu_no_first": f"{fvu_rest:.4f}", "n_tokens": n})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_layers(text: str) -> list[int]:
    """'14,18' или '13-23'."""
    layers = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        layers += range(int(lo), int(hi or lo) + 1)
    return layers


def load_model(model_id: str, device: str):
    from transformers import AutoConfig, AutoModelForCausalLM, Mxfp4Config
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

    quantization = getattr(AutoConfig.from_pretrained(model_id), "quantization_config", None)
    # gpt-oss хранится в MXFP4: разворачиваем в bf16, иначе нужны ядра triton
    extra = {"quantization_config": Mxfp4Config(dequantize=True)} if quantization else {}
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, **extra).to(device).eval()
    for module in model.modules():
        if isinstance(module, GptOssExperts):
            module.training = True  # цикл по выбранным экспертам; в режиме eval на GPU считаются все 32 для каждого токена
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=SPECS, default="qwen")
    parser.add_argument("--data", type=Path, required=True, help="папка из causal.data")
    parser.add_argument("--sae", type=Path, required=True, help="папка с layers.N (только чтение)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quality", type=Path, required=True, help="куда писать sae_quality.csv")
    parser.add_argument("--layers", type=parse_layers, help="слои роутеров; по умолчанию из плана")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--keep-first-token", action="store_true")
    args = parser.parse_args()

    device = os.environ.get("TORCH_DEVICE", "cuda:0")
    spec = SPECS[args.model]
    layers = args.layers or list(spec.routers)
    started = time.time()
    saes = [load_sae(args.sae, sae_layer(layer), device) for layer in layers]
    model = load_model(spec.model_id, device)
    taps = [RouterTap(model, layer) for layer in layers]

    stats = {}
    for split in ("A", "B"):
        print(f"Часть {split}, слои {layers}", flush=True)
        stats[split] = collect_split(model, taps, saes, load_split(args.data, split), split == "A", args.batch_size,
                                     args.keep_first_token, log=lambda message: print(message, flush=True), max_norm=spec.max_norm)
        if spec.max_norm is not None:
            print("Токенов с огромной нормой, кроме первых: " +
                  ", ".join(f"слой {layer} — {int(stat.huge)}" for layer, stat in zip(layers, stats[split])), flush=True)

    for layer, stat in zip(layers, stats["A"]):
        share = float(stat.overflow / stat.domain_n.sum())
        if share > 0:
            print(f"слой {layer}: у {share:.2%} токенов активных признаков SAE не меньше предела", flush=True)
        if share > 0.01:
            raise RuntimeError("Слишком много токенов упёрлись в MAX_ACTIVE, увеличь его в causal/sae.py")

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, layer in enumerate(layers):
        save_file(stats["A"][i].tensors("A") | stats["B"][i].tensors("B"), args.out / f"layer_{layer:02d}.safetensors",
                  metadata={"top_k": str(taps[i].top_k), "domains": "|".join(DOMAINS)})
        for split in ("A", "B"):
            rows += quality_rows(args.model, layer, split, stats[split][i])
    write_csv(args.quality, rows)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else None
    save_run_info(args.out, args, seconds=round(time.time() - started), peak_memory_gib=peak)

    for row in rows:
        if row["domain"] == "all":
            verdict = "" if float(row["fvu_no_first"]) <= 0.5 else "  <- выше 0.5, слой не использовать"
            print(f"слой {row['layer']} часть {row['split']}: FVU {row['fvu']}, без первого токена {row['fvu_no_first']}{verdict}")


if __name__ == "__main__":
    main()

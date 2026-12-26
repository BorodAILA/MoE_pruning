"""Удаление экспертов по одному и рост loss (опыт 1 и его пилот).

Вход слоя L сохраняется в памяти, для каждого эксперта пересчитываются только слои от L и выше.
До удалений короткий путь сверяется с полным проходом модели.

Для каждого слоя пишется layer_LL.npz (E экспертов, W окон), после каждого эксперта, поэтому
прерванный запуск той же командой продолжается с места остановки:

  loss_base [W], loss_ablated [E, W]   сумма loss по окну
  n_tokens [W]                         число предсказанных токенов
  n_routed [E, W]                      сколько из этих токенов исходная модель отдала эксперту
  domain [W], row [W]                  домен и строка в docs.jsonl
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from causal.collect import batches, load_model, parse_layers
from causal.data import DOMAINS, SPLITS, load_split
from causal.models import SPECS, RouterTap, tail, window_losses
from causal.runinfo import save_run_info


class LayerRuns:
    """Исходный прогон одной части и быстрый пересчёт loss окон после удаления экспертов слоя."""

    @torch.no_grad()
    def __init__(self, model, layer: int, data: dict[str, np.ndarray], batch_size: int, device, log=print):
        self.model, self.layer, self.tap = model, layer, RouterTap(model, layer)
        tap, self.cached, base, tokens, routed = self.tap, [], [], [], []
        for ids, mask, _ in batches(data, batch_size, device):
            loss, n = window_losses(model, ids, mask)
            self.cached.append((ids, mask, tap.hidden))
            base.append(loss)
            tokens.append(n)
            # Позиции, у которых есть loss: все настоящие токены, кроме последнего в окне
            predicts = torch.zeros_like(mask, dtype=torch.float64)
            predicts[:, :-1] = mask[:, 1:]
            window = torch.arange(len(ids), device=device).repeat_interleave(ids.shape[1])
            count = torch.zeros(tap.num_experts * len(ids), dtype=torch.float64, device=device)
            count.index_add_(0, (tap.selected * len(ids) + window[:, None]).flatten(), predicts.flatten().repeat_interleave(tap.top_k))
            routed.append(count.view(tap.num_experts, len(ids)))
        self.base = {
            "loss_base": torch.cat(base).cpu().numpy(),
            "n_tokens": torch.cat(tokens).cpu().numpy(),
            "n_routed": torch.cat(routed, 1).cpu().numpy(),
            "domain": data["domain"],
            "row": data["row"],
        }

        short = np.abs(self.losses([]) - self.base["loss_base"]).max()
        ids, mask, x = self.cached[0]
        with tap.ablate([0]):
            full = window_losses(model, ids, mask)[0]
            with tail(model, layer):
                diff = float((window_losses(model, ids, mask, inputs_embeds=x)[0] - full).abs().max())
        log(f"Слой {layer}: короткий путь против полного, расхождение loss окна: исходная {short:.2e}, с удалением {diff:.2e}")
        if max(short, diff) > 1e-3:
            raise RuntimeError("Короткий путь не совпадает с полным проходом модели")

    @torch.no_grad()
    def losses(self, experts) -> np.ndarray:
        """Сумма loss каждого окна без экспертов `experts`."""
        with self.tap.ablate(experts), tail(self.model, self.layer):
            return torch.cat([window_losses(self.model, ids, mask, inputs_embeds=x)[0] for ids, mask, x in self.cached]).cpu().numpy()

    def close(self) -> None:
        self.tap.close()
        self.cached = []


def ablate_layer(model, layer: int, data: dict[str, np.ndarray], path: Path, batch_size: int, device, log=print) -> dict[str, np.ndarray]:
    runs = LayerRuns(model, layer, data, batch_size, device, log)
    experts = runs.tap.num_experts
    result = {**runs.base, "loss_ablated": np.full((experts, len(data["length"])), np.nan)}

    if path.exists():
        with np.load(path) as old:
            if not np.array_equal(old["row"], result["row"]) or np.abs(old["loss_base"] - result["loss_base"]).max() > 1e-3:
                raise RuntimeError(f"{path}: незаконченный запуск на других данных, укажи другую папку --out")
            result["loss_ablated"] = old["loss_ablated"]
    todo = np.flatnonzero(np.isnan(result["loss_ablated"]).any(1))
    log(f"Слой {layer}: осталось экспертов {len(todo)} из {experts}, исходный loss {result['loss_base'].sum() / result['n_tokens'].sum():.4f}")

    path.parent.mkdir(parents=True, exist_ok=True)
    started, total = time.time(), int(result["n_tokens"].sum())
    for i, expert in enumerate(todo, 1):
        result["loss_ablated"][expert] = runs.losses([int(expert)])
        partial = path.with_suffix(".tmp.npz")
        np.savez(partial, **result)
        partial.replace(path)
        growth = (result["loss_ablated"][expert] - result["loss_base"]).sum() / total
        seconds = (time.time() - started) / i
        log(f"  эксперт {expert:>2}: рост loss {growth:+.5f} | {seconds:.1f} с на эксперта, {total / seconds:,.0f} ток/с, осталось {seconds * (len(todo) - i) / 60:.0f} мин")
    runs.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=SPECS, default="qwen")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True, help="pilot — пилот, C — только финальное измерение")
    parser.add_argument("--layers", type=parse_layers, help="по умолчанию слои опыта 1")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = os.environ.get("TORCH_DEVICE", "cuda:0")
    layers = args.layers or list(SPECS[args.model].routers)
    data = load_split(args.data, args.split)
    print(f"Часть {args.split}: {len(data['length'])} окон, {int((data['length'] - 1).sum()):,} токенов с loss, доменов {len(DOMAINS)}", flush=True)
    model, started = load_model(SPECS[args.model].model_id, device), time.time()
    for layer in layers:
        ablate_layer(model, layer, data, args.out / f"layer_{layer:02d}.npz", args.batch_size, device, log=lambda m: print(m, flush=True))
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else None
    save_run_info(args.out, args, seconds=round(time.time() - started), peak_memory_gib=peak)
    if peak:
        print(f"Пик памяти: {peak:.1f} ГиБ")


if __name__ == "__main__":
    main()

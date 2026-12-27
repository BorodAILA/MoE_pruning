"""Обязательные проверки из раздела 6 плана на настоящей модели, на части pilot.

  routing   номера экспертов совпадают с реальным выбором модели на 100% токенов
  hidden    вход слоя L совпадает с hidden_states[L] (на нём обучен SAE L-1)
  fvu       FVU каждого SAE не выше 0.5; токенов с огромной нормой (huge) не больше одного на тысячу
  identity  маска без удалённых экспертов даёт тот же loss
  ablation  удалённый эксперт не выбран ни разу

Код возврата 1, если хотя бы одна проверка не прошла.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch import Tensor

from causal.collect import batches, collect_split, load_model, parse_layers
from causal.data import load_split
from causal.models import SPECS, RouterTap, sae_layer, window_losses
from causal.runinfo import save_run_info
from causal.sae import load_sae


class ActualRouting:
    """Что модель на самом деле подала экспертам — независимо от того, что посчитал RouterTap."""

    def __init__(self, tap: RouterTap):
        self.tap = tap
        self.router_input: Tensor | None = None
        self.expert_inputs: dict[int, Tensor] = {}
        self.indices: Tensor | None = None
        self._handles = [tap.router.register_forward_pre_hook(self._on_router)]
        if isinstance(tap.block.experts, torch.nn.ModuleList):
            for expert, module in enumerate(tap.block.experts):
                self._handles.append(module.register_forward_pre_hook(
                    lambda _module, args, expert=expert: self.expert_inputs.__setitem__(expert, args[0])))
        else:  # gpt-oss: один модуль на всех экспертов, веса невыбранных равны нулю
            self._handles.append(tap.block.experts.register_forward_pre_hook(self._on_experts, with_kwargs=True))

    def _on_router(self, _module, args):
        self.router_input = args[0]
        self.expert_inputs.clear()

    def _on_experts(self, _module, _args, kwargs):
        self.indices = kwargs["routing_weights"]

    def matched_pairs(self) -> tuple[int, int]:
        """(совпало, всего) пар токен-эксперт в последнем forward."""
        selected = self.tap.selected
        if self.indices is not None:
            chosen = torch.zeros_like(self.indices, dtype=torch.bool).scatter_(1, selected, True)
            return int((chosen & (self.indices != 0)).sum()), selected.numel()
        hidden = self.router_input.reshape(-1, self.router_input.shape[-1])
        matched = 0
        for expert in range(self.tap.num_experts):
            expected = torch.cat([hidden[selected[:, rank] == expert] for rank in range(self.tap.top_k)])
            actual = self.expert_inputs.get(expert, hidden[:0])
            if actual.shape == expected.shape:
                matched += int((actual == expected).all(1).sum())
        return matched, selected.numel()

    def tokens_at(self, experts: list[int]) -> int:
        """Сколько токенов реально обработали эксперты `experts`."""
        if self.indices is not None:
            return int((self.indices[:, experts] != 0).sum())
        return sum(len(self.expert_inputs[expert]) for expert in experts if expert in self.expert_inputs)

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()


@torch.no_grad()
def check_routing(model, taps: list[RouterTap], data: dict, batch_size: int, device) -> dict:
    actual = [ActualRouting(tap) for tap in taps]
    matched, total, hidden_equal = [0] * len(taps), [0] * len(taps), True
    for ids, mask, _ in batches(data, batch_size, device):
        states = model.model(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=True).hidden_states
        for i, tap in enumerate(taps):
            good, pairs = actual[i].matched_pairs()
            matched[i] += good
            total[i] += pairs
            hidden_equal &= torch.equal(states[tap.layer], tap.hidden)
    for item in actual:
        item.close()
    share = {tap.layer: matched[i] / total[i] for i, tap in enumerate(taps)}
    return {"routing": {"ok": matched == total, "share": share}, "hidden": {"ok": bool(hidden_equal)}}


def check_identity(model, layers: list[int], data: dict, batch_size: int, device) -> dict:
    """Модель без единого хука против модели с пустой маской на всех слоях."""
    def losses() -> Tensor:
        return torch.cat([window_losses(model, ids, mask)[0] for ids, mask, _ in batches(data, batch_size, device)])

    tokens, started = int((data["length"] - 1).sum()), time.time()
    original = losses()
    speed = tokens / (time.time() - started)
    taps = [RouterTap(model, layer) for layer in layers]
    contexts = [tap.ablate([]) for tap in taps]
    for context in contexts:
        context.__enter__()
    masked = losses()
    for context in contexts:
        context.__exit__(None, None, None)
    for tap in taps:
        tap.close()
    diff = float((original - masked).abs().max())
    return {"identity": {"ok": diff == 0.0, "max_diff": diff, "mean_loss": float(original.sum() / tokens), "tokens_per_s": round(speed)}}


@torch.no_grad()
def check_ablation(model, taps: list[RouterTap], data: dict, batch_size: int, device, remove: int = 3) -> dict:
    """Удаляет самых загруженных экспертов слоя: на них промах заметнее всего."""
    leaked, removed = {}, {}
    for tap in taps:
        actual = ActualRouting(tap)
        load = torch.zeros(tap.num_experts, device=device)
        for ids, mask, _ in batches(data, batch_size, device):
            model.model(input_ids=ids, attention_mask=mask, use_cache=False)
            load += torch.bincount(tap.selected.flatten(), minlength=tap.num_experts)
        experts = load.topk(remove).indices.tolist()
        tokens = 0
        with tap.ablate(experts):
            for ids, mask, _ in batches(data, batch_size, device):
                model.model(input_ids=ids, attention_mask=mask, use_cache=False)
                tokens += int(torch.isin(tap.selected, torch.tensor(experts, device=device)).sum())
                tokens += actual.tokens_at(experts)
        actual.close()
        leaked[tap.layer], removed[tap.layer] = tokens, experts
    return {"ablation": {"ok": not any(leaked.values()), "leaked_tokens": leaked, "removed": removed}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=SPECS, default="qwen")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sae", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layers", type=parse_layers)
    parser.add_argument("--windows", type=int, default=8, help="окон на домен")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    device = os.environ.get("TORCH_DEVICE", "cuda:0")
    spec = SPECS[args.model]
    layers = args.layers or list(spec.routers)
    data = load_split(args.data, "pilot", args.windows)
    saes = [load_sae(args.sae, sae_layer(layer), device) for layer in layers]
    model = load_model(spec.model_id, device)

    report = check_identity(model, layers, data, args.batch_size, device)
    taps = [RouterTap(model, layer) for layer in layers]
    report |= check_routing(model, taps, data, args.batch_size, device)
    report |= check_ablation(model, taps, data, args.batch_size, device)
    stats = collect_split(model, taps, saes, data, False, args.batch_size, max_norm=spec.max_norm)
    fvu = {tap.layer: {"fvu": round(stat.fvu()[0], 4), "fvu_no_first": round(stat.fvu(with_first=False)[0], 4), "huge": int(stat.huge)}
           for tap, stat in zip(taps, stats)}
    tokens = int(data["length"].sum())
    report["fvu"] = {"ok": all(value["fvu_no_first"] <= 0.5 and value["huge"] <= tokens / 1000 for value in fvu.values()), "layers": fvu}

    save_run_info(args.out, args)
    (args.out / "checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, result in report.items():
        details = ", ".join(f"{key}={value}" for key, value in result.items() if key != "ok")
        print(f"[{'OK' if result['ok'] else 'ОШИБКА'}] {name}: {details}")
    if device.startswith("cuda"):
        print(f"Пик памяти: {torch.cuda.max_memory_allocated() / 2**30:.1f} ГиБ")
    sys.exit(0 if all(result["ok"] for result in report.values()) else 1)


if __name__ == "__main__":
    main()

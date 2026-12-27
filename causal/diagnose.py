"""Диагностика, если проверка FVU не прошла: где именно SAE ошибается и нужен ли модели токен начала текста.

Только часть pilot, эксперты не удаляются. Каждое окно прогоняется дважды: как есть (plain) и с BOS впереди (bos).
Печатается:
  loss       по доменам, на одних и тех же токенах
  FVU        по всем токенам, без первого, без первого и без токенов с огромной нормой; по доменам
  сдвиг      FVU того же SAE на соседних слоях: наименьший обязан быть на своём
  выбросы    токены с нормой больше 10 медиан: сколько, на каких позициях и какие
  модель     продолжения простых фраз, цикл по экспертам против плотной формулы, скорость
Числа по каждому токену сохраняются в tokens_<вариант>.npz.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from causal.collect import batches, load_model, parse_layers
from causal.data import DOMAINS, load_split
from causal.models import SPECS, sae_layer, window_losses
from causal.runinfo import save_run_info
from causal.sae import load_sae

PROMPTS = ("The capital of France is", "2 + 2 =", "def add(a, b):\n    return a +", "Once upon a")
HUGE = 10


def with_bos(data: dict[str, np.ndarray], bos: int) -> dict[str, np.ndarray]:
    first = np.full((len(data["length"]), 1), bos, dtype=data["input_ids"].dtype)
    return {**data, "input_ids": np.concatenate([first, data["input_ids"]], 1), "length": data["length"] + 1}


def fvu(x: torch.Tensor, error: torch.Tensor, keep: torch.Tensor) -> float:
    x = x[keep].double()
    return float(error[keep].sum() / (x - x.mean(0)).square().sum())


@torch.no_grad()
def run(model, saes: dict, data: dict[str, np.ndarray], batch_size: int, device) -> dict:
    """Все настоящие токены подряд: x [слой][T, d], ошибка SAE на слоях L-1, L, L+1, loss предсказания этого токена."""
    x, errors, active = ({layer: [] for layer in saes} for _ in range(3))
    token, position, domain, loss = [], [], [], []
    for ids, mask, dom in batches(data, batch_size, device):
        states = model.model(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=True)
        valid = mask.bool()
        for layer, sae in saes.items():
            row = []
            for shift in (-1, 0, 1):
                h = states.hidden_states[layer + shift][valid].float()
                acts, latents = zip(*(sae.encode(part) for part in h.split(4096)))
                row.append(torch.cat([(part - sae.decode(a, i)).double().square().sum(1) for part, a, i in zip(h.split(4096), acts, latents)]))
                if shift == 0:
                    x[layer].append(h)
                    active[layer].append(torch.cat([(a > 0).sum(1) for a in acts]))
            errors[layer].append(torch.stack(row))
        nll = torch.full(ids.shape, float("nan"), device=device)
        for i in range(len(ids)):
            nll[i, 1:] = F.cross_entropy(model.lm_head(states.last_hidden_state[i, :-1]).float(), ids[i, 1:], reduction="none")
        loss.append(nll[valid])
        token.append(ids[valid])
        position.append(torch.arange(ids.shape[1], device=device).expand_as(ids)[valid])
        domain.append(dom[:, None].expand_as(ids)[valid])
    return {"x": {k: torch.cat(v) for k, v in x.items()}, "error": {k: torch.cat(v, 1) for k, v in errors.items()},
            "active": {k: torch.cat(v) for k, v in active.items()},
            **{name: torch.cat(v) for name, v in (("token", token), ("position", position), ("domain", domain), ("loss", loss))}}


def report(name: str, result: dict, skip: int, decode) -> dict[str, np.ndarray]:
    """skip — сколько первых позиций считать служебными: у bos это сам BOS."""
    position, domain, loss = result["position"], result["domain"], result["loss"]
    scored = position > skip  # одни и те же токены в обоих вариантах
    print(f"\n===== {name}: loss {loss[scored].mean():.3f} | " + ", ".join(f"{d} {loss[scored & (domain == i)].mean():.2f}" for i, d in enumerate(DOMAINS)))
    print(f"{'слой':<6}{'все':>8}{'без 1-го':>10}{'и без огромных':>16}{'сдвиг -1':>10}{'сдвиг +1':>10}{'огромных':>10}{'признаков':>11}   FVU без 1-го по доменам")
    saved = {key: result[key].cpu().numpy() for key in ("token", "position", "domain", "loss")}
    for layer, x in result["x"].items():
        error, norm = result["error"][layer], x.norm(dim=1)
        rest, every = position > 0, torch.ones_like(scored)
        huge = norm > HUGE * norm[rest].median()
        normal = rest & ~huge
        base = [fvu(x, error[1], every), fvu(x, error[1], rest), fvu(x, error[1], normal)]
        shifts = [float(error[i][normal].sum() / error[1][normal].sum()) * base[2] for i in (0, 2)]  # та же дисперсия в знаменателе
        by_domain = " ".join(f"{fvu(x, error[1], rest & (domain == i)):.2f}" for i in range(len(DOMAINS)))
        print(f"{layer:<6}{base[0]:>8.3f}{base[1]:>10.3f}{base[2]:>16.3f}{shifts[0]:>10.3f}{shifts[1]:>10.3f}{int((huge & rest).sum()):>10}"
              f"{float(result['active'][layer][normal].float().mean()):>11.1f}   {by_domain}")
        if (huge & rest).any():
            where = torch.nonzero(huge & rest).flatten()
            top = Counter(decode([int(t)]) for t in result["token"][where]).most_common(6)
            print(f"      огромные не на 1-м месте: позиции {Counter(position[where].tolist()).most_common(6)}, токены {top}, "
                  f"норма до {float(norm[where].max() / norm[normal].median()):.0f} медиан, их доля ошибки {float(error[1][huge & rest].sum() / error[1][rest].sum()):.0%}")
        saved |= {f"norm_{layer}": norm.cpu().numpy(), f"error_{layer}": error.cpu().numpy(), f"active_{layer}": result["active"][layer].cpu().numpy()}
    return saved


@torch.no_grad()
def check_model(model, tokenizer, data: dict[str, np.ndarray], bos: int, device) -> None:
    print("\n===== модель")
    for prompt in PROMPTS:
        ids = torch.tensor([[bos, *tokenizer(prompt, add_special_tokens=False)["input_ids"]]], device=device)
        top = model(input_ids=ids, use_cache=False).logits[0, -1].float().softmax(-1).topk(3)
        print(f"{prompt!r} -> " + ", ".join(f"{tokenizer.decode([int(i)])!r} {p:.2f}" for p, i in zip(top.values, top.indices)))
    ids, mask, _ = next(batches(data, 2, device))
    loop, n = window_losses(model, ids, mask)
    experts = [layer.mlp.experts for layer in model.model.layers if hasattr(layer.mlp, "router")]
    for module in experts:
        module.training = False
    dense, _ = window_losses(model, ids, mask)
    for module in experts:
        module.training = True
    print(f"цикл по экспертам против плотной формулы: средний loss {float(loop.sum() / n.sum()):.4f} и {float(dense.sum() / n.sum()):.4f}")
    for attempt in range(2):
        ids, mask, _ = next(batches(data, 64, device))
        started = time.time()
        loss, _ = window_losses(model, ids, mask)
        float(loss.sum())
        speed = int(mask.sum()) / (time.time() - started)
    print(f"скорость полного прохода, батч {len(ids)}: {speed:,.0f} ток/с")


def main() -> None:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=SPECS, default="gpt-oss")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sae", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layers", type=parse_layers)
    parser.add_argument("--windows", type=int, default=8, help="окон на домен")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = os.environ.get("TORCH_DEVICE", "cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(SPECS[args.model].model_id)
    bos = tokenizer.bos_token_id
    print(f"BOS: {tokenizer.bos_token!r} = {bos}")
    data = load_split(args.data, "pilot", args.windows)
    model = load_model(SPECS[args.model].model_id, device)
    check_model(model, tokenizer, with_bos(data, bos), bos, device)
    saes = {layer: load_sae(args.sae, sae_layer(layer), device) for layer in args.layers or SPECS[args.model].routers}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, windows, skip in (("plain", data, 0), ("bos", with_bos(data, bos), 1)):
        saved = report(name, run(model, saes, windows, args.batch_size, device), skip, tokenizer.decode)
        np.savez(args.out / f"tokens_{name}.npz", **saved)
    save_run_info(args.out, args)


if __name__ == "__main__":
    main()

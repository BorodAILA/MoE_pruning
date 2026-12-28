"""Модели плана, съём решения роутера и удаление экспертов на уровне роутера.

Решение роутера снимается хуком внутри forward, поэтому совпадает с тем, что модель
использовала на самом деле: после attention и layernorm, все top-k экспертов.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelSpec:
    """Модель и слои роутеров (нумерация с нуля). SAE слоя L обучен на выходе слоя L-1.

    max_norm: токены, у которых норма активации больше max_norm медиан, не входят в профили этого слоя.
    """

    model_id: str
    routers: tuple[int, ...]
    max_norm: float | None = None


SPECS = {
    "qwen": ModelSpec("Qwen/Qwen1.5-MoE-A2.7B", (14, 18, 21, 23)),
    "olmoe": ModelSpec("allenai/OLMoE-1B-7B-0125", (3, 7, 11, 15)),
    # Огромная норма обычно только у первого токена окна, но у gpt-oss изредка переходит на второй. SAE таких не видел:
    # авторы убирали из обучения первую позицию. У остальных токенов норма не больше 2 медиан, у этих — от 14
    "gpt-oss": ModelSpec("openai/gpt-oss-20b", (4, 8, 12, 16, 20), max_norm=10),
}


def sae_layer(router_layer: int) -> int:
    """Номер SAE, чьё пространство совпадает со входом слоя `router_layer`."""
    if router_layer < 1:
        raise ValueError("Для роутера слоя 0 нет SAE предыдущего слоя")
    return router_layer - 1


class RouterTap:
    """Хуки на один MoE-слой.

    После каждого forward доступны:
      hidden   — вход слоя L (= hidden_states[L]), [batch, seq, d];
      selected — выбранные эксперты, [batch * seq, top_k].
    """

    def __init__(self, model: nn.Module, layer: int, keep_hidden: bool = True):
        decoder_layer = model.model.layers[layer]
        block = decoder_layer.mlp
        self.layer = layer
        self.block = block
        self.hidden: Tensor | None = None
        self.selected: Tensor | None = None
        self._mask: Tensor | None = None

        if hasattr(block, "gate"):  # Qwen2-MoE, OLMoE: gate отдаёт логиты, top-k считает блок
            self.router = block.gate
            self.num_experts = block.num_experts
            self.top_k = block.top_k
            hook = self._on_gate
        elif hasattr(block, "router"):  # gpt-oss: роутер сам отдаёт scores и indices
            self.router = block.router
            self.num_experts = block.router.num_experts
            self.top_k = block.router.top_k
            hook = self._on_topk_router
        else:
            raise TypeError(f"Слой {layer}: не MoE-блок ({type(block).__name__})")

        self._handles = [self.router.register_forward_hook(hook)]
        if keep_hidden:  # на длинных подсказках вход каждого слоя — лишние полгигабайта
            self._handles.append(decoder_layer.register_forward_pre_hook(self._on_layer_input))

    def _on_layer_input(self, _module, args):
        self.hidden = args[0]

    def _on_gate(self, _module, _args, logits):
        if self._mask is not None:
            logits = logits.masked_fill(self._mask, float("-inf"))
        # Те же операции над тем же тензором, что и в блоке, иначе ничьи в bf16 разойдутся.
        weights = F.softmax(logits, dim=1, dtype=torch.float)
        self.selected = torch.topk(weights, self.top_k, dim=-1).indices
        return logits

    def _on_topk_router(self, module, args, output):
        if self._mask is not None:
            hidden = args[0].reshape(-1, module.hidden_dim)
            logits = F.linear(hidden, module.weight, module.bias).masked_fill(self._mask, float("-inf"))
            values, indices = torch.topk(logits, self.top_k, dim=-1)
            values = F.softmax(values, dim=1, dtype=values.dtype)
            output = (torch.zeros_like(logits).scatter_(1, indices, values), indices)
        self.selected = output[1]
        return output

    @contextmanager
    def ablate(self, experts: Iterable[int]) -> Iterator[None]:
        """Удаляет экспертов: логит -inf до softmax и top-k. Пустой список — маска без удалений."""
        ids = sorted(set(experts))
        if ids and not 0 <= ids[0] <= ids[-1] < self.num_experts:
            raise ValueError(f"Эксперты вне диапазона 0..{self.num_experts - 1}: {ids}")
        if self.num_experts - len(ids) < self.top_k:
            raise ValueError(f"После удаления {len(ids)} экспертов не набрать top-{self.top_k}")
        mask = torch.zeros(1, self.num_experts, dtype=torch.bool)
        mask[0, ids] = True
        self._mask = mask.to(self.router.weight.device)
        try:
            yield
        finally:
            self._mask = None

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self.hidden = self.selected = None


@contextmanager
def tail(model: nn.Module, layer: int) -> Iterator[None]:
    """Оставляет в модели только слои от `layer` до последнего: на вход идёт hidden_states[layer]."""
    layers = model.model.layers
    model.model.layers = layers[layer:]
    try:
        yield
    finally:
        model.model.layers = layers


@torch.no_grad()
def window_losses(model: nn.Module, input_ids: Tensor, attention_mask: Tensor, chunk: int = 4,
                  inputs_embeds: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Сумма loss и число предсказанных токенов по каждому окну (паддинг справа).

    inputs_embeds подаётся вместо эмбеддингов — вместе с tail() это пересчёт только последних слоёв.
    """
    source = {"input_ids": input_ids} if inputs_embeds is None else {"inputs_embeds": inputs_embeds}
    hidden = model.model(**source, attention_mask=attention_mask, use_cache=False).last_hidden_state
    valid = attention_mask[:, 1:].to(torch.float64)
    sums = []
    for start in range(0, input_ids.shape[0], chunk):
        part = slice(start, start + chunk)
        logits = model.lm_head(hidden[part, :-1]).float()
        loss = F.cross_entropy(logits.flatten(0, 1), input_ids[part, 1:].flatten(), reduction="none")
        sums.append((loss.view(logits.shape[:2]).double() * valid[part]).sum(1))
    return torch.cat(sums), valid.sum(1)

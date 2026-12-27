"""SAE только для инференса, два формата:

  layers.N/                        TopK из eai-sparsify (cfg.json + sae.safetensors): ровно k признаков на токен
  resid_post_layer_N/trainer_0/    BatchTopK из dictionary_learning (config.json + ae.pt): признаки выше порога,
                                   в среднем k на токен; храним до MAX_ACTIVE самых сильных
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import Tensor


MAX_ACTIVE = 512


class TopKSae:
    def __init__(self, w_enc: Tensor, b_enc: Tensor, w_dec: Tensor, b_dec: Tensor, k: int, threshold: float | None = None):
        self.w_enc, self.b_enc, self.w_dec, self.b_dec, self.k, self.threshold = w_enc, b_enc, w_dec, b_dec, k, threshold

    @property
    def num_latents(self) -> int:
        return self.w_enc.shape[0]

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device) -> "TopKSae":
        path = Path(path)
        cfg = json.loads((path / "cfg.json").read_text())
        unsupported = {key: cfg.get(key) for key in ("transcode", "skip_connection") if cfg.get(key)}
        if cfg.get("activation", "topk") != "topk" or unsupported:
            raise ValueError(f"{path}: поддерживается только обычный TopK SAE, в конфиге {cfg}")
        w = load_file(path / "sae.safetensors", device=str(device))
        return cls(w["encoder.weight"].float(), w["encoder.bias"].float(), w["W_dec"].float(), w["b_dec"].float(), cfg["k"])

    @classmethod
    def load_batch_topk(cls, path: str | Path, device: str | torch.device) -> "TopKSae":
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())["trainer"]
        w = torch.load(path / "ae.pt", map_location=str(device), weights_only=True)
        threshold = float(w["threshold"])
        if cfg["dict_class"] != "BatchTopKSAE" or int(w["k"]) != cfg["k"] or threshold < 0:
            raise ValueError(f"{path}: ожидался обученный BatchTopK SAE, в конфиге {cfg}, порог {threshold}")
        return cls(w["encoder.weight"].float(), w["encoder.bias"].float(), w["decoder.weight"].float().T.contiguous(), w["b_dec"].float(),
                   min(MAX_ACTIVE, cfg["dict_size"]), threshold)

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Активации после TopK или порога и номера признаков, оба [n, k]; не прошедшие порог равны нулю."""
        pre = F.relu(F.linear(x.float() - self.b_dec, self.w_enc, self.b_enc))
        top = pre.topk(self.k, dim=-1, sorted=False)
        values = top.values if self.threshold is None else top.values * (top.values > self.threshold)
        return values, top.indices

    def decode(self, acts: Tensor, indices: Tensor) -> Tensor:
        return F.embedding_bag(indices, self.w_dec, per_sample_weights=acts, mode="sum") + self.b_dec


def load_sae(root: str | Path, layer: int, device: str | torch.device) -> TopKSae:
    """SAE, обученный на выходе слоя `layer`, в том формате, который лежит в папке."""
    batch_topk = Path(root) / f"resid_post_layer_{layer}" / "trainer_0"
    return TopKSae.load_batch_topk(batch_topk, device) if batch_topk.is_dir() else TopKSae.load(Path(root) / f"layers.{layer}", device)

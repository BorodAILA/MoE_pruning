"""TopK SAE в формате eai-sparsify (cfg.json + sae.safetensors), только для инференса."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import Tensor


class TopKSae:
    def __init__(self, w_enc: Tensor, b_enc: Tensor, w_dec: Tensor, b_dec: Tensor, k: int):
        self.w_enc, self.b_enc, self.w_dec, self.b_dec, self.k = w_enc, b_enc, w_dec, b_dec, k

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

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Активации после TopK и номера признаков, оба [n, k]."""
        pre = F.relu(F.linear(x.float() - self.b_dec, self.w_enc, self.b_enc))
        top = pre.topk(self.k, dim=-1, sorted=False)
        return top.values, top.indices

    def decode(self, acts: Tensor, indices: Tensor) -> Tensor:
        return F.embedding_bag(indices, self.w_dec, per_sample_weights=acts, mode="sum") + self.b_dec

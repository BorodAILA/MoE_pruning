"""Команды checks и collect целиком: от файлов на диске до отчётов, на крошечной модели и CPU."""

import csv
import json
import sys

import numpy as np
import pytest
import torch
from conftest import build
from safetensors.torch import load_file, save_file

from causal import ablate, checks, collect
from causal.data import DOMAINS, SPLITS, load_split, save_splits
from causal.models import SPECS, ModelSpec

LATENTS = 40


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    rng = np.random.default_rng(21)
    windows, docs = [], []
    for domain in DOMAINS:
        for split in SPLITS:
            for _ in range(3):
                windows.append(rng.integers(0, 97, size=rng.integers(4, 20)).tolist())
                docs.append({"domain": domain, "split": split})
    save_splits(tmp_path / "windows", windows, docs, 20)
    torch.manual_seed(7)
    for layer in (0, 1):
        path = tmp_path / "sae" / f"layers.{layer}"
        path.mkdir(parents=True)
        save_file({"encoder.weight": torch.randn(LATENTS, 32), "encoder.bias": torch.randn(LATENTS),
                   "W_dec": torch.randn(LATENTS, 32), "b_dec": torch.randn(32)}, path / "sae.safetensors")
        (path / "cfg.json").write_text(json.dumps({"activation": "topk", "k": 5}))
    monkeypatch.setenv("TORCH_DEVICE", "cpu")
    monkeypatch.setitem(SPECS, "qwen", ModelSpec("tiny", (1, 2)))
    for module in (ablate, checks, collect):
        monkeypatch.setattr(module, "load_model", lambda model_id, device: build("qwen").to(torch.bfloat16))
    return tmp_path


def run(main, monkeypatch, workdir, *args):
    monkeypatch.setattr(sys, "argv", ["prog", "--data", str(workdir / "windows"), "--sae", str(workdir / "sae"),
                                      "--out", str(workdir / "out"), *args])
    main()


def test_checks(workdir, monkeypatch):
    with pytest.raises(SystemExit) as stop:
        run(checks.main, monkeypatch, workdir, "--windows", "2", "--batch-size", "5")
    report = json.loads((workdir / "out/checks.json").read_text(encoding="utf-8"))
    assert {name: result["ok"] for name, result in report.items()} == {
        "identity": True, "routing": True, "hidden": True, "ablation": True,
        "fvu": False}  # SAE случайный: проверка обязана его забраковать
    assert stop.value.code == 1


def test_collect(workdir, monkeypatch):
    run(collect.main, monkeypatch, workdir, "--quality", str(workdir / "quality.csv"), "--batch-size", "5")
    with np.load(workdir / "windows/windows.npz") as z:
        for layer in (1, 2):
            stats = load_file(workdir / f"out/layer_{layer:02d}.safetensors")
            for split in ("A", "B"):
                tokens = z["length"][z["split"] == SPLITS.index(split)].sum() - 3 * len(DOMAINS)  # без первых токенов
                assert stats[f"{split}_domain_n"].sum() == tokens
                assert stats[f"{split}_count"].sum() == tokens * 4
            assert stats["A_sae_sum"].shape == (12, LATENTS)
    rows = list(csv.DictReader(open(workdir / "quality.csv", encoding="utf-8")))
    assert len(rows) == 2 * 2 * (1 + len(DOMAINS))
    assert json.loads((workdir / "out/run_info.json").read_text(encoding="utf-8"))["commit"]


def test_ablate(workdir, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--data", str(workdir / "windows"), "--out", str(workdir / "out"),
                                      "--split", "pilot", "--layers", "1", "--batch-size", "5"])
    ablate.main()
    with np.load(workdir / "out/layer_01.npz") as z:
        assert not np.isnan(z["loss_ablated"]).any()
        assert z["loss_ablated"].shape == (12, 3 * len(DOMAINS))
        np.testing.assert_array_equal(z["row"], load_split(workdir / "windows", "pilot")["row"])  # не часть C
        assert np.abs(z["loss_ablated"] - z["loss_base"]).max() > 0
    assert json.loads((workdir / "out/run_info.json").read_text(encoding="utf-8"))["args"]["split"] == "pilot"

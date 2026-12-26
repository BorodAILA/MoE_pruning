import numpy as np
import pytest
import torch

from causal.ablate import ablate_layer
from causal.data import DOMAINS
from causal.models import RouterTap, tail, window_losses


def make_data(seed=21, windows=11):
    rng = np.random.default_rng(seed)
    length = np.sort(rng.integers(2, 20, size=windows))[::-1].copy()
    return {"input_ids": rng.integers(0, 97, size=(windows, 20)).astype(np.int32), "length": length,
            "domain": rng.integers(0, len(DOMAINS), size=windows), "row": np.arange(windows)}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("experts", [[], [2], [0, 3]])
def test_tail_equals_full_model(model, batch, experts, dtype):
    model.to(dtype)
    ids, mask = batch
    tap = RouterTap(model, 1)
    window_losses(model, ids, mask)
    hidden = tap.hidden
    with tap.ablate(experts):
        full, _ = window_losses(model, ids, mask)
        with tail(model, 1):
            assert len(model.model.layers) == 2
            short, _ = window_losses(model, ids, mask, inputs_embeds=hidden)
    assert torch.equal(full, short)
    assert len(model.model.layers) == 3


def test_damage_matches_direct_ablation(model, tmp_path):
    data = make_data()
    result = ablate_layer(model, 1, data, tmp_path / "layer_01.npz", 4, "cpu", log=lambda m: None)
    tap = RouterTap(model, 1)
    for w, length in enumerate(data["length"]):  # каждое окно отдельно, без паддинга и кэша
        ids = torch.from_numpy(data["input_ids"][w : w + 1, :length]).long()
        base, n = window_losses(model, ids, torch.ones_like(ids))
        routed = torch.bincount(tap.selected[:-1].flatten(), minlength=tap.num_experts)
        assert result["n_tokens"][w] == n == length - 1
        assert result["loss_base"][w] == pytest.approx(base.item(), rel=1e-4)
        np.testing.assert_array_equal(result["n_routed"][:, w], routed.numpy())
        for expert in (0, tap.num_experts - 1):
            with tap.ablate([expert]):
                loss, _ = window_losses(model, ids, torch.ones_like(ids))
            assert result["loss_ablated"][expert, w] == pytest.approx(loss.item(), rel=1e-4)


def test_interrupted_run_resumes(model, tmp_path):
    data, path, lines = make_data(), tmp_path / "layer_01.npz", []

    def stop_after_three(message):
        lines.append(message)
        if sum("эксперт " in line for line in lines) == 3:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ablate_layer(model, 1, data, path, 4, "cpu", log=stop_after_three)
    with np.load(path) as z:
        assert (~np.isnan(z["loss_ablated"]).any(1)).sum() == 3
    log = []
    resumed = ablate_layer(model, 1, data, path, 4, "cpu", log=log.append)
    experts = len(resumed["loss_ablated"])
    assert sum("эксперт " in line for line in log) == experts - 3
    clean = ablate_layer(model, 1, data, tmp_path / "clean.npz", 4, "cpu", log=lambda m: None)
    np.testing.assert_array_equal(resumed["loss_ablated"], clean["loss_ablated"])
    with pytest.raises(RuntimeError, match="других данных"):
        ablate_layer(model, 1, make_data(3), path, 4, "cpu", log=lambda m: None)

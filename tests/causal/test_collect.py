import json

import numpy as np
import pytest
import torch
from conftest import build
from safetensors.torch import save_file

from causal.collect import SplitStats, collect_split, parse_layers
from causal.data import DOMAINS
from causal.models import RouterTap
from causal.sae import TopKSae

F_LATENTS, D_MODEL, K = 40, 32, 5


def make_sae(device="cpu", latents=F_LATENTS, d=D_MODEL, k=K):
    g = torch.Generator().manual_seed(7)
    new = (lambda *shape: torch.randn(*shape, generator=g)) if device == "cpu" else (lambda *shape: torch.empty(*shape, device=device))
    return TopKSae(new(latents, d), new(latents), new(latents, d), new(d), k)


def make_data(seed=21, pad=0):
    rng = np.random.default_rng(seed)
    length = np.sort(rng.integers(2, 20, size=11))[::-1].copy()
    ids = rng.integers(0, 97, size=(11, 20)).astype(np.int32)
    ids[np.arange(20)[None] >= length[:, None]] = pad
    return {"input_ids": ids, "length": length, "domain": rng.integers(0, len(DOMAINS), size=11)}


def brute_force(model, tap, sae, data, keep_first):
    """То же самое в лоб: по одному токену, без паддинга и батчей."""
    e, d = tap.num_experts, len(DOMAINS)
    out = {"count": torch.zeros(e, d), "hidden_sum": torch.zeros(e, D_MODEL), "hidden_cov": torch.zeros(D_MODEL, D_MODEL),
           "sae_sum": torch.zeros(e, F_LATENTS), "sae_sq": torch.zeros(e, F_LATENTS), "domain_n": torch.zeros(d),
           "domain_hidden": torch.zeros(d, D_MODEL), "domain_sae": torch.zeros(d, F_LATENTS)}
    out = {name: tensor.double() for name, tensor in out.items()}
    for ids, length, domain in zip(data["input_ids"], data["length"], data["domain"]):
        with torch.no_grad():
            model.model(input_ids=torch.from_numpy(ids[:length]).long()[None], use_cache=False)
        for pos in range(0 if keep_first else 1, length):
            x = tap.hidden[0, pos].double()
            pre = torch.relu(sae.w_enc.double() @ (x - sae.b_dec) + sae.b_enc)
            dense = torch.zeros(F_LATENTS).double()
            best = pre.argsort(descending=True)[:K]
            dense[best] = pre[best]
            out["domain_n"][domain] += 1
            out["domain_hidden"][domain] += x
            out["domain_sae"][domain] += dense
            out["hidden_cov"] += torch.outer(x, x)
            for expert in tap.selected[pos].tolist():
                out["count"][expert, domain] += 1
                out["hidden_sum"][expert] += x
                out["sae_sum"][expert] += dense
                out["sae_sq"][expert] += dense**2
    return out


@pytest.mark.parametrize("keep_first", [False, True])
@pytest.mark.parametrize("name", ["qwen", "olmoe", "gpt-oss"])
def test_statistics_match_brute_force(name, keep_first):
    model, sae, data = build(name), make_sae(), make_data()
    tap = RouterTap(model, 2)
    [stat] = collect_split(model, [tap], [sae], data, True, batch_size=4, keep_first=keep_first, chunk=23)
    expected = brute_force(model, tap, sae, data, keep_first)
    for key, value in stat.tensors("A").items():
        torch.testing.assert_close(value.double(), expected[key.removeprefix("A_")], rtol=1e-4, atol=1e-4, msg=key)


def test_padding_content_does_not_matter():
    results = []
    for pad in (0, 55):
        model = build("qwen")
        [stat] = collect_split(model, [RouterTap(model, 1)], [make_sae()], make_data(pad=pad), True, batch_size=4)
        results.append(stat.tensors("A") | {"fvu": torch.tensor(stat.fvu()[0])})
    for key in results[0]:
        torch.testing.assert_close(results[0][key], results[1][key], msg=key)


def test_sum_over_experts_is_top_k_times_sum_over_tokens():
    model = build("qwen")
    tap = RouterTap(model, 1)
    [stat] = collect_split(model, [tap], [make_sae()], make_data(), True, batch_size=4)
    t = stat.tensors("A")
    torch.testing.assert_close(t["A_sae_sum"].sum(0) / tap.top_k, t["A_domain_sae"].sum(0))
    torch.testing.assert_close(t["A_count"].sum(0) / tap.top_k, t["A_domain_n"])


def test_fvu_against_definition():
    sae, stat = make_sae(), SplitStats(6, len(DOMAINS), D_MODEL, F_LATENTS, "cpu", False)
    x, n = torch.randn(50, D_MODEL), 50
    first, valid = torch.arange(n) % 10 == 0, torch.arange(n) < 45
    stat.add(x, torch.zeros(n, 2, dtype=torch.long), torch.arange(n) % len(DOMAINS), valid, first, sae, False)
    for with_first in (True, False):
        used = x[valid & (first.logical_not() | with_first)]
        expected = (used - sae.decode(*sae.encode(used))).square().sum() / (used - used.mean(0)).square().sum()
        fvu, count = stat.fvu(with_first=with_first)
        assert count == len(used)
        assert fvu == pytest.approx(expected.item(), rel=1e-4)


@pytest.mark.parametrize("keep_first", [False, True])
def test_huge_tokens_are_left_out(keep_first):
    """Результат обязан совпасть с тем, что было бы, если огромных токенов нет вовсе."""
    generator, n, experts = torch.Generator().manual_seed(5), 60, 6
    x = torch.randn(n, D_MODEL, generator=generator)
    first, valid = torch.arange(n) % 10 == 0, torch.arange(n) < 55
    huge = torch.zeros(n, dtype=torch.bool)
    huge[[11, 37]] = True
    x[huge | first] *= 60
    x[57] *= 1e6  # паддинг не должен влиять ни на медиану, ни на счётчик
    selected, domain = torch.rand(n, experts, generator=generator).topk(2).indices, torch.arange(n) % len(DOMAINS)

    def collect(keep, max_norm):
        stat = SplitStats(experts, len(DOMAINS), D_MODEL, F_LATENTS, "cpu", True, max_norm)
        stat.add(x[keep], selected[keep], domain[keep], valid[keep], first[keep], make_sae(), keep_first)
        return stat

    stat, clean, plain = collect(slice(None), 10), collect(~huge, None), collect(slice(None), None)
    assert stat.huge.item() == 2 and plain.huge.item() == 0
    for key, value in stat.tensors("A").items():
        torch.testing.assert_close(value, clean.tensors("A")[key], msg=key)
    assert stat.fvu(with_first=False) == pytest.approx(clean.fvu(with_first=False))
    assert stat.fvu() == pytest.approx(plain.fvu())  # полный FVU ничего не прячет


def test_real_shapes_on_meta():
    """Размеры Qwen1.5-MoE и её SAE: 60 экспертов, 65536 признаков."""
    n, sae = 4096, make_sae("meta", latents=65536, d=2048, k=100)
    stat = SplitStats(60, len(DOMAINS), 2048, 65536, "meta", True, max_norm=10)
    flag = torch.empty(n, dtype=torch.bool, device="meta")
    index = torch.empty(n, dtype=torch.long, device="meta")
    x = torch.empty(n, 2048, dtype=torch.bfloat16, device="meta")
    stat.add(x, index[:, None].expand(n, 4), index, flag, flag, sae, False)
    assert stat.sae_sum.view(60, -1).shape == (60, 65536)


def test_sae_loads_sparsify_format_and_rejects_others(tmp_path):
    sae = make_sae()
    save_file({"encoder.weight": sae.w_enc, "encoder.bias": sae.b_enc, "W_dec": sae.w_dec, "b_dec": sae.b_dec}, tmp_path / "sae.safetensors")
    (tmp_path / "cfg.json").write_text(json.dumps({"activation": "topk", "k": K, "transcode": False}))
    loaded, x = TopKSae.load(tmp_path, "cpu"), torch.randn(4, D_MODEL)
    torch.testing.assert_close(loaded.decode(*loaded.encode(x)), sae.decode(*sae.encode(x)))
    (tmp_path / "cfg.json").write_text(json.dumps({"activation": "topk", "k": K, "transcode": True}))
    with pytest.raises(ValueError):
        TopKSae.load(tmp_path, "cpu")


def test_parse_layers():
    assert parse_layers("13-15,23") == [13, 14, 15, 23]

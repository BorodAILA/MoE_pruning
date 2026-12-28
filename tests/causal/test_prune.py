"""Прунинг: профили задач, планы и таблицы. Сам lm-eval здесь не запускается."""

import json
from contextlib import ExitStack

import numpy as np
import pytest
import torch
from conftest import build
from safetensors.torch import load_file, save_file
from test_collect import D_MODEL, F_LATENTS, K, make_data, make_sae

from causal import prune
from causal.collect import SplitStats, collect_split
from causal.data import DOMAINS
from causal.models import RouterTap
from causal.predict import predict
from causal.prune import METHODS, TASKS, as_windows, bootstrap, make_plans, profile_tasks, summarize, task_scores


@pytest.fixture
def stats(tmp_path):
    """Статистика двух слоёв крошечной Qwen в формате causal.collect и её SAE на диске."""
    model, layers = build("qwen"), [1, 2]
    data = {part: make_data(seed) for part, seed in (("A", 21), ("B", 3))}
    for part in data:  # каждый домен обязан встретиться
        data[part] = {key: np.concatenate([value] * 8) for key, value in data[part].items()}
        data[part]["domain"] = np.arange(88) % len(DOMAINS)
    taps, saes = [RouterTap(model, layer) for layer in layers], [make_sae(), make_sae()]
    found = {part: collect_split(model, taps, saes, data[part], part == "A", 8) for part in data}
    for i, tap in enumerate(taps):
        save_file(found["A"][i].tensors("A") | found["B"][i].tensors("B"), tmp_path / f"layer_{layers[i]:02d}.safetensors")
        tap.close()
    for n in (0, 1):
        folder, sae = tmp_path / "sae" / f"layers.{n}", make_sae()
        folder.mkdir(parents=True)
        save_file({"encoder.weight": sae.w_enc, "encoder.bias": sae.b_enc, "W_dec": sae.w_dec, "b_dec": sae.b_dec}, folder / "sae.safetensors")
        (folder / "cfg.json").write_text(json.dumps({"activation": "topk", "k": K}))
    return model, tmp_path, data


def test_scores_match_predict(stats):
    """Если примеры задачи — это тексты домена, score обязан совпасть с опытом 1."""
    _, path, _ = stats
    t = {name: value.numpy() for name, value in load_file(path / "layer_01.safetensors").items()}
    scores, expected = task_scores(t, t["A_count"], t["A_domain_n"], t["B_domain_sae"]), predict(t)
    for name in ("load", "domain_freq", "domain_freq_p"):
        np.testing.assert_allclose(scores[name], expected[name], rtol=1e-6, err_msg=name)
    scores = task_scores(t, t["A_count"], t["B_domain_n"], t["B_domain_sae"])
    np.testing.assert_allclose(scores["sae"], expected["sae"], atol=1e-6)


def test_task_profile_counts_only_its_own_tokens(stats, monkeypatch):
    model, path, _ = stats
    texts = {task: ["".join(chr(65 + (i * 7 + j * (3 + t)) % 40) for j in range(5 + i)) for i in range(6)] for t, task in enumerate(TASKS)}
    monkeypatch.setattr(SplitStats, "fvu", lambda *a, **k: (0.1, 1))  # случайный SAE проверку FVU не проходит
    tokenizer = lambda text, add_special_tokens: {"input_ids": [ord(c) - 60 for c in text]}  # noqa: E731
    scores = profile_tasks(model, tokenizer, path / "sae", path, [1, 2], "cpu", texts=texts.get)

    for t, task in enumerate(TASKS):  # в лоб, по одному тексту
        tap, count, n, acts, sae = RouterTap(model, 2), np.zeros(12), 0, np.zeros(F_LATENTS), make_sae()
        for text in texts[task]:
            ids = torch.tensor([[ord(c) - 60 for c in text]])
            with torch.no_grad():
                model.model(input_ids=ids, use_cache=False)
            np.add.at(count, tap.selected[1:].flatten().numpy(), 1)
            n += ids.shape[1] - 1
            values, latents = sae.encode(tap.hidden[0, 1:])
            np.add.at(acts, latents.flatten().numpy(), values.flatten().double().numpy())
        tap.close()
        file = {name: value.numpy() for name, value in load_file(path / "layer_02.safetensors").items()}
        expected = task_scores(file, count[:, None], np.array([n]), acts[None])
        for name, value in expected.items():
            np.testing.assert_allclose(scores[2][name][:, t], value[:, 0], atol=1e-5, err_msg=f"{task} {name}")


def test_windows_keep_every_token():
    data = as_windows({"a": ["xyz", "x"], "b": ["xyzxyz"]}, lambda text: [ord(c) for c in text], limit=5)
    assert data["length"].tolist() == [5, 3, 1] and data["domain"].tolist() == [1, 0, 0]
    assert data["input_ids"][1].tolist() == [120, 121, 122, 0, 0]


def fake_scores(experts=60):
    rng = np.random.default_rng(0)
    return {layer: {name: rng.random((experts, 2)) for name in ("load", "domain_freq", "domain_freq_p", "sae")} for layer in (13, 14)}


def test_plans_remove_the_lowest():
    scores = fake_scores()
    for layer in scores:
        scores[layer]["load"][:, 1] = scores[layer]["load"][:, 0]
    plans = make_plans(scores, 0.3)
    assert set(plans) == {(task, method) for task in TASKS for method in METHODS}
    for (task, method), plan in plans.items():
        for layer, removed in plan.items():
            assert len(set(removed)) == (0 if method == "none" else 18)
            if method in scores[layer]:
                column = scores[layer][method][:, TASKS.index(task)]
                assert column[removed].max() < np.delete(column, removed).min()
    for method in ("load", "random_21", "random_3", "random_7"):  # не зависят от задачи
        assert plans[TASKS[0], method] == plans[TASKS[1], method]
    assert plans[TASKS[0], "random_21"] != plans[TASKS[0], "random_3"] and plans[TASKS[0], "random_21"][13] != plans[TASKS[0], "random_21"][14]


def test_all_layers_are_ablated_at_once(batch):
    """Как в run_task: во всех слоях сразу модули удалённых экспертов не вызываются, а после выхода всё как было."""
    model, called = build("qwen"), []
    before = model(*batch).logits
    with ExitStack() as stack:
        for layer, removed in {1: [0, 5, 7], 2: [1, 2, 3]}.items():
            tap = RouterTap(model, layer, keep_hidden=False)
            stack.callback(tap.close)
            stack.enter_context(tap.ablate(removed))
            for expert in range(12):
                handle = tap.block.experts[expert].register_forward_pre_hook(lambda _m, args, key=(layer, expert): called.append((key, len(args[0]))))
                stack.callback(handle.remove)
        changed = model(*batch).logits
        assert tap.hidden is None and tap.selected is not None
    seen = {key for key, tokens in called if tokens}
    assert not seen & {(1, 0), (1, 5), (1, 7), (2, 1), (2, 2), (2, 3)} and len(seen) > 6
    assert not torch.equal(before, changed) and torch.equal(before, model(*batch).logits)


def test_summary():
    rng, runs, right = np.random.default_rng(1), {}, {}
    for task, n in zip(TASKS, (30, 40)):
        for i, method in enumerate(METHODS):
            right[task, method] = (rng.random(n) < 0.3 + 0.08 * i).astype(float)
            name = ",".join(prune.MAIN[task])
            runs[task, method] = {"scores": {name: {str(k): v for k, v in enumerate(right[task, method])}, "extra,none": {"0": 1.0}}, "seconds": 60}
    rows, summary = summarize(runs, 0.3)
    value = {(r["task"], r["method"]): r["value"] for r in rows if r["main"]}
    assert len(value) == 16 and all(value[key] == pytest.approx(x.mean()) for key, x in right.items())
    gaps = {(r["difference"], r["task"]): r for r in summary}
    for first, second in (("domain_freq", "sae"), ("domain_freq", "load"), ("domain_freq", "random"), ("sae", "random"), ("load", "none")):
        per_task = []
        for task in TASKS:
            mean = lambda m: np.mean([right[task, f"random_{s}"].mean() for s in prune.SEEDS]) if m == "random" else right[task, m].mean()  # noqa: E731, B023
            per_task.append(mean(first) - mean(second))
            assert gaps[f"{first} minus {second}", task]["value"] == pytest.approx(per_task[-1])
        row = gaps[f"{first} minus {second}", "mean"]
        assert row["value"] == pytest.approx(np.mean(per_task)) and row["ci_low"] < row["value"] < row["ci_high"]
    # Часть прогонов ещё не готова: среднее по задачам не выдумывается
    partial = {key: run for key, run in runs.items() if key[1] in ("none", "load") and key != (TASKS[1], "load")}
    _, summary = summarize(partial, 0.3)
    assert {(r["difference"], r["task"]) for r in summary} == {("load minus none", TASKS[0])}


def test_bootstrap_uses_the_same_questions():
    a, b = np.arange(50.0), np.arange(50.0) + 1
    np.testing.assert_allclose(bootstrap(b) - bootstrap(a), 1)
    assert bootstrap(a).std() == pytest.approx(a.std() / np.sqrt(50), rel=0.1)


def test_runs_of_both_workers_are_seen(tmp_path):
    for name in ("gsm8k_none", "finqa_custom_sae", "gsm8k_random_3"):
        (tmp_path / f"{name}.json").write_text(json.dumps({"name": name}))
    (tmp_path / "gsm8k_load.tmp").write_text("{")  # другой процесс ещё пишет
    (tmp_path / "plans.json").write_text("[]")
    assert {key: run["name"] for key, run in prune.load_runs(tmp_path).items()} == {
        ("gsm8k", "none"): "gsm8k_none", ("finqa_custom", "sae"): "finqa_custom_sae", ("gsm8k", "random_3"): "gsm8k_random_3"}


def test_floor_and_finqa_metric():
    run = lambda right: {"scores": {"exact_match,flexible-extract": {str(i): float(i < right) for i in range(100)}}}  # noqa: E731
    prune.check_floor("gsm8k", run(60))
    with pytest.raises(RuntimeError, match="без удаления"):
        prune.check_floor("gsm8k", run(30))
    utils = prune.finqa_utils()
    for answer, expected in (("Answer: 3.8", 1.0), (" $3.80 million", 1.0), ("Answer: 4.9", 0.0), ("no idea", 0.0)):
        assert utils.process_results({"program_answer": "3.8"}, [answer]) == {"number_match": expected}

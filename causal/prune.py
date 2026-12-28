"""Опыт 4: прунинг. Удаляем в каждом слое долю экспертов с наименьшим score для задачи и меряем качество.

Профиль задачи — 200 примеров из train, частоты выбора и SAE-активации. Профили экспертов — часть A, как в опыте 1.

  none             без удаления, точка отсчёта
  load             общая частота выбора на части A
  domain_freq      log(p(e|задача) / p(e))
  sae              косинус SAE-профилей эксперта и задачи
  random           один и тот же набор для обеих задач, seeds 21, 3, 7
  domain_freq_p    p(e|задача), вне плана

Число удалённых экспертов в каждом слое у всех методов одинаковое. Задачи и метрики — lm-eval, 5 примеров в подсказке,
полный test, конфиг FinQA из scoring/. Один прогон — один файл <задача>_<метод>.json, готовые не пересчитываются.
Два процесса на разных картах могут делить работу: у них общая папка --out и разные --methods.

  pruning_plans_<tag>.csv     кого удаляет каждый метод
  pruning_<tag>.csv           качество каждого прогона
  pruning_summary_<tag>.csv   попарные разности методов на одних и тех же вопросах

Интервалы — bootstrap по вопросам, 1000 повторов, 95%. Таблицы обновляются после каждого прогона.
"""

from __future__ import annotations

import argparse
import functools
import gc
import importlib.util
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

from causal.collect import collect_split, load_model, parse_layers, write_csv
from causal.models import SPECS, RouterTap, sae_layer
from causal.predict import cosine
from causal.runinfo import save_run_info
from causal.sae import load_sae

ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = ROOT / "scoring" / "base_tasks" / "dataset_configs"
TASKS = ("finqa_custom", "gsm8k")
# Главная метрика задачи (имя в lm-eval, фильтр ответа); остальные тоже сохраняются
MAIN = {"gsm8k": ("exact_match", "flexible-extract"), "finqa_custom": ("number_match", "none")}
# Старые результаты без удаления — 0.6149 и 0.1534. Если модель намного хуже, сломан сам замер, и считать дальше незачем
FLOOR = {"gsm8k": 0.5, "finqa_custom": 0.1}
BATCH = {"gsm8k": 64, "finqa_custom": 16}  # не больше
MEMORY = {"gsm8k": 0.5, "finqa_custom": 2.2}  # ГБ на один вопрос в батче, с запасом; карта общая, поэтому батч зависит от свободной памяти
# Порядок запуска: сначала то, без чего нельзя сделать вывод
METHODS = ("none", "load", "domain_freq", "sae", "random_21", "random_3", "random_7", "domain_freq_p")
SEEDS = (21, 3, 7)
EXAMPLES = 200
FEWSHOT = 5
REPEATS = 1000


def finqa_utils():
    spec = importlib.util.spec_from_file_location("finqa_utils", TASK_DIR / "utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def task_texts(task: str, n: int = EXAMPLES, seed: int = 21) -> list[str]:
    """Вопросы с ответами из train: в test они не входят."""
    from datasets import load_dataset

    if task == "gsm8k":
        docs = load_dataset("openai/gsm8k", "main", split="train")
        show = lambda doc: f"Question: {doc['question']}\nAnswer: {doc['answer']}"  # noqa: E731
    else:
        docs, utils = load_dataset("G4KMU/t2-ragbench", "FinQA", split="train"), finqa_utils()
        show = lambda doc: f"{utils.doc_to_text(doc)} {utils.doc_to_target(doc)}"  # noqa: E731
    pick = np.random.default_rng(seed).choice(len(docs), n, replace=False)
    return [show(docs[int(i)]) for i in pick]


def as_windows(texts: dict[str, list[str]], tokenize, limit: int = 4096) -> dict[str, np.ndarray]:
    """Формат causal.data.load_split; domain — номер задачи."""
    rows = [(tokenize(text)[:limit], i) for i, task in enumerate(texts) for text in texts[task]]
    rows.sort(key=lambda row: -len(row[0]))
    ids = np.zeros((len(rows), len(rows[0][0])), dtype=np.int32)
    for i, (tokens, _) in enumerate(rows):
        ids[i, : len(tokens)] = tokens
    return {"input_ids": ids, "length": np.array([len(tokens) for tokens, _ in rows]), "domain": np.array([task for _, task in rows])}


def task_scores(stats: dict[str, np.ndarray], count: np.ndarray, tokens: np.ndarray, sae_sum: np.ndarray) -> dict[str, np.ndarray]:
    """Score [эксперт, задача] одного слоя. Формулы те же, что в causal.predict.

    stats — файл causal.collect; count [E, T], tokens [T], sae_sum [T, F] — счётчики на примерах задач.
    """
    t = {name: stats[name].astype(np.float64) for name in ("A_count", "A_domain_n", "A_sae_sum", "A_sae_sq")}
    total, expert_n = t["A_domain_n"].sum(), t["A_count"].sum(1)
    top_k, p_e = t["A_count"].sum() / total, expert_n / total
    mean = t["A_sae_sum"].sum(0) / top_k / total
    std = np.sqrt(np.maximum(t["A_sae_sq"].sum(0) / top_k / total - mean**2, 0))
    alive = std > 0
    expert_z = (t["A_sae_sum"] / expert_n[:, None] - mean)[:, alive] / std[alive]
    task_z = (sae_sum / tokens[:, None] - mean)[:, alive] / std[alive]
    return {
        "load": np.repeat(p_e[:, None], len(tokens), axis=1),
        "domain_freq": np.log((count + 0.5) / tokens) - np.log(p_e)[:, None],
        "domain_freq_p": count / tokens,
        "sae": cosine(expert_z, task_z),
    }


def make_plans(scores: dict[int, dict[str, np.ndarray]], ratio: float) -> dict[tuple[str, str], dict[int, list[int]]]:
    """(задача, метод) -> {слой: удаляемые эксперты}. Удаляются эксперты с наименьшим score."""
    plans = {}
    for t, task in enumerate(TASKS):
        for method in METHODS:
            plan = {}
            for layer, matrices in scores.items():
                experts = len(matrices["load"])
                k = round(ratio * experts)
                if method == "none":
                    plan[layer] = []
                elif method.startswith("random_"):
                    plan[layer] = np.random.default_rng([int(method[7:]), layer]).choice(experts, k, replace=False)
                else:
                    plan[layer] = np.argsort(matrices[method][:, t], kind="stable")[:k]
                plan[layer] = sorted(int(e) for e in plan[layer])
            plans[task, method] = plan
    return plans


def pick_batch(task: str) -> int:
    if not torch.cuda.is_available():
        return BATCH[task]
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0] / 2**30 - 4
    return min(BATCH[task], max(1, int(free / MEMORY[task])))


@torch.no_grad()
def profile_tasks(model, tokenizer, sae_root: Path, stats_dir: Path, layers: list[int], device, texts=task_texts) -> dict[int, dict[str, np.ndarray]]:
    data = as_windows({task: texts(task) for task in TASKS}, lambda text: tokenizer(text, add_special_tokens=False)["input_ids"])
    print("Профили задач, токенов: " + ", ".join(f"{task} {data['length'][data['domain'] == t].sum():,}" for t, task in enumerate(TASKS)), flush=True)
    collected, scores = [], {}
    for start in range(0, len(layers), 4):  # SAE всех слоёв сразу занимают 12 ГБ
        part = layers[start : start + 4]
        saes, taps = [load_sae(sae_root, sae_layer(layer), device) for layer in part], [RouterTap(model, layer) for layer in part]
        collected += collect_split(model, taps, saes, data, False, 8)
        for tap in taps:
            tap.close()
        del saes
    for layer, stat in zip(layers, collected):
        tensors, used = stat.tensors("T"), slice(0, len(TASKS))
        fvu = [stat.fvu(t, with_first=False)[0] for t in range(len(TASKS))]
        print(f"  слой {layer}: FVU SAE на задачах " + ", ".join(f"{task} {value:.3f}" for task, value in zip(TASKS, fvu)), flush=True)
        if max(fvu) > 0.5:
            raise RuntimeError(f"Слой {layer}: FVU выше 0.5, по плану такой SAE использовать нельзя")
        scores[layer] = task_scores(load_file(stats_dir / f"layer_{layer:02d}.safetensors"), tensors["T_count"][:, used].numpy(),
                                    tensors["T_domain_n"][used].numpy(), tensors["T_domain_sae"][used].double().numpy())
    return scores


@functools.cache
def task_manager():
    """Только две наши задачи: полный указатель lm-eval читается полминуты."""
    import lm_eval.tasks

    return lm_eval.tasks.TaskManager(include_path=[str(TASK_DIR), str(Path(lm_eval.tasks.__file__).parent / "gsm8k")], include_defaults=False)


def run_task(model, tokenizer, task: str, plan: dict[int, list[int]], limit: int | None = None) -> dict:
    """Качество модели без экспертов из plan: ответы и оценки по каждому вопросу."""
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    leaked, batch, started = [0], pick_batch(task), time.time()

    def on_removed(_module, args):
        leaked[0] += args[0].reshape(-1, args[0].shape[-1]).shape[0]

    with ExitStack() as stack:
        for layer, experts in plan.items():
            tap = RouterTap(model, layer, keep_hidden=False)
            stack.callback(tap.close)
            stack.enter_context(tap.ablate(experts))
            for expert in experts:
                stack.callback(tap.block.experts[expert].register_forward_pre_hook(on_removed).remove)
        for attempt in range(10):
            try:
                out = simple_evaluate(model=HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch), tasks=[task], num_fewshot=FEWSHOT,
                                      limit=limit, task_manager=task_manager(), log_samples=True, bootstrap_iters=0)
                break
            except torch.OutOfMemoryError:
                if attempt == 9:
                    raise
                batch = max(1, batch // 2)
                print(f"  не хватило памяти, батч {batch}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            time.sleep(60)
    if leaked[0]:
        raise RuntimeError(f"Удалённые эксперты обработали {leaked[0]} токенов")

    result = {"scores": {}, "answers": {}, "batch": batch, "seconds": round(time.time() - started)}
    for sample in sorted(out["samples"][task], key=lambda sample: sample["doc_id"]):
        for metric in sample["metrics"]:
            result["scores"].setdefault(f"{metric},{sample['filter']}", {})[str(sample["doc_id"])] = float(sample[metric])
        result["answers"][str(sample["doc_id"])] = sample["resps"][0][0][:2000]
    return result


def check_floor(task: str, run: dict) -> None:
    value = np.mean(list(run["scores"][",".join(MAIN[task])].values()))
    if value < FLOOR[task]:
        raise RuntimeError(f"{task}: без удаления всего {value:.3f}, ожидалось не меньше {FLOOR[task]}")


def load_runs(folder: Path) -> dict[tuple[str, str], dict]:
    """Все готовые прогоны, в том числе другого процесса."""
    paths = {(task, method): folder / f"{task}_{method}.json" for method in METHODS for task in TASKS}
    return {key: json.loads(path.read_text(encoding="utf-8")) for key, path in paths.items() if path.exists()}


def bootstrap(values: np.ndarray, seed: int = 21) -> np.ndarray:
    """Средние по выборкам вопросов; одна и та же выборка для всех методов задачи."""
    n = len(values)
    counts = np.random.default_rng([seed, n]).multinomial(n, np.full(n, 1 / n), size=REPEATS)
    return counts @ values / n


def summarize(runs: dict[tuple[str, str], dict], ratio: float, model: str = "qwen") -> tuple[list[dict], list[dict]]:
    """Таблицы по готовым прогонам. random — среднее по тем seeds, что уже посчитаны."""
    rows, values = [], {}
    for (task, method), run in runs.items():
        for name, scores in run["scores"].items():
            x = np.array([scores[key] for key in sorted(scores, key=int)])
            low, high = np.percentile(bootstrap(x), [2.5, 97.5])
            main = name == ",".join(MAIN[task])
            rows.append({"model": model, "ratio": 0 if method == "none" else ratio, "task": task, "method": method, "metric": name, "main": int(main),
                         "value": x.mean(), "ci_low": low, "ci_high": high, "n": len(x), "seconds": run["seconds"]})
            if main:
                values[task, method] = x
    for task in TASKS:
        seeds = [values[task, f"random_{seed}"] for seed in SEEDS if (task, f"random_{seed}") in values]
        if seeds:
            values[task, "random"] = np.mean(seeds, axis=0)

    summary = []
    names = ("domain_freq", "domain_freq_p", "sae", "load", "random")
    for i, first in enumerate(names + ("none",)):
        for second in names[i + 1 :] + (("none",) if first != "none" else ()):
            points, draws = [], []
            for task in TASKS:
                if (task, first) not in values or (task, second) not in values:
                    continue
                gap = values[task, first] - values[task, second]
                points.append(gap.mean())
                draws.append(bootstrap(gap))
                summary.append((first, second, task, points[-1], draws[-1]))
            if len(points) == len(TASKS):
                summary.append((first, second, "mean", np.mean(points), np.mean(draws, axis=0)))
    return rows, [{"model": model, "ratio": ratio, "task": task, "difference": f"{first} minus {second}", "value": point,
                   "ci_low": np.percentile(draw, 2.5), "ci_high": np.percentile(draw, 97.5)} for first, second, task, point, draw in summary]


def main() -> None:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("qwen",), default="qwen")
    parser.add_argument("--stats", type=Path, required=True, help="папка из causal.collect")
    parser.add_argument("--sae", type=Path, required=True, help="папка с layers.N (только чтение)")
    parser.add_argument("--out", type=Path, required=True, help="папка прогонов")
    parser.add_argument("--results", type=Path, required=True, help="папка для таблиц")
    parser.add_argument("--layers", type=parse_layers, default=parse_layers("13-23"))
    parser.add_argument("--ratio", type=float, default=0.3)
    parser.add_argument("--limit", type=int, help="вопросов на задачу, только для пробы")
    parser.add_argument("--methods", type=lambda text: text.split(","), default=list(METHODS), help="какие методы считать, через запятую")
    args = parser.parse_args()

    if unknown := set(args.methods) - set(METHODS):
        parser.error(f"нет таких методов: {sorted(unknown)}")
    device, model_id = os.environ.get("TORCH_DEVICE", "cuda:0"), SPECS[args.model].model_id
    tokenizer, model = AutoTokenizer.from_pretrained(model_id), load_model(model_id, device)
    tag, started = f"{args.model}_{round(args.ratio * 100)}", time.time()
    args.out.mkdir(parents=True, exist_ok=True)

    plan_file = args.out / "plans.json"
    if not plan_file.exists():
        plans = make_plans(profile_tasks(model, tokenizer, args.sae, args.stats, args.layers, device), args.ratio)
        plan_file.write_text(json.dumps([{"task": task, "method": method, "plan": plan} for (task, method), plan in plans.items()]), encoding="utf-8")
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    plans = {(item["task"], item["method"]): {int(layer): experts for layer, experts in item["plan"].items()}
             for item in json.loads(plan_file.read_text(encoding="utf-8"))}
    write_csv(args.results / f"pruning_plans_{tag}.csv", [
        {"model": args.model, "ratio": args.ratio, "task": task, "method": method, "layer": layer, "experts": " ".join(map(str, experts))}
        for (task, method), plan in plans.items() for layer, experts in plan.items() if method != "none"])
    for task in TASKS:
        shared = np.mean([len(set(experts) & set(plans[task, "sae"][layer])) / len(experts) for layer, experts in plans[task, "domain_freq"].items()])
        print(f"{task}: sae и domain_freq удаляют {shared:.0%} одинаковых экспертов", flush=True)

    order = [(task, method) for method in METHODS if method in args.methods for task in TASKS]
    for i, (task, method) in enumerate(order, 1):
        path = args.out / f"{task}_{method}.json"
        if not path.exists():
            print(f"{time.strftime('%F %T')} прогон {i} из {len(order)}: {task}, {method}", flush=True)
            result = run_task(model, tokenizer, task, plans[task, method], args.limit)
            partial = path.with_suffix(".tmp")
            partial.write_text(json.dumps({"task": task, "method": method, **result}, ensure_ascii=False), encoding="utf-8")
            partial.replace(path)
        runs = load_runs(args.out)
        if not args.limit:
            for done, reference in runs:
                if reference == "none":
                    check_floor(done, runs[done, reference])
        rows, summary = summarize(runs, args.ratio, args.model)
        write_csv(args.results / f"pruning_{tag}.csv", rows)
        if summary:
            write_csv(args.results / f"pruning_summary_{tag}.csv", summary)
        for row in rows:
            if (row["task"], row["method"]) == (task, method):
                print(f"  {row['metric']}: {row['value']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}], вопросов {row['n']}, {row['seconds'] / 60:.0f} мин", flush=True)

    save_run_info(args.out / f"info_{args.methods[0]}", args, seconds=round(time.time() - started),
                  peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else None)
    runs = load_runs(args.out)
    rows, summary = summarize(runs, args.ratio, args.model)
    print(f"\nГотово прогонов: {len(runs)} из {len(METHODS) * len(TASKS)}")
    print(f"{'разность':<34}" + "".join(f"{task:>28}" for task in (*TASKS, "mean")))
    cells = {(row["difference"], row["task"]): row for row in summary}
    for name in dict.fromkeys(row["difference"] for row in summary):
        print(f"{name:<34}" + "".join(f"{'{value:+.3f} [{ci_low:+.3f}, {ci_high:+.3f}]'.format(**cells[name, task]) if (name, task) in cells else '':>28}"
                                       for task in (*TASKS, "mean")))


if __name__ == "__main__":
    main()

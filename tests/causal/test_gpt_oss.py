"""gpt-oss: веса в MXFP4 и SAE с порогом. Эталоны посчитаны здесь же, без кода causal."""

import json

import pytest
import torch
from conftest import build
from safetensors.torch import load_file, save_file

from causal.collect import load_model
from causal.models import RouterTap, window_losses
from causal.sae import TopKSae, load_sae

FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
FP4 = torch.tensor(FP4 + [-value for value in FP4])


def pack(weight_shape, generator):
    """Случайный тензор в MXFP4 (блоки по 32 числа с общей степенью) и он же в bf16."""
    experts, rows, columns = weight_shape
    codes = torch.randint(0, 16, (experts, rows, columns // 32, 32), generator=generator)
    scales = torch.randint(120, 125, (experts, rows, columns // 32), generator=generator)
    blocks = (codes[..., 0::2] | codes[..., 1::2] << 4).to(torch.uint8)
    dense = FP4[codes] * 2.0 ** (scales[..., None] - 127)
    return blocks, scales.to(torch.uint8), dense.reshape(weight_shape).to(torch.bfloat16)


@pytest.fixture
def checkpoint(tmp_path):
    model = build("gpt-oss").to(torch.bfloat16)
    model.save_pretrained(tmp_path)
    weights, generator, dense = load_file(tmp_path / "model.safetensors"), torch.Generator().manual_seed(21), {}
    for name in [name for name in weights if name.endswith(("gate_up_proj", "down_proj"))]:
        # В сжатом файле ось входа последняя, в модели — предпоследняя
        experts, inputs, outputs = weights.pop(name).shape
        weights[f"{name}_blocks"], weights[f"{name}_scales"], stored = pack((experts, outputs, inputs), generator)
        dense[name] = stored.transpose(1, 2)
    save_file(weights, tmp_path / "model.safetensors", metadata={"format": "pt"})
    config = json.loads((tmp_path / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "mxfp4", "modules_to_not_convert": ["lm_head"]}
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path, dense


def test_mxfp4_weights_are_unpacked(checkpoint, batch):
    path, dense = checkpoint
    loaded = load_model(str(path), "cpu")
    parameters = dict(loaded.named_parameters())
    assert len(dense) == 6
    for name, value in dense.items():
        assert parameters[name].dtype == torch.bfloat16
        assert torch.equal(parameters[name], value), name
    reference = build("gpt-oss").to(torch.bfloat16)
    state = reference.state_dict() | dense
    reference.load_state_dict(state)
    loss, _ = window_losses(loaded, *batch)
    assert torch.equal(loss, window_losses(reference, *batch)[0])
    assert not loaded.training and loaded.model.layers[0].mlp.experts.training


def test_dense_path_gives_the_same_output(batch):
    """На GPU мы считаем циклом по экспертам. Он обязан совпасть с плотной формулой модели, в том числе после удаления."""
    model = build("gpt-oss").double()
    tap, seen = RouterTap(model, 1), {}
    experts = tap.block.experts
    experts.register_forward_hook(lambda module, args, kwargs, output: seen.update(x=args[0], out=output, **kwargs), with_kwargs=True)
    for removed in ([], [1, 5]):
        with tap.ablate(removed):
            window_losses(model, *batch)
        x = seen["x"].reshape(-1, 32)
        gate_up = torch.einsum("nd,edk->enk", x, experts.gate_up_proj) + experts.gate_up_proj_bias[:, None]
        gate, up = gate_up[..., ::2].clamp(max=7), gate_up[..., 1::2].clamp(-7, 7)
        out = torch.einsum("enk,ekd->end", (up + 1) * gate * torch.sigmoid(gate * 1.702), experts.down_proj) + experts.down_proj_bias[:, None]
        expected = torch.einsum("end,ne->nd", out, seen["routing_weights"])
        assert torch.allclose(seen["out"].reshape(-1, 32), expected, atol=1e-10)
        assert (seen["routing_weights"][:, removed] == 0).all()


def test_batch_topk_sae(tmp_path):
    features, d = 700, 32
    generator = torch.Generator().manual_seed(3)
    state = {"encoder.weight": torch.randn(features, d, generator=generator), "encoder.bias": torch.randn(features, generator=generator),
             "decoder.weight": torch.randn(d, features, generator=generator), "b_dec": torch.randn(d, generator=generator),
             "k": torch.tensor(9, dtype=torch.int), "threshold": torch.tensor(4.0)}
    folder = tmp_path / "resid_post_layer_3" / "trainer_0"
    folder.mkdir(parents=True)
    config = {"trainer": {"dict_class": "BatchTopKSAE", "k": 9, "dict_size": features}}
    (folder / "config.json").write_text(json.dumps(config))
    torch.save(state, folder / "ae.pt")

    sae, x = load_sae(tmp_path, 3, "cpu"), torch.randn(50, d, generator=generator)
    acts, indices = sae.encode(x)
    dense = torch.relu((x - state["b_dec"]) @ state["encoder.weight"].T + state["encoder.bias"])
    dense = dense * (dense > 4.0)
    assert 0 < (dense > 0).sum(1).min() and (dense > 0).sum(1).max() < sae.k  # число признаков у токенов разное, предел не задет
    assert (dense > 0).sum(1).unique().numel() > 5
    assert torch.allclose(torch.zeros_like(dense).scatter_(1, indices, acts), dense, atol=1e-5)
    assert torch.allclose(sae.decode(acts, indices), dense @ state["decoder.weight"].T + state["b_dec"], atol=1e-3)

    torch.save(state | {"threshold": torch.tensor(-1.0)}, folder / "ae.pt")  # порог не обучен
    with pytest.raises(ValueError, match="BatchTopK"):
        load_sae(tmp_path, 3, "cpu")


def test_old_format_is_found_too(tmp_path):
    (tmp_path / "layers.3").mkdir()
    save_file({"encoder.weight": torch.eye(4), "encoder.bias": torch.zeros(4), "W_dec": torch.eye(4), "b_dec": torch.zeros(4)},
              tmp_path / "layers.3" / "sae.safetensors")
    (tmp_path / "layers.3" / "cfg.json").write_text(json.dumps({"activation": "topk", "k": 2}))
    sae = load_sae(tmp_path, 3, "cpu")
    assert isinstance(sae, TopKSae) and sae.threshold is None and sae.k == 2


def test_diagnose(tmp_path, monkeypatch, capsys):
    """Диагностика целиком на крошечной модели; loss и FVU сверяются с прямым подсчётом."""
    import sys
    from types import SimpleNamespace

    import numpy as np
    import transformers

    from causal import diagnose
    from causal.data import DOMAINS, SPLITS, load_split, save_splits
    from causal.models import SPECS, ModelSpec

    rng, windows, docs = np.random.default_rng(21), [], []
    for domain in DOMAINS:
        for split in SPLITS:
            for _ in range(2):
                windows.append(rng.integers(0, 97, size=rng.integers(6, 20)).tolist())
                docs.append({"domain": domain, "split": split})
    save_splits(tmp_path / "windows", windows, docs, 20)
    folder = tmp_path / "sae" / "resid_post_layer_0" / "trainer_0"
    folder.mkdir(parents=True)
    generator = torch.Generator().manual_seed(1)
    torch.save({"encoder.weight": torch.randn(700, 32, generator=generator), "encoder.bias": torch.zeros(700), "b_dec": torch.zeros(32),
                "decoder.weight": torch.randn(32, 700, generator=generator) / 50, "k": torch.tensor(9), "threshold": torch.tensor(1.0)}, folder / "ae.pt")
    (folder / "config.json").write_text(json.dumps({"trainer": {"dict_class": "BatchTopKSAE", "k": 9, "dict_size": 700}}))

    class Tokenizer:
        bos_token, bos_token_id = "<s>", 96
        def __call__(self, text, add_special_tokens): return {"input_ids": [ord(c) % 90 for c in text]}  # noqa: E704
        def decode(self, ids): return str(ids)  # noqa: E704

    model = build("gpt-oss")
    monkeypatch.setenv("TORCH_DEVICE", "cpu")
    monkeypatch.setitem(SPECS, "gpt-oss", ModelSpec("tiny", (1,)))
    monkeypatch.setattr(diagnose, "load_model", lambda *_: model)
    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda _: Tokenizer()))
    monkeypatch.setattr(sys, "argv", ["prog", "--data", str(tmp_path / "windows"), "--sae", str(tmp_path / "sae"), "--out", str(tmp_path / "out"),
                                      "--batch-size", "5"])
    diagnose.main()
    assert "===== bos: loss" in capsys.readouterr().out

    data = load_split(tmp_path / "windows", "pilot")
    for name, shift in (("plain", 0), ("bos", 1)):
        saved = np.load(tmp_path / f"out/tokens_{name}.npz")
        assert len(saved["token"]) == data["length"].sum() + shift * len(data["length"])
        ids = torch.from_numpy(data["input_ids"][0][: data["length"][0]]).long()  # самое длинное окно идёт первым
        ids = torch.cat([torch.tensor([96] * shift, dtype=torch.long), ids])[None]
        out = model(input_ids=ids, output_hidden_states=True)
        nll = -out.logits[0, :-1].log_softmax(-1)[torch.arange(ids.shape[1] - 1), ids[0, 1:]]
        np.testing.assert_allclose(saved["loss"][1 : ids.shape[1]], nll.detach().numpy(), rtol=1e-4)
        sae = load_sae(tmp_path / "sae", 0, "cpu")
        for row, state in enumerate((0, 1, 2)):
            x = out.hidden_states[state][0].detach()
            np.testing.assert_allclose(saved["error_1"][row, : ids.shape[1]], (x - sae.decode(*sae.encode(x))).square().sum(1).numpy(), rtol=1e-3)

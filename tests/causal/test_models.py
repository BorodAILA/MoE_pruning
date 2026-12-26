import pytest
import torch

from causal.checks import ActualRouting
from causal.models import RouterTap, window_losses


def forward(model, batch):
    ids, mask = batch
    with torch.no_grad():
        return model.model(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=True).hidden_states


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])  # в bf16 логиты часто совпадают
def test_selected_experts_match_what_the_model_used(model, batch, dtype):
    model.to(dtype)
    tap = RouterTap(model, 1)
    actual = ActualRouting(tap)
    forward(model, batch)
    matched, total = actual.matched_pairs()
    assert matched == total == batch[0].numel() * tap.top_k


def test_routing_check_notices_wrong_experts(model, batch):
    tap = RouterTap(model, 1)
    actual = ActualRouting(tap)
    forward(model, batch)
    tap.selected = (tap.selected + 1) % tap.num_experts
    matched, total = actual.matched_pairs()
    assert matched < total


def test_hidden_is_the_output_of_the_previous_layer(model, batch):
    taps = [RouterTap(model, layer) for layer in (1, 2)]
    states = forward(model, batch)
    for tap in taps:
        assert torch.equal(tap.hidden, states[tap.layer])


def test_empty_mask_keeps_the_loss(model, batch):
    original, _ = window_losses(model, *batch)
    tap = RouterTap(model, 1)
    with tap.ablate([]):
        masked, _ = window_losses(model, *batch)
    assert torch.equal(original, masked)


def test_ablated_experts_are_never_used(model, batch):
    tap = RouterTap(model, 1)
    actual = ActualRouting(tap)
    forward(model, batch)
    before = tap.selected.clone()
    experts = torch.bincount(before.flatten(), minlength=tap.num_experts).topk(3).indices.tolist()
    assert actual.tokens_at(experts) > 0
    original, _ = window_losses(model, *batch)
    with tap.ablate(experts):
        changed, _ = window_losses(model, *batch)
        assert not torch.isin(tap.selected, torch.tensor(experts)).any()
        assert actual.tokens_at(experts) == 0
        matched, total = actual.matched_pairs()
        assert matched == total
    assert not torch.equal(original, changed)
    forward(model, batch)
    assert torch.equal(tap.selected, before)  # после выхода маска снята


def test_ablate_rejects_impossible_requests(model):
    tap = RouterTap(model, 1)
    with pytest.raises(ValueError), tap.ablate([tap.num_experts]):
        pass
    with pytest.raises(ValueError), tap.ablate(range(tap.num_experts - tap.top_k + 1)):
        pass


def test_window_loss_matches_unpadded_model_loss(model, batch):
    ids, mask = batch
    sums, tokens = window_losses(model, ids, mask, chunk=2)
    for row in range(len(ids)):
        length = int(mask[row].sum())
        with torch.no_grad():
            expected = model(input_ids=ids[row : row + 1, :length], labels=ids[row : row + 1, :length]).loss
        assert tokens[row] == length - 1
        assert sums[row] / tokens[row] == pytest.approx(expected.item(), rel=1e-4)

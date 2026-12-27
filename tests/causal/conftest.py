"""Крошечные случайные копии архитектур: проверяются хуки и счётчики, а не качество."""

import pytest
import torch
from transformers import GptOssConfig, GptOssForCausalLM, OlmoeConfig, OlmoeForCausalLM, Qwen2MoeConfig, Qwen2MoeForCausalLM

torch.set_num_threads(1)

COMMON = dict(vocab_size=97, hidden_size=32, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
              max_position_embeddings=64, attn_implementation="eager")


def build(name: str):
    torch.manual_seed(21)
    if name == "qwen":
        model = Qwen2MoeForCausalLM(Qwen2MoeConfig(**COMMON, intermediate_size=48, moe_intermediate_size=16,
                                                   shared_expert_intermediate_size=24, num_experts=12, num_experts_per_tok=4))
    elif name == "olmoe":
        model = OlmoeForCausalLM(OlmoeConfig(**COMMON, intermediate_size=16, num_experts=12, num_experts_per_tok=5))
    else:
        model = GptOssForCausalLM(GptOssConfig(**COMMON, head_dim=8, intermediate_size=32, num_local_experts=8,
                                               num_experts_per_tok=4, sliding_window=8,
                                               layer_types=["sliding_attention", "full_attention", "sliding_attention"]))
    return model.eval()


@pytest.fixture(params=["qwen", "olmoe", "gpt-oss"])
def model(request):
    return build(request.param)


@pytest.fixture
def batch():
    """Окна разной длины с паддингом справа; в паддинге мусор, чтобы его учёт был заметен."""
    generator = torch.Generator().manual_seed(3)
    ids = torch.randint(0, 97, (5, 20), generator=generator)
    length = torch.tensor([20, 17, 11, 6, 2])
    return ids, (torch.arange(20)[None] < length[:, None]).long()

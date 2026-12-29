"""Medusa heads on the tiny random model: zero initialisation, input shapes, parameter counts, save / load."""
import os

import pytest
import torch
from safetensors.torch import load_file

from grpo_medusa.common.tiny import make_tiny_model
from grpo_medusa.medusa.heads import MedusaHeads, count_parameters, load_heads, save_heads

ARCHS = ("medusa", "hydra")
WIDTH = 48


@pytest.fixture(scope="module")
def model():
    return make_tiny_model()


def make_heads(model, arch, depth=2, trained=False):
    torch.manual_seed(0)
    heads = MedusaHeads(dict(arch=arch, n_heads=4, width=WIDTH, depth=depth), model.lm_head.weight,
                        model.get_input_embeddings().weight)
    if trained:      # stand-in for training: the zero-initialised output layers become non-zero
        for mlp in heads.mlps:
            torch.nn.init.normal_(mlp[-1].weight, std=0.5)
    return heads


def inputs(model, k, *lead):
    """Random hidden states [*lead, d] and previous tokens [*lead, k]."""
    torch.manual_seed(k)
    return torch.randn(*lead, model.config.hidden_size), torch.randint(0, model.config.vocab_size, (*lead, k))


@pytest.mark.parametrize("arch", ARCHS)
def test_untrained_head_equals_base_head(model, arch):
    heads = make_heads(model, arch)
    for k in range(1, heads.n_heads + 1):
        h, prev = inputs(model, k, 5)
        assert torch.equal(heads.head_logits(k, h, prev), model.lm_head(h))


@pytest.mark.parametrize("arch", ARCHS)
def test_any_leading_dims(model, arch):
    heads = make_heads(model, arch, trained=True)
    h, prev = inputs(model, 3, 2, 3)
    out = heads.head_logits(3, h, prev)
    assert out.shape == (2, 3, model.config.vocab_size)
    assert not torch.allclose(out, model.lm_head(h), atol=1e-3)                    # the head does something
    flat = heads.head_logits(3, h.reshape(6, -1), prev.reshape(6, 3))
    assert torch.allclose(out.reshape(6, -1), flat, atol=1e-5)
    assert torch.allclose(heads.head_logits(3, h[1, 2], prev[1, 2]), out[1, 2], atol=1e-5)   # no leading dim at all


def test_medusa_heads_need_no_prev_tokens(model):
    heads = make_heads(model, "medusa", trained=True)
    h, prev = inputs(model, 2, 4)
    assert torch.equal(heads.head_logits(2, h), heads.head_logits(2, h, prev))


def test_parameter_counts(model):
    d, w = model.config.hidden_size, WIDTH
    medusa, hydra = make_heads(model, "medusa", depth=1), make_heads(model, "hydra", depth=1)
    assert count_parameters(medusa) == [d * w + w + w * d + d] * 4                 # W1_k, W2_k and their biases
    assert count_parameters(hydra) == [(k + 1) * d * w + w + w * d + d for k in (1, 2, 3, 4)]
    for heads in (medusa, hydra):   # the frozen LM head / embedding are neither parameters nor part of the state
        assert sum(p.numel() for p in heads.parameters()) == sum(count_parameters(heads))
        assert all(name.startswith("mlps.") for name in heads.state_dict())
    assert model.lm_head.weight.requires_grad and not medusa.lm_head.requires_grad


@pytest.mark.parametrize("arch", ARCHS)
def test_save_load_round_trip(model, arch, tmp_path):
    heads = make_heads(model, arch, trained=True)
    save_heads(heads, str(tmp_path))
    loaded = load_heads(str(tmp_path), model)
    for k in range(1, heads.n_heads + 1):
        h, prev = inputs(model, k, 3)
        assert torch.equal(loaded.head_logits(k, h, prev), heads.head_logits(k, h, prev))
    # The folder holds the head MLPs only: no tensor with a vocabulary-sized dimension, no copy of the LM head.
    assert sorted(os.listdir(tmp_path)) == ["config.json", "heads.safetensors"]
    saved = load_file(os.path.join(tmp_path, "heads.safetensors"))
    assert all(model.config.vocab_size not in t.shape for t in saved.values())
    assert sum(t.numel() for t in saved.values()) == sum(count_parameters(heads))
    assert loaded.lm_head.data_ptr() == model.lm_head.weight.data_ptr()            # referenced, not copied

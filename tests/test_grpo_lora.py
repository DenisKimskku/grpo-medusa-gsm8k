"""LoRA layer, injection, on/off switch, checkpoint round trip and merged export (CPU, tiny random model)."""
import copy
import shutil
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from grpo_medusa.common.constants import ARTIFACTS
from grpo_medusa.common.modelio import load_model, load_tokenizer
from grpo_medusa.common.tiny import make_tiny_model
from grpo_medusa.grpo.export import export_merged
from grpo_medusa.grpo.lora import TARGETS, LoRALinear, inject_lora, load_lora, lora_enabled, lora_state_dict


@pytest.fixture(scope="module")
def base():
    return make_tiny_model(seed=0)


@pytest.fixture
def ids():
    return torch.randint(0, 150000, (2, 12), generator=torch.Generator().manual_seed(0))


def lora_layers(model):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def randomize_B(model, seed=0):
    """Give every B a random value, as if training had already happened (a fresh B is zero)."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in lora_layers(model):
            layer.lora_B.normal_(0, 0.05, generator=generator)


def tuned_copy(base, seed=1):
    model = copy.deepcopy(base)
    inject_lora(model, r=4, alpha=8, seed=seed)
    randomize_B(model)
    return model


def test_inject_wraps_every_projection_and_freezes_the_rest(base):
    model = copy.deepcopy(base)
    original_weight = model.model.layers[0].self_attn.q_proj.weight
    params = inject_lora(model, r=4, alpha=8, seed=0)
    wrapped = {name for name, m in model.named_modules() if isinstance(m, LoRALinear)}
    assert len(wrapped) == len(TARGETS) * model.config.num_hidden_layers == 14
    assert {name.rsplit(".", 1)[1] for name in wrapped} == set(TARGETS)
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == {f"{name}.lora_{x}" for name in wrapped for x in "AB"}
    assert len(params) == len(trainable) and all(p.dtype == torch.float32 for p in params)
    assert model.lm_head.weight is model.model.embed_tokens.weight and not model.lm_head.weight.requires_grad
    # the wrapped module still looks like the nn.Linear it replaced, and the base state-dict keys are unchanged
    q = model.model.layers[0].self_attn.q_proj
    assert q.weight is original_weight and q.weight.shape == (64, 64) and q.bias is None
    assert {k for k in model.state_dict() if "lora_" not in k} == set(base.state_dict())
    assert q.lora_A.shape == (4, 64) and q.lora_B.shape == (64, 4) and q.scale == 2.0
    assert torch.count_nonzero(q.lora_B) == 0 and q.lora_A.abs().max() <= 1 / 64 ** 0.5 and q.lora_A.std() > 0.01


def test_fresh_lora_leaves_outputs_bit_identical(base, ids):
    model = copy.deepcopy(base)
    inject_lora(model, r=4, alpha=8)
    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, base(input_ids=ids).logits)


def test_initialisation_depends_on_the_seed_only(base):
    a, b, c = (copy.deepcopy(base) for _ in range(3))
    torch.manual_seed(1)
    params_a = inject_lora(a, 4, 8, seed=7)
    torch.manual_seed(2)                                    # the global generator must not matter
    params_b = inject_lora(b, 4, 8, seed=7)
    params_c = inject_lora(c, 4, 8, seed=8)
    assert all(torch.equal(x, y) for x, y in zip(params_a, params_b))
    assert not torch.equal(params_a[0], params_c[0])


def test_lora_factors_are_the_parameters_and_reproduce_the_forward_pass(base):
    """What a decode loop on raw weights is given: the float32 factors themselves, and the formula it has to apply."""
    model = tuned_copy(base)
    generator = torch.Generator().manual_seed(1)
    for layer in lora_layers(model):
        A, B, scale = layer.lora_factors()
        assert A is layer.lora_A and B is layer.lora_B and scale == layer.scale == 2.0      # no copies
        x = torch.randn(3, 5, layer.weight.shape[1], generator=generator)
        assert torch.equal(x @ layer.weight.T + scale * (x @ A.T) @ B.T, layer(x))
        assert (layer(x) - F.linear(x, layer.weight)).abs().max() > 1e-3                    # the update is not trivial


def test_switching_lora_off_restores_the_base_model_exactly(base, ids):
    model = tuned_copy(base)
    q = model.model.layers[0].self_attn.q_proj
    with torch.no_grad():
        reference, tuned = base(input_ids=ids).logits, model(input_ids=ids).logits
        assert (tuned - reference).abs().max() > 1e-2
        with lora_enabled(model, False):
            assert torch.equal(model(input_ids=ids).logits, reference)
            assert q.lora_factors() is None                             # raw-weight code sees the base model too
        assert torch.equal(model(input_ids=ids).logits, tuned)          # back on when the block ends
        assert q.lora_factors() is not None
    with pytest.raises(RuntimeError):
        with lora_enabled(model, False):
            raise RuntimeError("interrupted")
    assert all(layer.enabled for layer in lora_layers(model))           # ... also after an exception


def test_bfloat16_base_with_float32_lora(ids):
    """The GPU configuration, run on the CPU: bfloat16 base weights and activations, float32 LoRA matrices."""
    model = make_tiny_model(dtype=torch.bfloat16)
    params = inject_lora(model, r=4, alpha=8)
    randomize_B(model)
    logits = model(input_ids=ids).logits
    assert logits.dtype == torch.bfloat16
    logits.float().logsumexp(-1).sum().backward()
    assert all(p.dtype == p.grad.dtype == torch.float32 and p.grad.abs().max() > 0 for p in params)
    q = model.model.layers[0].self_attn.q_proj
    A, B, scale = q.lora_factors()
    assert q.weight.dtype == torch.bfloat16 and A.dtype == B.dtype == torch.float32
    x = torch.randn(3, 64, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    with torch.no_grad():       # the factors applied in the dtype of the activations are exactly the forward pass
        assert torch.equal(x @ q.weight.T + scale * (x @ A.to(x.dtype).T) @ B.to(x.dtype).T, q(x))


def test_a_bfloat16_merge_is_not_the_forward_pass():
    """Why lora_factors() hands out the factors and not a merged weight. The base weights sit exactly on the
    bfloat16 grid; an update of 1e-5 per weight is below half a grid step for most of them, so W + scale * B @ A
    rounds back to W there. The forward pass adds the low-rank OUTPUT instead (rounded to the bfloat16 grid of the
    layer output). The two are different functions, and a sampler has to use the one the trainer differentiates."""
    model = make_tiny_model(dtype=torch.bfloat16)
    inject_lora(model, r=4, alpha=8)
    q = model.model.layers[0].self_attn.q_proj
    x = torch.randn(64, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)      # one activation vector
    with torch.no_grad():
        q.lora_B.fill_(1e-5)
        q.lora_A.copy_(0.125 * x.float().sign().expand(4, -1))          # A within its initial range, aligned with x
        update = q.scale * q.lora_B @ q.lora_A                          # 1e-5 in every entry (up to its sign)
        merged = (q.weight.float() + update).to(torch.bfloat16)
        exact = (update @ x.float()).sum()                              # what the update adds to the summed output
        shown_by_forward = (q(x) - F.linear(x, q.weight)).float().sum() / exact
        shown_by_merge = (F.linear(x, merged) - F.linear(x, q.weight)).float().sum() / exact
    print(f"merge leaves {float((merged == q.weight).float().mean()):.0%} of the weights unchanged; share of the "
          f"update in the output: forward {float(shown_by_forward):.2f}, merged weight {float(shown_by_merge):.2f}")
    assert (merged == q.weight).float().mean() > 0.8
    assert shown_by_forward > 0.6 and shown_by_merge < 0.4


def test_lora_state_dict_round_trip(base, ids):
    model = tuned_copy(base, seed=1)
    state = lora_state_dict(model)
    assert set(state) == {k for k in model.state_dict() if "lora_" in k} and len(state) == 28
    other = copy.deepcopy(base)
    inject_lora(other, r=4, alpha=8, seed=2)                # different A, zero B
    load_lora(other, state)
    with torch.no_grad():
        assert torch.equal(other(input_ids=ids).logits, model(input_ids=ids).logits)
    randomize_B(model, seed=5)                              # the saved tensors are copies, not views of the model
    assert torch.equal(state["model.layers.0.self_attn.q_proj.lora_B"], other.model.layers[0].self_attn.q_proj.lora_B)
    with pytest.raises(AssertionError):
        load_lora(other, {"model.layers.9.self_attn.q_proj.lora_A": torch.zeros(4, 64)})


def test_export_merged_round_trip(base, ids):
    """LoRA checkpoint -> merged float32 model directory -> from_pretrained: same logits, no LoRA modules left."""
    model = tuned_copy(base)
    scratch = ARTIFACTS / "scratch"                         # ~50 MB of files: not on the small root disk
    scratch.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=scratch))
    try:
        torch.save(dict(iteration=3, config=dict(lora_r=4, lora_alpha=8), lora=lora_state_dict(model)), out / "ckpt.pt")
        export_merged(out / "ckpt.pt", out / "merged", base_model=copy.deepcopy(base))
        merged = load_model(str(out / "merged"), "float32", "cpu")      # the loader used by evaluation and Stage 2
        tok = load_tokenizer(str(out / "merged"))
    finally:
        shutil.rmtree(out)
    assert type(merged) is type(base) and not lora_layers(merged)
    assert set(merged.state_dict()) == set(base.state_dict())
    assert all(p.dtype == torch.float32 for p in merged.parameters())
    assert tok.convert_tokens_to_ids("<|im_end|>") == 151645
    with torch.no_grad():
        assert torch.allclose(merged(input_ids=ids).logits, model(input_ids=ids).logits, atol=1e-5)
        assert (merged(input_ids=ids).logits - base(input_ids=ids).logits).abs().max() > 1e-2


def test_export_average_of_checkpoints(base):
    """Several checkpoints: the merged weight is the base weight plus the MEAN of their updates scale * B @ A."""
    scratch = ARTIFACTS / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=scratch))
    name = "model.layers.0.self_attn.q_proj."
    try:
        updates = []
        for i, seed in enumerate((1, 2)):
            model = tuned_copy(base)
            randomize_B(model, seed=seed)
            state = lora_state_dict(model)
            updates.append(2.0 * state[name + "lora_B"] @ state[name + "lora_A"])       # scale = alpha / r = 8 / 4
            torch.save(dict(iteration=i, config=dict(lora_r=4, lora_alpha=8), lora=state), out / f"ckpt{i}.pt")
        export_merged([out / "ckpt0.pt", out / "ckpt1.pt"], out / "merged", base_model=copy.deepcopy(base))
        merged = load_model(str(out / "merged"), "float32", "cpu")
    finally:
        shutil.rmtree(out)
    expected = base.state_dict()[name + "weight"] + (updates[0] + updates[1]) / 2
    assert torch.allclose(merged.state_dict()[name + "weight"], expected, atol=1e-6)
    assert (updates[0] - updates[1]).abs().max() > 1e-3                                   # the two updates differ

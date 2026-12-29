"""The GRPO math: reward, advantages, per-token loss, chunked log-probs and the two-stage gradient (CPU, tiny model).

Every model-based check compares grpo_medusa/grpo/objective.py with an independent reference written here: one unpadded
sequence at a time, full logits, log_softmax(logits / tau), plain autograd.
"""
import copy
import math

import pytest
import torch

from grpo_medusa.common.tiny import make_tiny_model
from grpo_medusa.grpo.lora import LoRALinear, inject_lora, lora_enabled
from grpo_medusa.grpo.objective import (accumulate_gradients, answer_reward, build_microbatches, group_advantages,
                               grpo_token_loss, pack_microbatches, token_logprobs)

PAD, TAU, BUDGET = 151643, 0.7, 40


# ---------------------------------------------------------------------------------------------------- reward
@pytest.mark.parametrize("text,gold,finished,reward,strict", [
    ("3 + 4 = 7\n#### 7", 7.0, True, 1.0, True),                        # correct, in the requested form
    ("#### 1,234.50", 1234.5, True, 1.0, True),
    ("The answer is \\boxed{7}.", 7.0, True, 0.8, False),               # correct, found by the \boxed rule
    ("So she has 7 apples", 7.0, True, 0.8, False),                     # correct, found by the last-number rule
    ("#### 8", 7.0, True, 0.0, True),                                   # wrong: the format alone earns nothing
    ("I do not know", 7.0, True, 0.0, False),                           # no answer
    ("<think>\n3 + 4 = 7\n</think>\n\n#### 7", 7.0, True, 1.0, True),   # thinking mode, reasoning block closed
    ("<think>\n3 + 4 = 7 so #### 7", 7.0, True, 0.0, False),            # reasoning block never closed
    ("3 + 4 = 7\n#### 7", 7.0, False, 0.0, True),                       # cut off by max_new_tokens
    ("The answer is \\boxed{7}.", 7.0, False, 0.0, False),
])
def test_answer_reward(text, gold, finished, reward, strict):
    assert answer_reward(text, gold, finished) == (reward, strict)


def test_answer_reward_other_format_value_comes_from_the_config():
    assert answer_reward("so it is 7", 7.0, True, reward_other_format=0.25) == (0.25, False)
    assert answer_reward("#### 7", 7.0, True, reward_other_format=0.25) == (1.0, True)


# ------------------------------------------------------------------------------------------------ advantages
REWARDS = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [1.0, 0.8, 0.0, 0.0]])


def test_advantages_std_hand_computed():
    adv, mixed = group_advantages(REWARDS, "std")
    expected = torch.tensor([
        [1.7321, -0.5774, -0.5774, -0.5774],    # mean 0.25, std sqrt(0.25 * 0.75) = 0.4330
        [1.0, 1.0, -1.0, -1.0],                 # mean 0.5, std 0.5
        [1.2074, 0.7684, -0.9879, -0.9879]])    # mean 0.45, std sqrt(0.2075) = 0.4555
    assert torch.allclose(adv, expected, atol=1e-4) and mixed.tolist() == [True, True, True]
    assert torch.allclose(adv.mean(dim=1), torch.zeros(3), atol=1e-6)
    assert torch.allclose(adv.pow(2).mean(dim=1), torch.ones(3), atol=1e-4)     # unit variance in every group


def test_advantages_mean_hand_computed():
    adv, mixed = group_advantages(REWARDS, "mean")
    expected = torch.tensor([[0.75, -0.25, -0.25, -0.25], [0.5, 0.5, -0.5, -0.5], [0.55, 0.35, -0.45, -0.45]])
    assert torch.allclose(adv, expected, atol=1e-6) and mixed.tolist() == [True, True, True]


@pytest.mark.parametrize("adv_norm", ["std", "mean"])
def test_all_equal_groups_have_exactly_zero_advantage_and_are_flagged(adv_norm):
    rewards = torch.tensor([[1.0] * 8, [0.0] * 8, [0.8] * 8, [0.8] * 7 + [1.0]])
    adv, mixed = group_advantages(rewards, adv_norm)
    assert mixed.tolist() == [False, False, False, True]
    assert torch.isfinite(adv).all()                        # std = 0 does not divide by zero
    # The float32 mean of eight 0.8s is 6e-8 away from 0.8; without the mask that group would get A = -0.056 ("std").
    assert (rewards[2] - rewards[2].mean()).abs().max() > 0
    assert torch.count_nonzero(adv[:3]) == 0 and torch.count_nonzero(adv[3]) == 8


def test_unknown_advantage_mode_is_rejected():
    with pytest.raises(AssertionError):
        group_advantages(REWARDS, "rank")


# ------------------------------------------------------------------------------------------- per-token loss
def test_token_loss_clip_and_sign_conventions():
    eps = 0.2
    ratio = torch.tensor([1.0, 1.5, 0.5, 1.0, 1.5, 0.5, 1.1, 0.9])
    adv = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 2.0, -2.0])
    logp_old = torch.tensor([-1.0, -2.0, -0.5, -3.0, -1.5, -2.5, -1.0, -1.0])
    logp_new = (logp_old + ratio.log()).requires_grad_(True)
    loss, (pg, kl, rho, clipped) = grpo_token_loss(logp_new, logp_old, None, adv, eps, beta=0.0)
    # A > 0:  rho 1.0 -> -1     rho 1.5 -> clipped at 1.2: -1.2      rho 0.5 (moved the wrong way: not clipped) -> -0.5
    # A < 0:  rho 1.0 -> +1     rho 1.5 (wrong way: not clipped) -> +1.5      rho 0.5 -> clipped at 0.8: +0.8
    assert torch.allclose(loss, torch.tensor([-1.0, -1.2, -0.5, 1.0, 1.5, 0.8, -2.2, 1.8]), atol=1e-6)
    assert torch.equal(loss, pg) and torch.count_nonzero(kl) == 0 and torch.allclose(rho, ratio, atol=1e-6)
    assert clipped.tolist() == [0, 1, 0, 0, 0, 1, 0, 0]
    # d loss / d logp_new = -A * rho where the unclipped branch is active, 0 where the clip is active.
    # Negative for A > 0: gradient descent raises the log-prob of tokens from better-than-average completions.
    (grad,) = torch.autograd.grad(loss.sum(), logp_new)
    assert torch.allclose(grad, torch.tensor([-1.0, 0.0, -0.5, 1.0, 1.5, 0.0, -2.2, 1.8]), atol=1e-6)
    assert not pg.requires_grad                             # the record is detached


def test_token_loss_kl_term():
    logp_new = torch.full((3,), -1.0, requires_grad=True)
    d = torch.tensor([0.0, math.log(2.0), -math.log(2.0)])      # d = logp_ref - logp_new
    loss, (pg, kl, _, _) = grpo_token_loss(logp_new, logp_new.detach(), logp_new.detach() + d, torch.zeros(3), 0.2, 0.5)
    # exp(d) - d - 1:   0      2 - ln 2 - 1 = 0.30685      0.5 + ln 2 - 1 = 0.19315
    assert torch.allclose(kl, torch.tensor([0.0, 0.306853, 0.193147]), atol=1e-6)
    assert torch.allclose(loss, 0.5 * kl) and torch.count_nonzero(pg) == 0
    # d KL / d logp_new = 1 - exp(d): the log-prob is pulled towards the reference from either side, 0 when equal
    (grad,) = torch.autograd.grad(loss.sum(), logp_new)
    assert torch.allclose(grad, 0.5 * torch.tensor([0.0, -1.0, 0.5]), atol=1e-6)


def test_kl_term_is_an_unbiased_estimate_of_kl_new_ref():
    generator = torch.Generator().manual_seed(0)
    p = torch.softmax(torch.randn(6, generator=generator), dim=0)       # pi_new
    q = torch.softmax(torch.randn(6, generator=generator), dim=0)       # pi_ref
    _, (_, kl, _, _) = grpo_token_loss(p.log(), p.log(), q.log(), torch.zeros(6), 0.2, 1.0)
    expectation_under_new_policy = (p * kl).sum()
    assert torch.allclose(expectation_under_new_policy, (p * (p / q).log()).sum(), atol=1e-6)
    assert (kl >= 0).all()


# --------------------------------------------------------------------------------------------- micro-batches
def test_pack_microbatches():
    lengths = [10, 3, 8, 8, 2]
    assert pack_microbatches(lengths, 20) == [[0, 2], [3, 1], [4]]      # rows x longest row <= 20
    assert pack_microbatches(lengths, 10 ** 6) == [[0, 2, 3, 1, 4]]     # longest first, ties in input order
    assert pack_microbatches([50, 5], 20) == [[0], [1]]                 # an over-long sequence travels alone


def test_build_microbatches_layout_and_weights():
    sequences = [([1, 2, 3], [10, 11], 0.5), ([4, 5], [20, 21, 22, 23], -1.0), ([6], [30], 2.0)]
    (mb,) = build_microbatches(sequences, 3, 7, 100, "token", pad_id=0, device="cpu")       # all 3 rollouts are kept
    assert mb.input_ids.tolist() == [[4, 5, 20, 21, 22, 23], [1, 2, 3, 10, 11, 0], [6, 30, 0, 0, 0, 0]]
    assert mb.targets.tolist() == [20, 21, 22, 23, 10, 11, 30]
    assert mb.rows.tolist() == [0, 0, 0, 0, 1, 1, 2] and mb.cols.tolist() == [1, 2, 3, 4, 2, 3, 0]
    assert torch.equal(mb.input_ids[mb.rows, mb.cols + 1], mb.targets)  # each target follows its predicting position
    assert mb.adv.tolist() == [-1.0, -1.0, -1.0, -1.0, 0.5, 0.5, 2.0]
    assert mb.logp_old is None and mb.logp_ref is None
    assert torch.allclose(mb.weight, torch.full((7,), 1 / 7))           # one mean over all 7 generated tokens
    (mb,) = build_microbatches(sequences, 3, 7, 100, "sequence", pad_id=0, device="cpu")
    assert torch.allclose(mb.weight, torch.tensor([1 / 12] * 4 + [1 / 6] * 2 + [1 / 3]))    # 1 / (3 rollouts * |o_i|)
    # Two more rollouts with 13 tokens were dropped (all-equal groups): 5 rollouts and 20 tokens enter the mean.
    (mb,) = build_microbatches(sequences, 5, 20, 100, "token", pad_id=0, device="cpu")
    assert torch.allclose(mb.weight, torch.full((7,), 1 / 20))
    (mb,) = build_microbatches(sequences, 5, 20, 100, "sequence", pad_id=0, device="cpu")
    assert torch.allclose(mb.weight, torch.tensor([1 / 20] * 4 + [1 / 10] * 2 + [1 / 5]))   # 1 / (5 rollouts * |o_i|)
    for length_norm, kept_share in (("token", 7 / 20), ("sequence", 3 / 5)):    # several micro-batches: same weights
        batches = build_microbatches(sequences, 5, 20, 6, length_norm, pad_id=0, device="cpu")
        assert len(batches) == 3 and sum(float(mb.weight.sum()) for mb in batches) == pytest.approx(kept_share)
    with pytest.raises(AssertionError):
        build_microbatches(sequences, 3, 7, 100, "batch", pad_id=0, device="cpu")


# ------------------------------------------------------------------------------- log-probs and gradients
N_ROLLOUTS, N_ROLLOUT_TOKENS = 8, 50    # the iteration: the 5 kept sequences below (31 tokens) + 3 dropped rollouts


@pytest.fixture(scope="module")
def base():
    return make_tiny_model(seed=0)


def make_policy(base, random_b=True, checkpointing=True, dtype=torch.float32):
    """Tiny model + LoRA. random_b: B gets random values, i.e. the policy differs from the reference model."""
    model = copy.deepcopy(base).to(dtype)
    params = inject_lora(model, r=4, alpha=8, seed=1)
    if checkpointing:
        model.gradient_checkpointing_enable()
    if random_b:
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, LoRALinear):
                    m.lora_B.normal_(0, 0.05, generator=generator)
    return model, params


def make_sequences():
    """Five (prompt, completion, advantage) triples of different lengths: padding and several micro-batches."""
    generator = torch.Generator().manual_seed(0)
    shapes, advantages = [(5, 9), (8, 3), (4, 12), (6, 6), (7, 1)], [1.5, -0.5, 0.7, -1.2, 0.3]
    return [(torch.randint(0, 150000, (p,), generator=generator).tolist(),
             torch.randint(0, 150000, (g,), generator=generator).tolist(), a) for (p, g), a in zip(shapes, advantages)]


def make_batches(sequences, length_norm):
    return build_microbatches(sequences, N_ROLLOUTS, N_ROLLOUT_TOKENS, BUDGET, length_norm, PAD, "cpu")


def naive_logprobs(model, prompt, gen, tau=TAU):
    """Reference: full logits of ONE unpadded sequence, log_softmax(logits / tau), pick the generated tokens."""
    logits = model(input_ids=torch.tensor([prompt + gen])).logits[0]
    logp = torch.log_softmax(logits / tau, dim=-1)
    positions = torch.arange(len(prompt) - 1, len(prompt) + len(gen) - 1)
    return logp[positions, torch.tensor(gen)]


def per_sequence(sequences, batches):
    """Yield (sequence, micro-batch, slice of that sequence's tokens in the micro-batch's flat [N] tensors)."""
    members = pack_microbatches([len(prompt) + len(gen) for prompt, gen, _ in sequences], BUDGET)
    for mb, indices in zip(batches, members):
        start = 0
        for i in indices:
            yield sequences[i], mb, slice(start, start + len(sequences[i][1]))
            start += len(sequences[i][1])


def assert_same_gradients(params, reference):
    assert max(float(g.abs().max()) for g in reference) > 1e-3          # the comparison is not between zeros
    for p, g in zip(params, reference):
        assert torch.allclose(p.grad, g, rtol=1e-4, atol=1e-6)


def test_chunked_logprobs_equal_naive_full_logits(base):
    model, _ = make_policy(base)
    sequences = make_sequences()
    batches = make_batches(sequences, "token")
    assert len(batches) == 2 and any((mb.input_ids == PAD).any() for mb in batches)     # padded, several batches
    for mb in batches:
        mb.logp_old = token_logprobs(model, mb, TAU, chunk=7)
        with lora_enabled(model, False):
            mb.logp_ref = token_logprobs(model, mb, TAU, chunk=7)
        for chunk in (1, 1000):                             # the chunk size does not change the result
            assert torch.allclose(token_logprobs(model, mb, TAU, chunk), mb.logp_old, atol=1e-5)
        assert not torch.allclose(token_logprobs(model, mb, 1.0, 7), mb.logp_old, atol=1e-2)    # tau matters
    with torch.no_grad():
        for (prompt, gen, _), mb, part in per_sequence(sequences, batches):
            assert torch.allclose(mb.logp_old[part], naive_logprobs(model, prompt, gen), atol=1e-5)
            assert torch.allclose(mb.logp_ref[part], naive_logprobs(base, prompt, gen), atol=1e-5)
            assert not torch.allclose(mb.logp_ref[part], mb.logp_old[part], atol=1e-3)
    assert not mb.logp_old.requires_grad and all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("length_norm", ["token", "sequence"])
@pytest.mark.parametrize("checkpointing", [True, False])
def test_two_stage_gradient_equals_naive_autograd(base, length_norm, checkpointing):
    """Full loss (clip active on some tokens, beta > 0), several micro-batches and chunks, vs. one naive graph.
    The mean runs over all rollouts of the iteration: 50 tokens resp. 8 rollouts, of which only 31 / 5 are kept."""
    model, params = make_policy(base, checkpointing=checkpointing)
    sequences, eps, beta = make_sequences(), 0.2, 0.3
    batches = make_batches(sequences, length_norm)
    for mb in batches:
        # shifted "old" log-probs: ratios of about 0.67, 1.49, 1 and 0.9 in turn, so every branch of the loss is used
        shift = torch.tensor([0.4, -0.4, 0.0, 0.1]).repeat(len(mb.targets))[:len(mb.targets)]
        mb.logp_old = token_logprobs(model, mb, TAU, 7) + shift
        with lora_enabled(model, False):
            mb.logp_ref = token_logprobs(model, mb, TAU, 7)
    pg, kl, ratio, clipped = torch.cat([accumulate_gradients(model, mb, TAU, eps, beta, chunk=7) for mb in batches], 1)
    adv = torch.cat([mb.adv for mb in batches])
    assert torch.equal(clipped.bool(), ((adv > 0) & (ratio > 1 + eps)) | ((adv < 0) & (ratio < 1 - eps)))
    assert 5 <= clipped.sum() <= len(clipped) - 5 and kl.min() > 0     # both branches of the min are well represented
    assert not model.training and model.lm_head.weight.grad is None     # eval mode again; base weights untouched

    total = 0.0
    for (prompt, gen, a), mb, part in per_sequence(sequences, batches):
        logp = naive_logprobs(model, prompt, gen)
        rho = torch.exp(logp - mb.logp_old[part])
        surrogate = torch.minimum(rho * a, torch.clamp(rho, 1 - eps, 1 + eps) * a)
        d = mb.logp_ref[part] - logp
        token_loss = -surrogate + beta * (torch.exp(d) - d - 1)
        total = total + (token_loss.sum() / N_ROLLOUT_TOKENS if length_norm == "token" else
                         token_loss.mean() / N_ROLLOUTS)
    assert_same_gradients(params, torch.autograd.grad(total, params))
    weight = torch.cat([mb.weight for mb in batches])
    assert float(((pg + beta * kl) * weight).sum()) == pytest.approx(float(total), rel=1e-5)


def test_single_update_is_the_plain_policy_gradient(base):
    """One update per rollout: logp_old stays None and the gradient pass uses its own detached log-probs. The ratio
    is exactly 1, nothing is clipped, and the gradient is -(1/N) sum_i A_i sum_t grad log pi(o_it), N = 50 tokens of
    all rollouts. A separate no-grad pass for logp_old (what several updates per rollout use) gives the same."""
    model, params = make_policy(base)
    sequences = make_sequences()
    batches = make_batches(sequences, "token")
    pg, kl, ratio, clipped = torch.cat([accumulate_gradients(model, mb, TAU, 0.2, 0.0, chunk=7) for mb in batches], 1)
    assert (ratio - 1).abs().max() == 0 and clipped.sum() == 0 and torch.count_nonzero(kl) == 0
    assert torch.equal(pg, -torch.cat([mb.adv for mb in batches]))      # the loss value is just -A per token

    policy_gradient_loss = -sum(a * naive_logprobs(model, prompt, gen).sum() for prompt, gen, a in sequences) / 50
    assert_same_gradients(params, torch.autograd.grad(policy_gradient_loss, params))

    single_update = [p.grad.clone() for p in params]
    for p in params:
        p.grad = None
    for mb in batches:
        mb.logp_old = token_logprobs(model, mb, TAU, 7)
    records = torch.cat([accumulate_gradients(model, mb, TAU, 0.2, 0.0, chunk=7) for mb in batches], 1)
    assert (records[2] - 1).abs().max() == 0                # the no-grad pass reproduces the gradient pass bit for bit
    assert all(torch.equal(p.grad, g) for p, g in zip(params, single_update))


def test_kl_and_its_gradient_vanish_while_b_is_zero(base):
    """Before the first update the policy IS the reference model: KL = 0 exactly, and even a large beta leaves the
    gradient equal to the plain policy gradient. A gets no gradient yet, because d/dA goes through B = 0."""
    model, params = make_policy(base, random_b=False)
    sequences = make_sequences()
    batches = make_batches(sequences, "sequence")
    for mb in batches:
        with lora_enabled(model, False):
            mb.logp_ref = token_logprobs(model, mb, TAU, 7)
        assert torch.equal(mb.logp_ref, token_logprobs(model, mb, TAU, 7))
    pg, kl, ratio, clipped = torch.cat([accumulate_gradients(model, mb, TAU, 0.2, 5.0, chunk=7) for mb in batches], 1)
    assert torch.count_nonzero(kl) == 0 and (ratio - 1).abs().max() == 0

    policy_gradient_loss = -sum(a * naive_logprobs(model, prompt, gen).mean()
                                for prompt, gen, a in sequences) / N_ROLLOUTS
    assert_same_gradients(params, torch.autograd.grad(policy_gradient_loss, params))
    assert all(torch.count_nonzero(p.grad) == 0 for p in params[0::2])      # the A matrices
    assert all(torch.count_nonzero(p.grad) > 0 for p in params[1::2])       # the B matrices


def test_bfloat16_policy_matches_float32(base):
    """The GPU numerics on the CPU: bfloat16 base model and activations under bfloat16 autocast, float32 LoRA.
    The same code runs, a no-grad pass still reproduces the gradient pass bit for bit (ratio exactly 1), and
    log-probs, KL and gradient agree with the float32 computation up to bfloat16 rounding."""
    sequences, result = make_sequences(), {}
    for dtype in (torch.float32, torch.bfloat16):
        model, params = make_policy(base, dtype=dtype)
        batches = make_batches(sequences, "token")
        for mb in batches:
            mb.logp_old = token_logprobs(model, mb, TAU, 7)
            with lora_enabled(model, False):
                mb.logp_ref = token_logprobs(model, mb, TAU, 7)
        records = [accumulate_gradients(model, mb, TAU, 0.2, 0.05, chunk=7) for mb in batches]
        pg, kl, ratio, clipped = torch.cat(records, dim=1)
        assert (ratio - 1).abs().max() == 0 and clipped.sum() == 0
        assert all(p.dtype == p.grad.dtype == torch.float32 for p in params)
        gradient = torch.cat([p.grad.flatten() for p in params])
        result[dtype] = (torch.cat([mb.logp_old for mb in batches]), kl.mean(), gradient)
    (logp32, kl32, grad32), (logp16, kl16, grad16) = result[torch.float32], result[torch.bfloat16]
    cosine = torch.nn.functional.cosine_similarity(grad32, grad16, dim=0)
    print(f"bfloat16 vs float32: max |logp diff| {float((logp16 - logp32).abs().max()):.4f}, "
          f"KL {float(kl16):.5f} vs {float(kl32):.5f}, gradient cosine {float(cosine):.5f}")
    assert logp16.dtype == torch.float32 and torch.allclose(logp16, logp32, atol=0.02)
    assert float(kl16) == pytest.approx(float(kl32), rel=0.05) and kl32 > 0.01
    assert cosine > 0.98

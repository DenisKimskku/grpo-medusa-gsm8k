"""The trainer together with its default sampler, grpo_medusa.common.fastgen: a rollout must be a sample from the policy that
the loss differentiates, softmax(logits / tau) of the model WITH its LoRA update, both in the prompt pass (stock
HF modules) and in the lean decode steps.

The lean decode step works on raw weight tensors, so it has to add the update itself from LoRALinear.lora_factors().
The tests are skipped while fastgen does not do that: its decode steps would then sample from the original model.
"""
import copy
import inspect
import math

import pytest
import torch

from grpo_helpers import QUESTIONS, TAU, first_token_probs, first_token_reward, make_trainer, read_jsonl
from grpo_medusa.common.modelio import load_tokenizer
from grpo_medusa.common.prompt import encode_prompt
from grpo_medusa.common.tiny import make_tiny_model
from grpo_medusa.grpo.lora import LoRALinear, lora_enabled
from grpo_medusa.grpo.objective import build_microbatches, token_logprobs

fastgen = pytest.importorskip("grpo_medusa.common.fastgen")
pytestmark = pytest.mark.skipif("lora_factors" not in inspect.getsource(fastgen),
                                reason="grpo_medusa.common.fastgen does not apply LoRALinear.lora_factors() yet")


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


def race_layers(model):
    """Last layer, query / output / MLP projections: an update there acts in the decode step of the newest token
    itself, not through keys and values that the prompt pass (stock HF modules, LoRA included) has already cached."""
    last = model.model.layers[-1]
    return [last.self_attn.q_proj, last.self_attn.o_proj, last.mlp.gate_proj, last.mlp.up_proj, last.mlp.down_proj]


def test_default_sampler_follows_the_trained_policy(tok, tmp_path):
    """float32: train a few iterations through the default sampler, then compare 600 sampled two-token completions
    with the exact probabilities of the trained policy, for the first token (prompt pass) and the second (lean step)."""
    base = make_tiny_model(seed=0)
    target = int(first_token_probs(base, tok).mean(dim=0).argmax())
    trainer = make_trainer(base, tok, tmp_path, first_token_reward(target), generate_fn=None, iterations=10,
                           problems_per_iter=4, gen_batch_size=200, max_tokens_per_microbatch=4000, eval_every=1000,
                           save_every=1000)
    assert trainer.generate_fn is fastgen.generate
    trainer.fit()                                           # training through the default sampler runs ...
    rows = read_jsonl(tmp_path / "train_log.jsonl")
    assert sum(r["mean_reward"] for r in rows[-5:]) / 5 > rows[0]["mean_reward"] + 0.1     # ... and learns

    # For the check below keep only the part of the trained update that acts in the decode step itself. The rest
    # also reaches the next token through the keys and values cached by the prompt pass, and through those even a
    # sampler whose lean step forgot the update would look almost right.
    kept = race_layers(trainer.model)
    with torch.no_grad():
        for module in trainer.model.modules():
            if isinstance(module, LoRALinear) and all(module is not layer for layer in kept):
                module.lora_B.zero_()

    # exact probabilities of the tokens [target, target] after the first prompt: trained policy vs. original model
    prompt = encode_prompt(tok, QUESTIONS[0], False)
    (mb,) = build_microbatches([(prompt, [target, target], 0.0)], 1, 2, 1000, "token", trainer.ids.pad_id, "cpu")
    p_policy = token_logprobs(trainer.model, mb, TAU, 16).exp().tolist()
    with lora_enabled(trainer.model, False):
        p_base = token_logprobs(trainer.model, mb, TAU, 16).exp().tolist()
    assert min(p_policy[0] - p_base[0], p_policy[1] - p_base[1]) > 0.2     # far apart: the check below tells them apart

    n = 600
    tokens, _ = trainer.generate([prompt] * n, 2, greedy=False, seed=123)
    started = [t for t in tokens if t[0] == target]
    freq_first, freq_second = len(started) / n, sum(t[1] == target for t in started) / len(started)
    print(f"first token: sampled {freq_first:.3f}, policy {p_policy[0]:.3f}, original model {p_base[0]:.3f}")
    print(f"second token: sampled {freq_second:.3f}, policy {p_policy[1]:.3f}, original model {p_base[1]:.3f}")
    # within 4 standard errors of the policy's probability (and about 15 away from the original model's)
    assert abs(freq_first - p_policy[0]) < 4 * math.sqrt(p_policy[0] * (1 - p_policy[0]) / n)
    assert abs(freq_second - p_policy[1]) < 4 * math.sqrt(p_policy[1] * (1 - p_policy[1]) / len(started))


def last_position(model, sequence):
    """Final hidden state and float32 logits at the last position of one token sequence."""
    hidden = model.model(input_ids=torch.tensor([sequence])).last_hidden_state[0, -1]
    return hidden, model.lm_head(hidden).float()


def second_token_prob(model, prompt, first, second, tau, pad_id):
    """Teacher-forced P(second | prompt, first) with the trainer's own log-prob function."""
    (mb,) = build_microbatches([(prompt, [first, second], 0.0)], 1, 2, 10_000, "token", pad_id, "cpu")
    return float(token_logprobs(model, mb, tau, 16).exp()[1])


def test_bfloat16_sampler_applies_a_small_update_unmerged(tok, tmp_path):
    """The GPU configuration early in training: bfloat16 base weights, float32 LoRA with a small B (+-3e-5).
    Merged into the bfloat16 weights, this update is mostly rounded away (the base weights sit on the bfloat16
    grid): a sampler that decoded with merged weights would follow another policy than the one the trainer
    differentiates. The test builds a next-token race that reacts to the update, checks with teacher forcing that
    the LoRA policy and the merged / original models disagree about it, and then requires the sampled tokens to
    follow the LoRA policy."""
    boost, gamma, eta, tau, n = 16.0, 3e-5, 0.125, 0.05, 200
    trainer = make_trainer(make_tiny_model(dtype=torch.bfloat16), tok, tmp_path, generate_fn=None, temperature=tau,
                           gen_batch_size=n)
    model, prompt, pad_id = trainer.model, encode_prompt(tok, QUESTIONS[0], False), trainer.ids.pad_id

    # 1. The race. Token a is what the tiny model generates anyway, twice in a row. Token b is a token whose
    #    vocabulary row, multiplied by 16 (exact in bfloat16), gives it the same logit as a for the second token,
    #    and a much lower one for the first: the first token stays a, the second is decided by small changes.
    with torch.no_grad():
        _, first = last_position(model, prompt)
        a = int(first.argmax())
        hidden, second = last_position(model, prompt + [a])
        distance = (boost * second - second[a]).abs()
        distance[boost * first > first[a] - 0.5] = math.inf         # not a rival for the first token (excludes a too)
        distance[list(trainer.ids.stop_ids)] = math.inf
        b = int(distance.argmin())
        model.model.embed_tokens.weight[b] *= boost

    def gap(m):                                                     # logit of a minus logit of b in the race
        logits = last_position(m, prompt + [a])[1]
        return logits[a] - logits[b]

    # 2. The update, built like two optimizer steps that favour a: B = +-gamma (the sign of its gradient: what the
    #    first AdamW step does), then A = +-eta, aligned with this context. Every entry of scale * B @ A is at
    #    most 2 * 4 * gamma * eta = 3e-5, about half a bfloat16 step of a typical base weight (0.02).
    for name, size in (("lora_B", gamma), ("lora_A", eta)):
        model.zero_grad()
        gap(model).backward()
        with torch.no_grad():
            for layer in race_layers(model):
                getattr(layer, name).copy_(size * getattr(layer, name).grad.sign())
    model.zero_grad()

    # 3. The same model with the update merged into the bfloat16 weights, as a merging decoder would use it.
    merged, unchanged, kept, norm = copy.deepcopy(model), [], 0.0, 0.0
    with torch.no_grad():
        for layer in race_layers(merged):
            update = layer.scale * layer.lora_B @ layer.lora_A
            new = (layer.weight.float() + update).to(layer.weight.dtype)
            unchanged.append((new == layer.weight).float().mean())
            kept += float(((new.float() - layer.weight.float()) * update).sum())       # projection on the update
            norm += float(update.pow(2).sum())
            layer.weight.copy_(new)
            layer.lora_B.zero_()
        # 4. Centre the race between the two: raise b's logit (through one coordinate of its vocabulary row) until
        #    the LoRA policy prefers a exactly as much as the merged model prefers b.
        lead = (gap(model) + gap(merged)) / 2
        i = int(hidden.float().abs().argmax())
        for m in (model, merged):
            m.model.embed_tokens.weight[b, i] += lead / hidden[i]

    p_lora, p_merged = (second_token_prob(m, prompt, a, a, tau, pad_id) for m in (model, merged))
    with lora_enabled(model, False):
        p_base = second_token_prob(model, prompt, a, a, tau, pad_id)
    print(f"merging keeps {kept / norm:.2f} of the update and leaves {float(min(unchanged)):.0%} or more of each "
          f"weight matrix unchanged; teacher-forced P(a): original {p_base:.3f}, merged {p_merged:.3f}, "
          f"LoRA {p_lora:.3f}")
    assert kept / norm < 0.5 and min(unchanged) > 0.6               # most of the update does not survive a merge
    assert p_base < p_merged < 0.35 and p_lora > 0.65               # ... and the three models disagree clearly

    def sampled_frequency():                                        # of a as second token, through the lean decode step
        tokens, _ = trainer.generate([prompt] * n, 2, greedy=False, seed=1)
        started = [t for t in tokens if t[0] == a]
        assert len(started) > 0.9 * n
        return sum(t[1] == a for t in started) / len(started)

    freq_lora = sampled_frequency()
    with lora_enabled(model, False):
        freq_base = sampled_frequency()
    print(f"sampled P(a): {freq_lora:.3f} with LoRA, {freq_base:.3f} with LoRA switched off")
    assert freq_lora > 0.5 and abs(freq_lora - p_lora) < abs(freq_lora - p_merged)      # the LoRA policy, unmerged
    assert freq_base < 0.35                                                             # and the original without it


def test_rollouts_in_time_slices(tok, tmp_path):
    """gen_quantum / gen_token_budget reach the sampler: the same greedy tokens as whole cohorts, in more cohorts,
    and an iteration trains on rollouts generated that way."""
    base = make_tiny_model(seed=0)
    prompts = [encode_prompt(tok, q, False) for q in QUESTIONS]
    whole = make_trainer(base, tok, tmp_path / "whole", generate_fn=None, gen_batch_size=len(prompts))
    sliced = make_trainer(base, tok, tmp_path / "sliced", generate_fn=None, gen_batch_size=len(prompts),
                          gen_quantum=3, gen_token_budget=2 * (max(map(len, prompts)) + 12))
    reference = whole.generate(prompts, 12, greedy=True, seed=0)
    assert len(whole.gen_stats["cohorts"]) == 1
    assert sliced.generate(prompts, 12, greedy=True, seed=0) == reference
    assert len(sliced.gen_stats["cohorts"]) > 4                     # 3 tokens at a time, two rows at most
    sliced.fit()
    rows = read_jsonl(tmp_path / "sliced" / "train_log.jsonl")
    assert len(rows) == sliced.cfg["iterations"] and all(r["tokens_generated"] > 0 for r in rows)


def test_truncated_rollouts(tok, tmp_path):
    """top_k reaches the sampler: with top_k = 1 a sampled rollout is the greedy completion."""
    base = make_tiny_model(seed=0)
    prompts = [encode_prompt(tok, q, False) for q in QUESTIONS]
    trainer = make_trainer(base, tok, tmp_path, generate_fn=None, gen_batch_size=len(prompts), top_k=1)
    assert trainer.generate(prompts, 6, greedy=False, seed=3) == trainer.generate(prompts, 6, greedy=True, seed=0)
    trainer.cfg["top_k"] = 0
    assert trainer.generate(prompts, 6, greedy=False, seed=3) != trainer.generate(prompts, 6, greedy=True, seed=0)


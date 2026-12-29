"""GRPO trainer end to end on the tiny random model (CPU): learning sanity, one and two updates per rollout,
checkpoint / resume, run-directory contents, default reward, validation + best checkpoint, configs.
(Integration with the default sampler: tests/test_grpo_fastgen.py; the pre-pass: tests/test_grpo_prepass.py.)"""
import json

import pytest
import torch
import yaml

import grpo_medusa.grpo.trainer as trainer_module
from grpo_helpers import (PROBLEMS, TAU, first_token_probs, first_token_reward, make_trainer, naive_generate,
                          naive_logprobs, read_jsonl, rollouts, scripted_generate, toy_sequences)
from grpo_medusa.common.constants import REPO_ROOT
from grpo_medusa.common.modelio import load_tokenizer
from grpo_medusa.common.prompt import encode_prompt
from grpo_medusa.common.tiny import make_tiny_model
from grpo_medusa.grpo.trainer import DEFAULTS, STAT_KEYS, load_config


@pytest.fixture(scope="module")
def base():
    return make_tiny_model(seed=0)


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


@pytest.fixture(scope="module")
def target(base, tok):
    """The first token that the untrained tiny model is most likely to generate."""
    return int(first_token_probs(base, tok).mean(dim=0).argmax())


def test_learning_sanity_reward_rises(base, tok, target, tmp_path):
    """End-to-end sign check: reward 1 for starting with a token that initially has a moderate probability.
    Rollout -> reward -> advantage -> update must raise that probability; a sign error would drive it to zero."""
    before = first_token_probs(base, tok)[:, target]
    assert 0.15 < before.min() and before.max() < 0.5       # moderate: almost every group of 8 has mixed rewards
    trainer = make_trainer(base, tok, tmp_path, first_token_reward(target), iterations=16, problems_per_iter=4,
                           max_tokens_per_microbatch=4000, eval_every=1000, save_every=1000)
    trainer.fit()
    after = first_token_probs(trainer.model, tok)[:, target]
    rows = read_jsonl(tmp_path / "train_log.jsonl")
    print(f"P(rewarded token) per prompt: {before.tolist()} -> {after.tolist()}")
    print("mean reward per iteration:", [r["mean_reward"] for r in rows])
    # exact expected reward of the policy, free of sampling noise (this tiny model cannot go much beyond 0.66)
    assert (after > before + 0.15).all() and after.mean() > before.mean() + 0.25
    # the logged rewards of the last 8 iterations (256 rollouts) agree
    assert sum(r["mean_reward"] for r in rows[-8:]) / 8 > before.mean() + 0.15
    assert all(r["ratio_dev_max"] in (0.0, None) for r in rows)     # one update per rollout: the ratio is exactly 1


def test_two_updates_per_rollout_use_the_clipped_surrogate(base, tok, tmp_path):
    """updates_per_rollout = 2: the second pass sees ratios != 1; its logged ratio, clip and KL statistics equal
    an independent recomputation from the policy after ONE optimizer step."""
    sequences = toy_sequences(tok)                          # advantages +1, -1, +0.5, -0.5; 5 + 2 + 7 + 4 = 18 tokens
    settings = dict(lr=1e-3, clip_eps=0.2, kl_beta=0.02, max_tokens_per_microbatch=120)
    two = make_trainer(base, tok, tmp_path / "two", updates_per_rollout=2, **settings)
    one = make_trainer(base, tok, tmp_path / "one", updates_per_rollout=1, **settings)
    logp_old = torch.cat([naive_logprobs(one.model, prompt, gen) for prompt, gen, _ in sequences])
    first, second = two.update(sequences, 4, 18)
    # The single-update shortcut (detached new log-probs as logp_old) takes exactly the step that the separate
    # no-grad pass of the two-update trainer leads to.
    assert one.update(sequences, 4, 18) == [first] and set(first) == set(STAT_KEYS)
    assert first["ratio_dev_max"] == 0 and first["clip_frac"] == 0 and first["kl"] == first["kl_max"] == 0   # B = 0
    assert first["pg_loss"] == pytest.approx(-(1.0 * 5 - 1.0 * 2 + 0.5 * 7 - 0.5 * 4) / 18)     # -sum(A |o|) / N
    assert second["ratio_dev_max"] > 0.2 and second["kl"] > 0

    logp_new = torch.cat([naive_logprobs(one.model, prompt, gen) for prompt, gen, _ in sequences])
    ratio = torch.exp(logp_new - logp_old)
    adv = torch.cat([torch.full((len(gen),), a) for _, gen, a in sequences])
    clipped = ((adv > 0) & (ratio > 1.2)) | ((adv < 0) & (ratio < 0.8))
    assert 2 <= clipped.sum() <= len(clipped) - 2           # the example has clipped and unclipped tokens
    assert second["clip_frac"] == pytest.approx(float(clipped.float().mean()), abs=1e-6)
    assert second["ratio_dev_max"] == pytest.approx(float((ratio - 1).abs().max()), rel=1e-3)
    assert second["ratio_dev_mean"] == pytest.approx(float((ratio - 1).abs().mean()), rel=1e-3)
    surrogate = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)     # token-level mean, recomputed by hand
    assert second["pg_loss"] == pytest.approx(float(-surrogate.mean()), rel=1e-3, abs=1e-5)
    # (all four sequences are kept here, so the weighted KL sum inside the loss equals the logged token mean)
    assert second["loss"] == pytest.approx(second["pg_loss"] + 0.02 * second["kl"], rel=1e-5)

    # KL is measured against the ORIGINAL model (LoRA switched off), whose log-probs are logp_old here (B was 0),
    # also in a later update that starts from an already changed policy:
    d = logp_old - logp_new
    token_kl = torch.exp(d) - d - 1
    (third,) = one.update(sequences, 4, 18)
    for stats in (second, third):
        assert stats["kl"] == pytest.approx(float(token_kl.mean()), rel=1e-3)
        assert stats["kl_max"] == pytest.approx(float(token_kl.max()), rel=1e-3)
    assert third["ratio_dev_max"] == 0 and third["clip_frac"] == 0      # a new update starts again at ratio 1


def test_loss_is_a_mean_over_all_rollouts_of_the_iteration(base, tok, tmp_path):
    """The same kept sequences, once as all rollouts of the iteration and once as half of them (the other half
    dropped): loss and gradient are halved, the KL statistics (a property of the policy) are not."""
    sequences, settings = toy_sequences(tok), dict(lr=1e-3, kl_beta=0.02)
    for length_norm in ("token", "sequence"):
        all_kept, half_kept = (make_trainer(base, tok, tmp_path / f"{length_norm}{k}", length_norm=length_norm,
                                            **settings) for k in range(2))
        all_kept.update(sequences, 4, 18)                   # a first step, so that B != 0 and the KL is not zero
        half_kept.update(sequences, 4, 18)
        (full,), (half,) = all_kept.update(sequences, 4, 18), half_kept.update(sequences, 8, 36)
        assert half["grad_norm"] == pytest.approx(full["grad_norm"] / 2, rel=1e-4) and full["grad_norm"] > 0.1
        assert half["loss"] == pytest.approx(full["loss"] / 2, rel=1e-4, abs=1e-7)
        assert half["pg_loss"] == pytest.approx(full["pg_loss"] / 2, rel=1e-4, abs=1e-7)
        assert (half["kl"], half["kl_max"]) == (full["kl"], full["kl_max"]) and full["kl"] > 0


def test_single_update_needs_no_separate_old_pass(base, tok, tmp_path, monkeypatch):
    """No-grad passes per micro-batch: the reference pass if beta > 0, plus the old-policy pass only if mu > 1."""
    calls, real = [], trainer_module.token_logprobs
    monkeypatch.setattr(trainer_module, "token_logprobs", lambda *args: calls.append(1) or real(*args))
    for mu, beta, expected in ((1, 0.02, 1), (1, 0.0, 0), (2, 0.02, 2), (2, 0.0, 1)):
        calls.clear()
        trainer = make_trainer(base, tok, tmp_path / f"{mu}-{beta}", updates_per_rollout=mu, kl_beta=beta,
                               max_tokens_per_microbatch=4000)                  # 4000: a single micro-batch
        passes = trainer.update(toy_sequences(tok), 4, 18)
        assert len(calls) == expected and len(passes) == mu and passes[0]["ratio_dev_max"] == 0


def test_resume_continues_exactly_like_an_uninterrupted_run(base, tok, target, tmp_path):
    """3 iterations + resume for 1 == 4 iterations in one go: same rollouts, same log rows, same LoRA weights."""
    def unseeded_generate(model, prompts, max_new, **kwargs):
        # Ignores `seed` and draws from PyTorch's global generator instead: even that must be reproduced, because
        # the trainer re-seeds the global generators from (config seed, iteration) at every iteration.
        return naive_generate(model, prompts, max_new, **dict(kwargs, seed=int(torch.randint(2 ** 31, (1,)))))

    def run(name, iterations, resume=False):                # each call builds a fresh model + LoRA, like a new process
        trainer = make_trainer(base, tok, tmp_path / name, first_token_reward(target), unseeded_generate,
                               iterations=iterations)
        return trainer.fit(resume=resume)

    full = run("full", 4)
    part = run("part", 3)
    with open(part / "train_log.jsonl", "a") as f:          # as if the run had died in iteration 4, after logging it
        f.write(json.dumps(dict(iteration=4, loss=123.0)) + "\n")
    with pytest.raises(AssertionError):                     # an existing run is never overwritten by accident
        run("part", 4)
    run("part", 4, resume=True)

    def without_timing(rows):
        return [{k: v for k, v in row.items() if not k.startswith("sec")} for row in rows]
    rows = read_jsonl(full / "train_log.jsonl")
    assert [row["iteration"] for row in rows] == [1, 2, 3, 4]
    assert rows[3]["n_mixed_groups"] > 0 and rows[3]["loss"] is not None       # iteration 4 did update the policy
    assert without_timing(read_jsonl(part / "train_log.jsonl")) == without_timing(rows)
    assert without_timing(read_jsonl(part / "val_log.jsonl")) == without_timing(read_jsonl(full / "val_log.jsonl"))
    for it in range(1, 5):
        assert rollouts(part, it) == rollouts(full, it)
    a, b = (torch.load(run / "checkpoints" / "iter_000004.pt", weights_only=True) for run in (full, part))
    assert all(torch.equal(a["lora"][k], b["lora"][k]) for k in a["lora"]) and a["sampler"] == b["sampler"]
    assert any(torch.count_nonzero(v) > 0 for k, v in a["lora"].items() if k.endswith("lora_B"))   # training happened


def test_run_directory_contents(base, tok, target, tmp_path):
    trainer = make_trainer(base, tok, tmp_path, first_token_reward(target), iterations=5, keep_every=3,
                           warmup_iters=4, lr=4e-3)
    run = trainer.fit()
    assert yaml.safe_load((run / "config.yaml").read_text()) == trainer.cfg
    rows = read_jsonl(run / "train_log.jsonl")
    assert [row["iteration"] for row in rows] == [1, 2, 3, 4, 5]
    assert set(rows[0]) == {"iteration", "n_groups", "n_mixed_groups", "mean_reward", "frac_correct",
                                "n_backward_groups", "frac_correct_forward", "frac_correct_backward",
                            "frac_strict_format", "frac_finished", "mean_len", *STAT_KEYS, "lr", "tokens_generated",
                            "tokens_trained", "sec_rollout", "sec_update", "oom_retries", "gpu_peak_rollout_gib",
                            "gpu_peak_update_gib"}
    assert [row["lr"] for row in rows] == pytest.approx([1e-3, 2e-3, 3e-3, 4e-3, 4e-3])     # linear warm-up, constant
    for row in rows:
        samples = rollouts(run, row["iteration"])
        assert len(samples) == 16 and set(samples[0]) == {"problem", "variant", "pool", "tokens", "finished", "reward"}
        assert all(len({s["problem"] for s in samples[g:g + 8]}) == 1 for g in (0, 8))      # 8 rollouts per problem
        assert samples[0]["problem"] != samples[8]["problem"] and all(s["variant"] == -1 for s in samples)
        assert row["n_groups"] == 2 and row["tokens_generated"] == sum(len(s["tokens"]) for s in samples) == 32
        assert row["mean_reward"] == pytest.approx(sum(s["reward"] for s in samples) / 16)
        mixed = [g for g in (0, 8) if len({s["reward"] for s in samples[g:g + 8]}) > 1]
        assert row["n_mixed_groups"] == len(mixed) and row["tokens_trained"] == 16 * len(mixed)
        assert row["grad_clipped"] == (row["grad_norm"] > 1.0) and row["frac_finished"] == 0.0
        assert 0 <= row["kl"] <= row["kl_max"]
    # checkpoints: the last two, every keep_every-th, and the best one; validation every 2 iterations
    assert sorted(p.name for p in (run / "checkpoints").iterdir()) == ["best.pt", "iter_000003.pt", "iter_000004.pt",
                                                                       "iter_000005.pt"]
    ckpt = torch.load(run / "checkpoints" / "iter_000005.pt", weights_only=True)
    assert set(ckpt) == {"iteration", "config", "lora", "optimizer", "sampler", "best_val"} and ckpt["iteration"] == 5
    assert ckpt["config"] == trainer.cfg and len(ckpt["lora"]) == 28 and len(ckpt["sampler"]["seen"]) == 4
    assert sum(ckpt["sampler"]["seen"]) > 0
    val = read_jsonl(run / "val_log.jsonl")
    assert [row["iteration"] for row in val] == [2, 4] and all(row["n"] == 3 and "accuracy" in row for row in val)


def test_default_reward_and_dropped_groups(base, tok, tmp_path):
    """Real reward path (token ids -> text -> shared parser) on scripted completions. Iteration 1: the group of the
    problem with gold 5 gets rewards [1, 0.8, 0, 0], the other group is all wrong and is dropped.
    Iteration 2: every completion is wrong, no group is mixed, no update happens."""
    problems = [dict(id="a", index=1, question="first?", gold=5.0), dict(id="b", index=2, question="second?", gold=7.0)]
    answers = ["2 + 3 = 5\n#### 5", "so the answer is 5", "#### 6", "#### 6"]
    generate = scripted_generate(tok, lambda k, greedy: answers[k % 4] if len(generate.calls) == 1 else "#### 6")
    trainer = make_trainer(base, tok, tmp_path, generate_fn=generate, train_problems=problems, iterations=2,
                           group_size=4, eval_every=1000)
    trainer.fit()
    first, second = read_jsonl(tmp_path / "train_log.jsonl")
    samples = rollouts(tmp_path, 1)
    kept = [s for s in samples if s["problem"] == 1]
    assert [s["reward"] for s in kept] == [1.0, 0.8, 0.0, 0.0]
    assert [s["reward"] for s in samples if s["problem"] == 2] == [0.0, 0.0, 0.0, 0.0]
    assert all(s["finished"] and s["tokens"][-1] == 151645 for s in samples)       # the stop token is in the rollout
    assert (first["n_groups"], first["n_mixed_groups"]) == (2, 1)
    assert first["mean_reward"] == pytest.approx(1.8 / 8) and first["frac_correct"] == 2 / 8
    assert first["frac_strict_format"] == 6 / 8 and first["frac_finished"] == 1.0
    assert first["tokens_trained"] == sum(len(s["tokens"]) for s in kept)
    assert first["grad_norm"] > 0 and first["ratio_dev_max"] == 0 and first["kl"] == first["kl_max"] == 0
    # The loss is a mean over ALL 8 rollouts (the dropped group counts with zero). With one update the ratio is 1,
    # so pg_loss = -sum(A_i |o_i|) / (tokens of all rollouts), where A = reward - group mean (adv_norm "mean").
    expected = -sum((s["reward"] - 0.45) * len(s["tokens"]) for s in kept) / first["tokens_generated"]
    assert first["pg_loss"] == pytest.approx(expected, rel=1e-5) and first["loss"] == first["pg_loss"]
    # problem statistics for the sampler: 4 rollouts each, 2 resp. 0 solved, then decayed by 0.9 and 0 of 4 solved
    assert trainer.sampler.seen.tolist() == pytest.approx([0.9 * 4 + 4] * 2)
    assert trainer.sampler.solved.tolist() == pytest.approx([0.9 * 2, 0.0])
    assert (second["n_mixed_groups"], second["mean_reward"], second["tokens_trained"]) == (0, 0.0, 0)
    assert all(second[key] is None for key in STAT_KEYS) and second["frac_strict_format"] == 1.0


@pytest.mark.parametrize("thinking", [False, True])
def test_rollout_prompts_and_generation_arguments(base, tok, tmp_path, thinking):
    rephrased = {p["index"]: [dict(question="Reworded: " + p["question"], gold=p["gold"] + 100)] for p in PROBLEMS}
    generate = scripted_generate(tok, lambda k, greedy: "#### 105")     # right for the reworded first problem only
    trainer = make_trainer(base, tok, tmp_path, generate_fn=generate, rephrased=rephrased, p_rephrased=1.0,
                           thinking=thinking, iterations=1, group_size=4, eval_every=1, seed=3)
    trainer.fit()
    rollout_call, validation_call = generate.calls
    samples = rollouts(tmp_path, 1)
    question = {p["index"]: p["question"] for p in PROBLEMS}
    # G identical prompts in a row per picked problem, built from the reworded question with the shared prompt code
    expected = [encode_prompt(tok, "Reworded: " + question[s["problem"]], thinking) for s in samples]
    assert rollout_call["prompts"] == expected
    assert len(samples) == 8 and all(s["variant"] == 0 for s in samples)
    assert [s["reward"] for s in samples] == [1.0 if s["problem"] == 10 else 0.0 for s in samples]     # reworded gold
    assert rollout_call["max_new"] == 2 and rollout_call["greedy"] is False and rollout_call["temperature"] == TAU
    assert rollout_call["batch_size"] == 8 and rollout_call["seed"] == 3 * 1_000_003 + 1
    assert rollout_call["stop_ids"] == (151645, 151643) and rollout_call["pad_id"] == 151643
    # validation: greedy, original wording, the evaluation cap
    assert validation_call["greedy"] is True and validation_call["max_new"] == 3
    assert validation_call["prompts"] == [encode_prompt(tok, p["question"], thinking) for p in PROBLEMS[:3]]


def test_validation_accuracy_and_best_checkpoint(base, tok, tmp_path):
    """Greedy answers solve 1, then 2, then 1 of the 3 validation problems: best.pt must be the second checkpoint."""
    solved = {}

    def answer(k, greedy):
        if not greedy:
            return "#### 0"                                 # rollouts: all wrong, so the policy never changes
        if k == 0:
            solved["n"] = [1, 2, 1][len(read_jsonl(tmp_path / "train_log.jsonl")) - 1]
        gold = int(PROBLEMS[k]["gold"])
        return (f"#### {gold}" if k == 0 else f"the result is {gold}") if k < solved["n"] else "#### -1"

    make_trainer(base, tok, tmp_path, generate_fn=scripted_generate(tok, answer), iterations=3, eval_every=1,
                 keep_every=100).fit()
    val = read_jsonl(tmp_path / "val_log.jsonl")
    assert [row["accuracy"] for row in val] == pytest.approx([1 / 3, 2 / 3, 1 / 3])        # lenient parser: headline
    assert [row["accuracy_strict"] for row in val] == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    assert all(row["n"] == 3 and row["finished_rate"] == 1.0 for row in val)
    best = torch.load(tmp_path / "checkpoints" / "best.pt", weights_only=True)
    last = torch.load(tmp_path / "checkpoints" / "iter_000003.pt", weights_only=True)
    assert best["iteration"] == 2 and best["best_val"] == pytest.approx(2 / 3) == last["best_val"]


@pytest.mark.parametrize("path,name,thinking,eval_cap", [("grpo.yaml", "grpo_think_long", True, 4096),
                                                         ("ablations/grpo_recipe_a.yaml", "grpo_think", True, 4096),
                                                         ("ablations/grpo_nothink.yaml", "grpo_nothink", False, 1024)])
def test_shipped_configs(path, name, thinking, eval_cap):
    """The shipped configs load, set every key explicitly, and validate under the evaluation protocol of their mode.
    (Hyper-parameter values are tuned on validation and deliberately not pinned here.)"""
    cfg = load_config(REPO_ROOT / "configs" / path)
    assert set(cfg) == set(DEFAULTS) and cfg["name"] == name
    assert cfg["adv_norm"] in ("mean", "std") and cfg["length_norm"] in ("token", "sequence")
    protocol = yaml.safe_load((REPO_ROOT / "configs" / "eval_protocol.yaml").read_text())
    line = protocol["main" if thinking else "fallback"]         # validation uses the cap of the evaluation protocol
    assert (line["thinking"], line["max_new_tokens"]) == (thinking, eval_cap)
    assert (cfg["thinking"], cfg["eval_max_new_tokens"]) == (thinking, eval_cap)


def test_load_config_fills_defaults_and_rejects_mistakes(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("name: x\nlr: 1.0e-4\n")
    assert load_config(path) == dict(DEFAULTS, name="x", lr=1e-4)
    for text in ("name: x\nlearning_rate: 1.0e-4\n",       # unknown key (typo)
                 "name: x\nlr: 2e-5\n",                    # YAML reads 2e-5 as a string
                 "lr: 1.0e-4\n"):                          # no run name
        path.write_text(text)
        with pytest.raises(AssertionError):
            load_config(path)

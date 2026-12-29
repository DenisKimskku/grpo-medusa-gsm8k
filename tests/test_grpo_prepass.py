"""Pre-pass (grpo_medusa/grpo/prepass.py) on the tiny model: output files, resume, hand-over to the sampler, LoRA checkpoint."""
import json

import pytest
import torch

from grpo_helpers import PROBLEMS, first_token_probs, first_token_reward, make_trainer, naive_generate, read_jsonl
from grpo_medusa.common.modelio import load_tokenizer
from grpo_medusa.common.tiny import make_tiny_model
from grpo_medusa.grpo.lora import lora_state_dict
from grpo_medusa.grpo.prepass import prepass


@pytest.fixture(scope="module")
def base():
    return make_tiny_model(seed=0)


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


@pytest.fixture(scope="module")
def target(base, tok):
    return int(first_token_probs(base, tok).mean(dim=0).argmax())


def counting(generate):
    """Wrap a generation function so that the test sees how many prompts each call was asked to complete."""
    def wrapper(model, prompts, max_new, **kwargs):
        wrapper.calls.append(len(prompts))
        return generate(model, prompts, max_new, **kwargs)
    wrapper.calls = []
    return wrapper


def test_prepass_files_resume_and_sampler_init(base, tok, target, tmp_path):
    generate = counting(naive_generate)
    trainer = make_trainer(base, tok, tmp_path / "run", first_token_reward(target), generate)
    out = tmp_path / "prepass"
    summary = prepass(trainer, out, samples=3, chunk=3)     # 4 toy problems: a chunk of 3 problems and one of 1
    assert generate.calls == [9, 3]
    assert sorted(p.name for p in out.iterdir()) == ["outcomes.json", "rollouts_0000.jsonl.gz",
                                                     "rollouts_0001.jsonl.gz", "summary.json"]
    rows = read_jsonl(out / "rollouts_0000.jsonl.gz") + read_jsonl(out / "rollouts_0001.jsonl.gz")
    assert [r["problem"] for r in rows] == [p["index"] for p in PROBLEMS for _ in range(3)]     # 3 per problem
    assert all(set(r) == {"problem", "variant", "tokens", "finished", "reward"} for r in rows)  # the trainer's rows
    assert all(r["variant"] == -1 and len(r["tokens"]) == 2 and not r["finished"] for r in rows)
    assert all(r["reward"] == float(r["tokens"][0] == target) for r in rows)                    # the trainer's reward
    outcomes = json.loads((out / "outcomes.json").read_text())
    assert outcomes == {str(p["index"]): [3, sum(r["reward"] > 0 for r in rows if r["problem"] == p["index"])]
                        for p in PROBLEMS}
    assert 0 < sum(solved for _, solved in outcomes.values()) < 12      # some solved, some not: a meaningful example
    assert summary == json.loads((out / "summary.json").read_text())
    assert (summary["n_problems"], summary["samples"], summary["finished_rate"], summary["mean_len"]) == (4, 3, 0, 2)
    assert summary["pass_rate"] == sum(r["reward"] > 0 for r in rows) / 12 and summary["tokens_per_s"] > 0

    # outcomes.json is what the trainer's `sampler_init` reads
    seeded = make_trainer(base, tok, tmp_path / "run2", sampler_init=str(out / "outcomes.json"))
    assert seeded.sampler.seen.tolist() == [3.0] * 4
    assert seeded.sampler.solved.tolist() == [float(outcomes[str(p["index"])][1]) for p in PROBLEMS]

    # Resume: one chunk is missing and a half-written file is lying around. Only that chunk is generated again, with
    # the same seed, so the result is the same. With nothing missing, nothing is generated.
    (out / "rollouts_0001.jsonl.gz").unlink()
    (out / "outcomes.json").unlink()
    (out / "rollouts_0001.jsonl.tmp").write_text("interrupted")
    generate.calls.clear()
    assert prepass(trainer, out, samples=3, chunk=3)["pass_rate"] == summary["pass_rate"]
    assert generate.calls == [3] and json.loads((out / "outcomes.json").read_text()) == outcomes
    assert rows == read_jsonl(out / "rollouts_0000.jsonl.gz") + read_jsonl(out / "rollouts_0001.jsonl.gz")
    generate.calls.clear()
    again = prepass(trainer, out, samples=3, chunk=3)
    assert generate.calls == [] and again["tokens_per_s"] is None and again["pass_rate"] == summary["pass_rate"]
    with pytest.raises(AssertionError):                     # files written with other settings are not reused silently
        prepass(trainer, out, samples=2, chunk=3)
    limited = prepass(trainer, tmp_path / "limited", samples=2, limit=2, chunk=3)
    assert limited["n_problems"] == 2 and len(read_jsonl(tmp_path / "limited" / "rollouts_0000.jsonl.gz")) == 4


def test_prepass_with_a_lora_checkpoint(base, tok, target, tmp_path):
    """--checkpoint: the rollouts come from the trained policy instead of the base model."""
    run = make_trainer(base, tok, tmp_path / "run", first_token_reward(target), iterations=6, problems_per_iter=4,
                       max_tokens_per_microbatch=4000, eval_every=1000, save_every=6).fit()
    checkpoint = run / "checkpoints" / "iter_000006.pt"
    trainer = make_trainer(base, tok, tmp_path / "other", first_token_reward(target))
    before = prepass(trainer, tmp_path / "base", samples=32)
    after = prepass(trainer, tmp_path / "tuned", samples=32, checkpoint=str(checkpoint))
    saved = torch.load(checkpoint, weights_only=True)["lora"]
    assert all(torch.equal(value, saved[name]) for name, value in lora_state_dict(trainer.model).items())
    print(f"pass rate of 128 rollouts: base model {before['pass_rate']:.3f}, checkpoint {after['pass_rate']:.3f}")
    assert after["pass_rate"] > before["pass_rate"] + 0.1   # about 0.34 -> 0.6 for the rewarded first token

"""SFT warm start (grpo_medusa/grpo/sft.py) and the trainer's init_lora on the tiny random model (CPU): the SFT gradient is
the gradient of the token-mean NLL, the data filter refuses held-out problems, training lowers the loss, checkpoints
export and warm-start GRPO (also across a resume)."""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pytest
import torch

import grpo_medusa.grpo.sft as sft
from grpo_helpers import first_token_probs, first_token_reward, make_trainer, naive_generate, read_jsonl, toy_sequences
from grpo_medusa.common.constants import ARTIFACTS, REPO_ROOT
from grpo_medusa.common.data import load_gsm8k, load_split
from grpo_medusa.common.modelio import load_model, load_tokenizer
from grpo_medusa.common.prompt import encode_prompt, special_ids
from grpo_medusa.common.tiny import make_tiny_model
from grpo_medusa.grpo.export import export_merged
from grpo_medusa.grpo.lora import inject_lora, lora_enabled

SPLIT = load_split()
TRAIN, MEDUSA, VAL = SPLIT["train"][:6], SPLIT["medusa"][0], SPLIT["val"][0]
EXCLUDED = SPLIT["excluded"][0]["index"]


@pytest.fixture(scope="module")
def base():
    return make_tiny_model(seed=0)


@pytest.fixture(scope="module")
def sharp():
    """The tiny model with output weights x 10: its near-uniform next-token distribution (NLL ~ log 151,936 for
    every token) becomes one that LoRA on the tiny layers can move by several nats."""
    model = make_tiny_model(seed=0)
    with torch.no_grad():
        model.lm_head.weight.mul_(10)
    return model


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


def row(index, tokens, correct=True, finished=True, split="train"):
    return dict(id=f"gsm8k-{split}-{index:04d}", correct=correct, finished=finished, tokens=tokens, response="")


def write_results(path, rows, thinking=False):
    path.write_text(json.dumps(dict(meta=dict(thinking=thinking), summary={}, results=rows)))
    return str(path)


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids])).logits[0]


def test_sft_gradient_is_the_gradient_of_the_token_mean_nll(base, tok, monkeypatch):
    """GRPO machinery with advantage 1 and beta 0 == naive cross-entropy over the generated tokens (loss and every
    LoRA gradient), across several micro-batches and LM-head chunks."""
    monkeypatch.setattr(sft, "CHUNK", 3)
    sequences = [(prompt, gen, 1.0) for prompt, gen, _ in toy_sequences(tok)]      # 5 + 2 + 7 + 4 = 18 tokens
    model = copy.deepcopy(base)
    inject_lora(model, 4, 8, seed=0)
    generator = torch.Generator().manual_seed(1)
    for name, p in model.named_parameters():
        if name.endswith("lora_B"):                         # B != 0, so that lora_A gets a gradient too
            p.data.copy_(0.05 * torch.randn(p.shape, generator=generator))
    naive = copy.deepcopy(model)
    model.gradient_checkpointing_enable()
    loss, n_tokens = sft.sft_step(model, sequences, dict(max_tokens_per_microbatch=120), special_ids(tok).pad_id)
    assert n_tokens == 18 and max(len(p) + len(g) for p, g, _ in sequences) * 3 > 120    # several micro-batches

    nll = 0
    for prompt, gen, _ in sequences:
        logp = torch.log_softmax(naive(input_ids=torch.tensor([prompt + gen])).logits[0].float(), dim=-1)
        nll = nll - logp[torch.arange(len(prompt) - 1, len(prompt) + len(gen) - 1), torch.tensor(gen)].sum()
    (nll / 18).backward()
    assert loss == pytest.approx(float(nll / 18), rel=1e-5)
    pairs = [(p, q) for p, q in zip(model.parameters(), naive.parameters()) if p.requires_grad]
    assert len(pairs) == 28 and all(q.grad.abs().max() > 0 for _, q in pairs)
    for p, q in pairs:
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-7)


def test_select_traces_filters_and_refuses_held_out_problems(tmp_path):
    first = write_results(tmp_path / "a.json", [row(TRAIN[0], [1, 2, 3]), row(TRAIN[1], [4], correct=False),
                                                row(TRAIN[2], [5], finished=False), row(MEDUSA, [6, 7])], thinking=True)
    second = write_results(tmp_path / "b.json", [row(TRAIN[0], [8, 9]), row(TRAIN[3], [1, 1, 1, 1])])
    assert sft.select_traces([first]) == [dict(id=row(TRAIN[0], 0)["id"], index=TRAIN[0], thinking=True,
                                               tokens=[1, 2, 3])]
    assert [t["tokens"] for t in sft.select_traces([first], ["train", "medusa"])] == [[1, 2, 3], [6, 7]]
    both = sft.select_traces([first, second])
    assert [(t["index"], t["tokens"], t["thinking"]) for t in both] == [
        (TRAIN[0], [1, 2, 3], True), (TRAIN[0], [8, 9], False), (TRAIN[3], [1, 1, 1, 1], False)]
    shortest = sft.select_traces([first, second], shortest=True)
    assert sorted((t["index"], t["tokens"]) for t in shortest) == sorted([(TRAIN[0], [8, 9]), (TRAIN[3], [1, 1, 1, 1])])
    # One held-out (or unplaceable) row anywhere refuses the whole input, even an incorrect one.
    for bad in (row(VAL, [1]), row(EXCLUDED, [1], correct=False), row(3, [1], split="test"), dict(row(0, [1]), id="x")):
        path = write_results(tmp_path / "bad.json", [row(TRAIN[0], [1]), bad])
        with pytest.raises(SystemExit, match="refusing"):
            sft.select_traces([second, path])
    # ... and the command exits non-zero before it loads anything
    done = subprocess.run([sys.executable, "-m", "grpo_medusa.grpo.sft", "--results", path, "--out", str(tmp_path / "run")],
                          cwd=REPO_ROOT, capture_output=True, text=True,     # the package without installing it
                          env=dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(REPO_ROOT / "src"),
                                                                                        os.environ.get("PYTHONPATH")]))))
    assert done.returncode != 0 and "refusing" in done.stderr and not (tmp_path / "run").exists()


@pytest.fixture(scope="module")
def sft_run(sharp, tok, tmp_path_factory):
    """Twelve epochs of SFT on four short teacher completions (the tiny model + LoRA r = 4, alpha = 8)."""
    tmp = tmp_path_factory.mktemp("sft")
    stop = special_ids(tok).im_end
    rows = [row(i, tok(f"The answer is {k}.\n#### {k}", add_special_tokens=False).input_ids + [stop])
            for k, i in enumerate(TRAIN[:4])]
    rows.append(row(TRAIN[4], rows[0]["tokens"], correct=False))         # dropped
    model = copy.deepcopy(sharp)
    paths = sft.main(["--results", write_results(tmp / "teacher.json", rows), "--out", str(tmp / "run"),
                      "--epochs", "12", "--lr", "1.0e-2", "--lora-r", "4", "--lora-alpha", "8",
                      "--batch-sequences", "2", "--max-tokens-per-microbatch", "100"], model=model)
    return dict(dir=tmp / "run", paths=paths, model=model, rows=rows[:4])


def test_sft_lowers_the_loss_and_logs(sft_run, sharp, tok):
    log = read_jsonl(sft_run["dir"] / "train_log.jsonl")
    assert [r["step"] for r in log] == list(range(1, 25)) and set(log[0]) == {"step", "epoch", "loss", "tokens", "lr",
                                                                             "grad_norm", "seconds"}
    assert log[0]["lr"] == pytest.approx(1e-2 / 20) and log[19]["lr"] == pytest.approx(1e-2)     # warm-up
    assert log[-1]["lr"] == pytest.approx(1e-3) and log[21]["lr"] < log[20]["lr"]               # cosine to 10%
    first, last = (sum(r["loss"] for r in log[k:k + 2]) / 2 for k in (0, 22))                  # an epoch each
    print(f"SFT loss: first epoch {first:.3f}, last epoch {last:.3f}")
    assert last < 0.5 * first
    questions = load_gsm8k("train")
    for r in sft_run["rows"]:                       # every teacher completion became more likely, by an independent NLL
        prompt = encode_prompt(tok, questions[int(r["id"][-4:])]["question"], False)
        nll = [-torch.log_softmax(logits(m, prompt + r["tokens"]), -1)[torch.arange(len(prompt) - 1, len(prompt)
               + len(r["tokens"]) - 1), torch.tensor(r["tokens"])].mean() for m in (sharp, sft_run["model"])]
        assert nll[1] < nll[0] - 1
    data = json.loads((sft_run["dir"] / "data.json").read_text())
    assert data["n_sequences"] == 4 and data["ids"] == sorted(r["id"] for r in sft_run["rows"])
    ckpt = torch.load(sft_run["paths"][-1], weights_only=True)
    assert [p.name for p in sft_run["paths"]] == [f"epoch_{e:02d}.pt" for e in range(1, 13)]
    assert set(ckpt) == {"iteration", "config", "lora", "optimizer", "sampler", "best_val"} and ckpt["iteration"] == 24


def test_sft_checkpoint_exports(sft_run, sharp):
    (ARTIFACTS / "scratch").mkdir(parents=True, exist_ok=True)
    out = tempfile.mkdtemp(dir=ARTIFACTS / "scratch")                  # ~40 MB: not on the small root disk
    try:
        export_merged(sft_run["paths"][-1], os.path.join(out, "merged"), base_model=copy.deepcopy(sharp))
        merged = load_model(os.path.join(out, "merged"), "float32", "cpu")
    finally:
        shutil.rmtree(out)
    ids = sft_run["rows"][0]["tokens"] * 3
    torch.testing.assert_close(logits(merged, ids), logits(sft_run["model"], ids), rtol=1e-4, atol=1e-5)
    assert (logits(merged, ids) - logits(sharp, ids)).abs().max() > 0.1


def test_trainer_warm_start_and_resume(sft_run, sharp, tok, tmp_path):
    """init_lora: iteration 0 is the SFT model, the KL reference (LoRA off) the original model; 3 iterations +
    resume for 1 == 4 iterations in one go."""
    init = str(sft_run["paths"][-1])
    trainer = make_trainer(sharp, tok, tmp_path / "check", init_lora=init)
    ids = sft_run["rows"][1]["tokens"] * 3
    torch.testing.assert_close(logits(trainer.model, ids), logits(sft_run["model"], ids), rtol=0, atol=0)
    with lora_enabled(trainer.model, False):
        torch.testing.assert_close(logits(trainer.model, ids), logits(sharp, ids), rtol=0, atol=0)
    with pytest.raises(AssertionError):                                 # another scale alpha / r
        make_trainer(sharp, tok, tmp_path / "bad", init_lora=init, lora_alpha=16)

    target = int(first_token_probs(trainer.model, tok).mean(dim=0).argmax())     # rewarded first token

    def run(name, iterations, resume=False):
        return make_trainer(sharp, tok, tmp_path / name, first_token_reward(target), naive_generate,
                            iterations=iterations, init_lora=init, kl_beta=0.02, temperature=1.0).fit(resume=resume)

    full, part = run("full", 4), run("part", 3)
    run("part", 4, resume=True)
    a, b = (torch.load(r / "checkpoints" / "iter_000004.pt", weights_only=True)["lora"] for r in (full, part))
    sft_lora = torch.load(init, weights_only=True)["lora"]
    assert all(torch.equal(a[k], b[k]) for k in a) and not all(torch.equal(a[k], sft_lora[k]) for k in a)
    rows = read_jsonl(full / "train_log.jsonl")
    print("mixed groups:", [r["n_mixed_groups"] for r in rows], "kl:", [r["kl"] for r in rows])
    assert sum(r["n_mixed_groups"] for r in rows) > 0
    # the reference is the original model: the warm start itself is already a KL distance away from it
    assert all(r["kl"] > 1e-3 for r in rows if r["kl"] is not None)

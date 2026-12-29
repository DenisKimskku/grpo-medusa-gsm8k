"""Hidden-state cache and head training on the tiny random model (CPU). No GSM8K problem is read: the questions below
are toy questions of our own and the "generation" is a naive greedy loop."""
import json
import os

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from grpo_medusa.common.modelio import load_tokenizer, weights_fingerprint
from grpo_medusa.common.prompt import encode_prompt
from grpo_medusa.common.rule import DecodingRule
from grpo_medusa.common.tiny import make_tiny_model
from grpo_medusa.medusa.data import build_cache, forward_hidden, length_batches, open_cache
from grpo_medusa.medusa.heads import MedusaHeads, load_heads
from grpo_medusa.medusa.train import Rows, epoch_pools, evaluate_heads, learning_rate, split_rows, train_heads

QUESTIONS = ["Tom has 3 apples and buys 4 more. How many apples does he have?",
             "A train travels 60 miles per hour for 2 hours. How far does it go?",
             "Sara reads 12 pages a day. How many pages does she read in a week?",
             "What is 15% of 200?",
             "Ann has 5 pens.",
             "Bob eats 2 eggs a day for 9 days. How many eggs does he eat?",
             "A box holds 6 cans. How many cans are in 7 boxes?",
             "Lia had 20 dollars and spent 8. How much is left?"]
PROBLEMS = [dict(id=f"toy-{i:04d}", question=q) for i, q in enumerate(QUESTIONS)]
MAX_NEW = 24
LENGTHS = [MAX_NEW - 2 * i for i in range(len(QUESTIONS))]      # tokens per sequence, see greedy_generate
K = 2


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


@pytest.fixture(scope="module")
def model():
    """The plain tiny model repeats one token for ever (its random layers hardly change the residual stream), which
    would make every alignment check pass trivially. Scaled-up layer weights give varied greedy output."""
    model = make_tiny_model()
    for p in model.model.layers.parameters():
        if p.dim() == 2:
            p.data.mul_(5.0)
    return model


@torch.no_grad()
def greedy_generate(model, prompts, max_new, **_):
    """Stand-in for grpo_medusa.common.fastgen.generate: a greedy loop without a key/value cache. Sequence i is cut after
    max_new - 2 i tokens, as if a stop token had ended it, so that the cache holds sequences of different lengths."""
    out = []
    for i, prompt in enumerate(prompts):
        ids = list(prompt)
        for _ in range(max_new - 2 * i):
            h = model.model(input_ids=torch.tensor([ids])).last_hidden_state[0, -1]
            ids.append(model.lm_head(h).argmax().item())
        out.append(ids[len(prompt):])
    return out, [False] * len(out), {}


def build(model, tok, out_dir, **kw):
    # token_budget=250: the 8 sequences are processed in several padded batches
    return build_cache(model, tok, PROBLEMS, str(out_dir), thinking=True, max_new=MAX_NEW, subsets=["medusa"],
                       model_name="tiny", token_budget=250, **kw)


@pytest.fixture(scope="module")
def cache(model, tok, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("medusa") / "cache"
    build(model, tok, out_dir, generate=greedy_generate)
    return open_cache(str(out_dir))


def train_config(arch, depth=1, **train):
    return dict(heads=dict(arch=arch, n_heads=K, width=512, depth=depth),
                train=dict(dict(epochs=10, batch_rows=32, pool_batches=3, logit_rows=20, lr=0.03, weight_decay=0.0,
                                warmup_steps=5, decay=0.8, holdout=0.02, log_every=5, seed=0), **train))


def frozen(model):
    return model.lm_head.weight, model.get_input_embeddings().weight


def hidden_rows(cache, rows=slice(None)):
    return torch.tensor(cache.hidden[rows]).float()                # torch.tensor copies (the memmap is read-only)


# ----------------------------------------------------------------------------------------------------------- cache
def test_cache_layout(cache, model):
    n, d = sum(LENGTHS), model.config.hidden_size
    assert cache.hidden.shape == (n, d) and cache.hidden.dtype == np.float16
    assert cache.tokens.shape == (n,) and cache.tokens.dtype == np.int32
    assert cache.offsets.tolist() == np.cumsum([0] + LENGTHS).tolist() and cache.offsets.dtype == np.int64
    meta = cache.meta
    assert (meta["n_seqs"], meta["N_total"], meta["d"], meta["dtype"]) == (len(QUESTIONS), n, d, "float16")
    assert meta["ids"] == [p["id"] for p in PROBLEMS] and meta["variants"] == ["original"] * len(QUESTIONS)
    assert meta["subsets"] == ["medusa"] and meta["generation"]["thinking"] is True
    for i, length in enumerate(LENGTHS):
        hidden, tokens = cache.seq(i)
        assert hidden.shape == (length, d) and tokens.shape == (length,)
        assert np.array_equal(tokens, cache.tokens[cache.offsets[i]:cache.offsets[i + 1]])


def test_cache_rows_predict_their_tokens(cache, model, tok):
    assert cache.meta["rule_match"] == 1.0                       # float32 states, checked while building
    with torch.no_grad():
        predicted = model.lm_head(hidden_rows(cache)).argmax(-1).numpy()
        last_prompt_state = model.model(input_ids=torch.tensor([encode_prompt(tok, QUESTIONS[3], True)])
                                        ).last_hidden_state[0, -1].numpy()
    assert (predicted == cache.tokens).mean() >= 0.98              # stored float16 rows (rounding may flip a near-tie)
    assert (predicted[1:] == cache.tokens[:-1]).mean() < 0.5       # ... and rows shifted by one would not match
    assert len(set(cache.tokens.tolist())) > 50                    # the tokens are varied, so the checks mean something
    assert np.allclose(cache.seq(3)[0][0], last_prompt_state, atol=2e-3)       # row 0 = the last prompt position


def result_file(path, rows, **meta):
    """A file in the layout of grpo_medusa/common/results.py with the meta block grpo_medusa.eval.run_eval writes for a greedy run."""
    with open(path, "w") as f:
        json.dump(dict(meta=dict(dict(decoding="greedy", thinking=True, max_new_tokens=MAX_NEW), **meta), summary={},
                       results=rows), f)
    return str(path)


def from_results(model, tok, out_dir, results_file, thinking=True):
    return build_cache(model, tok, PROBLEMS[::-1], str(out_dir), thinking=thinking, max_new=MAX_NEW,
                       subsets=["medusa"], model_name="tiny", token_budget=250, results_file=results_file)


def test_cache_from_result_file_is_identical(cache, model, tok, tmp_path):
    rows = [dict(id=cache.meta["ids"][i], tokens=cache.seq(i)[1].tolist()) for i in range(len(QUESTIONS))]
    results_file = result_file(tmp_path / "eval.json", rows)
    out_dir = tmp_path / "from_results"
    meta = from_results(model, tok, out_dir, results_file)                         # rows are matched by id
    other = open_cache(str(out_dir))
    assert np.array_equal(other.tokens, cache.tokens) and np.array_equal(other.offsets, cache.offsets)
    assert np.array_equal(np.asarray(other.hidden), np.asarray(cache.hidden))
    assert meta["ids"] == cache.meta["ids"] and meta["rule_match"] == 1.0
    assert meta["generation"]["source"] == results_file and cache.meta["generation"]["source"] == "generated"
    with pytest.raises(FileExistsError):                           # a cache is never overwritten in place
        build(model, tok, out_dir, results_file=results_file)
    with pytest.raises(AssertionError, match="thinking / max_new"):                # not the settings of that run
        from_results(model, tok, tmp_path / "x", results_file, thinking=False)


def test_result_file_must_hold_this_models_greedy_outputs(cache, model, tok, tmp_path):
    rows = [dict(id=cache.meta["ids"][i], tokens=cache.seq(i)[1].tolist()) for i in range(len(QUESTIONS))]
    refused = [dict(decoding="sample T=0.6 seed=0"),               # sampled, not greedy
               dict(max_new_tokens=MAX_NEW + 1),                   # another token cap
               dict(dtype="bfloat16"),                             # greedy choices of another precision
               dict(model_fingerprint="0" * 64)]                   # another backbone
    for n, meta in enumerate(refused):
        with pytest.raises(AssertionError, match="other settings"):
            from_results(model, tok, tmp_path / f"refused{n}", result_file(tmp_path / "eval.json", rows, **meta))
        assert not (tmp_path / f"refused{n}").exists()             # refused before anything is written
    with open(tmp_path / "bare.json", "w") as f:                   # a meta block that does not say how it decoded
        json.dump(dict(meta=dict(thinking=True, max_new_tokens=MAX_NEW), summary={}, results=rows), f)
    with pytest.raises(AssertionError, match="other settings"):
        from_results(model, tok, tmp_path / "bare", str(tmp_path / "bare.json"))
    stated = result_file(tmp_path / "eval.json", rows, dtype="float32", model_fingerprint=weights_fingerprint(model))
    assert from_results(model, tok, tmp_path / "stated", stated)["rule_match"] == 1.0


def test_a_failed_build_leaves_no_complete_looking_cache(cache, model, tok, tmp_path):
    # tokens this model would not produce after these prompts (every sequence reversed): the base head does not
    # reproduce them, so the directory must not get a meta.json and cannot be opened as a cache
    rows = [dict(id=cache.meta["ids"][i], tokens=cache.seq(i)[1].tolist()[::-1]) for i in range(len(QUESTIONS))]
    with pytest.raises(SystemExit, match="rule_match = 0.0"):
        from_results(model, tok, tmp_path / "wrong", result_file(tmp_path / "eval.json", rows))
    assert os.path.exists(tmp_path / "wrong" / "hidden.f16") and not os.path.exists(tmp_path / "wrong" / "meta.json")
    with pytest.raises(FileNotFoundError):
        open_cache(str(tmp_path / "wrong"))


def test_wide_batches_are_fed_in_column_blocks(model, tok, monkeypatch):
    # two right-padded rows of 37 columns; a bound of 3 columns' worth of attention entries forces 13 passes
    prompts = [encode_prompt(tok, q, True) for q in QUESTIONS[:2]]
    width = max(len(p) for p in prompts)
    ids = torch.tensor([p + [0] * (width - len(p)) for p in prompts])
    whole = forward_hidden(model, ids)
    passes, forward = [], model.model.forward
    monkeypatch.setattr(model.model, "forward", lambda **kw: passes.append(kw["input_ids"].shape[1]) or forward(**kw))
    per_column = 2 * model.config.num_attention_heads * width * 4
    blocks = forward_hidden(model, ids, max_bytes=3 * per_column)
    assert passes == [3] * (width // 3) + [width % 3] * (width % 3 > 0) and blocks.shape == whole.shape
    assert torch.allclose(blocks, whole, atol=1e-5)
    for r, p in enumerate(prompts):                                 # same next token after every real position
        assert torch.equal(model.lm_head(blocks[r, :len(p)]).argmax(-1), model.lm_head(whole[r, :len(p)]).argmax(-1))


def test_an_interrupted_build_is_continued_with_its_tokens(cache, model, tok, tmp_path):
    # the state after a crash in the hidden-state pass: tokens and offsets exist, meta.json does not
    def no_generation(*_, **__):
        raise AssertionError("the saved tokens must be reused")
    os.makedirs(tmp_path / "again")
    np.save(tmp_path / "again" / "tokens.npy", cache.tokens)
    np.save(tmp_path / "again" / "offsets.npy", cache.offsets)
    np.memmap(tmp_path / "again" / "hidden.f16", dtype=np.float16, mode="w+", shape=(7, 3)).flush()   # a torn file
    meta = build(model, tok, tmp_path / "again", generate=no_generation)
    again = open_cache(str(tmp_path / "again"))
    assert meta["rule_match"] == 1.0 and meta["ids"] == cache.meta["ids"]
    assert np.array_equal(again.tokens, cache.tokens) and np.array_equal(again.offsets, cache.offsets)
    assert np.array_equal(np.asarray(again.hidden), np.asarray(cache.hidden))
    # tokens of another problem list are refused, and a complete cache is still never overwritten
    with pytest.raises(AssertionError, match="holds the tokens of 8 sequences"):
        os.remove(tmp_path / "again" / "meta.json")
        build_cache(model, tok, PROBLEMS[:5], str(tmp_path / "again"), thinking=True, max_new=MAX_NEW,
                    subsets=["medusa"], model_name="tiny", generate=no_generation)
    with pytest.raises(FileExistsError):
        build(model, tok, cache_dir(cache), generate=greedy_generate)


def cache_dir(cache) -> str:
    return os.path.dirname(cache.hidden.filename)


# A sampled rule for the tiny model (its logits are small: only a low temperature gives a peaked distribution).
SAMPLED = DecodingRule(temperature=0.02, top_k=20, top_p=0.95, seed=3)


@torch.no_grad()
def sampled_generate(model, prompts, max_new, *, greedy, temperature, top_k, top_p, seed, row_streams, **_):
    """Stand-in for grpo_medusa.common.fastgen.generate under a sampled rule: token t of a prompt is decided by the uniform
    number of (seed, prompt, t). Sequence i is cut after max_new - 2 i tokens, like greedy_generate."""
    assert not greedy and row_streams
    rule, out = DecodingRule(temperature, top_k, top_p, seed), []
    for i, prompt in enumerate(prompts):
        ids, uniform = list(prompt), rule.uniforms(prompt, max_new)
        for t in range(max_new - 2 * i):
            h = model.model(input_ids=torch.tensor([ids])).last_hidden_state[0, -1]
            ids.append(int(rule.pick(model.lm_head(h)[None], uniform[t:t + 1])))
        out.append(ids[len(prompt):])
    return out, [False] * len(out), {}


def test_cache_of_a_sampled_decoding_rule(cache, model, tok, tmp_path):
    """The cache of a sampled rule holds the sampled AR outputs; the teacher-forced pass reproduces every token with
    the same random numbers (rule_match), and a result file is only accepted if it states this very rule."""
    meta = build(model, tok, tmp_path / "sampled", generate=sampled_generate, rule=SAMPLED)
    sampled = open_cache(str(tmp_path / "sampled"))
    assert meta["rule_match"] == 1.0 and meta["generation"]["decoding"] == SAMPLED.describe()
    assert cache.meta["generation"]["decoding"] == "greedy"
    assert np.array_equal(sampled.offsets, cache.offsets)                       # same lengths as the greedy cache ...
    assert 0.1 < (sampled.tokens != cache.tokens).mean()                        # ... but other tokens
    with torch.no_grad():                                                       # and not what the argmax would give
        argmax = model.lm_head(hidden_rows(sampled)).argmax(-1).numpy()
    assert 0.1 < (argmax != sampled.tokens).mean() < 0.9

    rows = [dict(id=sampled.meta["ids"][i], tokens=sampled.seq(i)[1].tolist()) for i in range(len(QUESTIONS))]

    def from_file(name, rule=SAMPLED, **meta):
        return build_cache(model, tok, PROBLEMS, str(tmp_path / name), thinking=True, max_new=MAX_NEW,
                           subsets=["medusa"], model_name="tiny", token_budget=250, rule=rule,
                           results_file=result_file(tmp_path / "eval.json", rows, **meta))

    again = from_file("again", decoding=SAMPLED.describe())
    assert again["rule_match"] == 1.0
    assert np.array_equal(np.asarray(open_cache(str(tmp_path / "again")).hidden), np.asarray(sampled.hidden))
    for n, (rule, stated) in enumerate([(SAMPLED, "greedy"),                                  # file of another rule
                                        (DecodingRule(), SAMPLED.describe()),
                                        (DecodingRule(0.02, 20, 0.95, seed=4), SAMPLED.describe())]):
        with pytest.raises(AssertionError, match="other settings"):
            from_file(f"refused{n}", rule=rule, decoding=stated)
    # a file that claims another seed than the one that produced its tokens: the random numbers do not fit the tokens
    other_seed = DecodingRule(0.02, 20, 0.95, seed=4)
    with pytest.raises(SystemExit, match="rule_match = 0"):
        from_file("wrong_seed", rule=other_seed, decoding=other_seed.describe())
    assert not os.path.exists(tmp_path / "wrong_seed" / "meta.json")


def test_length_batches():
    batches = length_batches([5, 3, 9, 4, 4, 100], token_budget=12)
    assert batches == [[1, 3, 4], [0], [2], [5]]                   # similar lengths together; a too long one alone
    assert length_batches([], 12) == []


# -------------------------------------------------------------------------------------------------- training rows
def test_rows_targets_and_previous_tokens(cache):
    """Head k at row j: target tokens[j + k], previous tokens tokens[j : j + k], nothing beyond the sequence end."""
    data, rows = Rows([cache]), np.arange(len(cache.tokens))
    hidden, window, left = data.batch(data.hidden(rows), rows, K, "cpu")
    assert torch.equal(hidden, hidden_rows(cache))
    for i in range(len(QUESTIONS)):
        tokens = cache.seq(i)[1]
        for j in range(len(tokens)):
            r = cache.offsets[i] + j
            assert left[r] == len(tokens) - 1 - j
            ahead = tokens[j:j + K + 1].tolist()                   # the row's own token and those that follow it
            assert window[r, :len(ahead)].tolist() == ahead


def test_rows_over_two_caches_and_problem_holdout(cache):
    data = Rows([cache, cache])                                    # e.g. original and rephrased questions
    n = len(cache.tokens)
    rows = np.array([0, n - 1, n + 5, 2 * n - 1])
    hidden, window, left = data.batch(data.hidden(rows), rows, K, "cpu")
    assert left.tolist() == [LENGTHS[0] - 1, 0, LENGTHS[0] - 6, 0]
    assert torch.equal(hidden[2], hidden_rows(cache, 5))
    assert window[2].tolist() == cache.tokens[5:5 + K + 1].tolist()
    train_rows, held_rows = split_rows([cache, cache], 0.02, np.random.default_rng(0))
    assert len(train_rows) + len(held_rows) == 2 * n and not set(train_rows) & set(held_rows)
    assert np.array_equal(held_rows[len(held_rows) // 2:], held_rows[:len(held_rows) // 2] + n)   # both copies held out
    assert len(held_rows) // 2 in LENGTHS                          # exactly one of the 8 problems


def test_epoch_pools_visit_every_row_once():
    rows = np.arange(1000)[np.arange(1000) % 7 != 0]               # training rows have gaps (held-out sequences)
    pools = epoch_pools(rows, pool_rows=200, rng=np.random.default_rng(0), chunk_rows=50)
    assert [len(p) for p in pools] == [200, 200, 200, 200, 57]
    assert all(np.array_equal(p, np.sort(p)) for p in pools)       # sorted: read front to back
    assert np.array_equal(np.sort(np.concatenate(pools)), rows)
    assert len(np.unique(pools[0] // 100)) > 2                     # a pool mixes distant parts of the cache
    again = epoch_pools(rows, 200, np.random.default_rng(0), 50)
    other = epoch_pools(rows, 200, np.random.default_rng(1), 50)
    assert np.array_equal(again[0], pools[0]) and not np.array_equal(other[0], pools[0])


def test_learning_rate_schedule():
    lrs = [learning_rate(s, total=100, warmup=10, peak=1.0) for s in range(100)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0) and max(lrs) == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(lrs[9:], lrs[10:])) and lrs[-1] < 0.01


# ------------------------------------------------------------------------------------------------------- training
@pytest.mark.parametrize("arch", ["medusa", "hydra"])
def test_training_learns_and_saves(cache, model, arch, tmp_path):
    config, out_dir = train_config(arch), str(tmp_path / "medusa")
    untrained = evaluate_heads(MedusaHeads(config["heads"], *frozen(model)), cache)
    heads, metrics = train_heads([cache], *frozen(model), config, out_dir)
    trained = evaluate_heads(heads, cache)                         # all rows; 7 of the 8 sequences were trained on

    log = [json.loads(line) for line in open(os.path.join(out_dir, "train_log.jsonl"))]
    losses = [entry["loss"] for entry in log if "loss" in entry]
    late = np.mean(losses[len(losses) // 2:], axis=0)              # second half of the log (one batch alone is noisy)
    assert log[0]["step"] == 0 and len([e for e in log if "heldout" in e]) == config["train"]["epochs"] + 1
    for k in range(K):
        assert late[k] < 0.6 * losses[0][k]                        # the loss of every head goes down
        assert trained[k]["top1"] > untrained[k]["top1"] + 0.2     # and its accuracy well above the untrained value
        assert trained[k]["top1"] <= trained[k]["top4"] <= trained[k]["top16"]
        assert trained[k]["n"] == len(cache.tokens) - sum(min(k + 1, n) for n in LENGTHS)   # rows with a target
    assert metrics["train_rows"] + metrics["heldout_rows"] == len(cache.tokens)

    # prev_tokens: hydra heads use every one of them, medusa heads none
    h = hidden_rows(cache, slice(0, 6))
    prev = torch.from_numpy(cache.tokens[:12].astype(np.int64)).reshape(6, 2)
    for column in range(2):
        changed = prev.clone()
        changed[:, column] += 1
        same = torch.equal(heads.head_logits(2, h, changed), heads.head_logits(2, h, prev))
        assert same == (arch == "medusa")

    # the saved folder reloads to the same heads and holds nothing of the backbone's size
    loaded = load_heads(out_dir, model)
    assert torch.equal(loaded.head_logits(2, h, prev), heads.head_logits(2, h, prev))
    saved = load_file(os.path.join(out_dir, "heads.safetensors"))
    assert all(model.config.vocab_size not in t.shape for t in saved.values())
    folder_bytes = sum(os.path.getsize(os.path.join(out_dir, f)) for f in os.listdir(out_dir))
    assert folder_bytes < 0.1 * 4 * model.lm_head.weight.numel()   # under a tenth of the float32 LM head alone
    assert sorted(os.listdir(out_dir)) == ["config.json", "heads.safetensors", "train_log.jsonl", "train_metrics.json"]


def test_training_is_deterministic(cache, model, tmp_path):
    config = train_config("hydra", depth=2, epochs=1)
    first, _ = train_heads([cache], *frozen(model), config, str(tmp_path / "a"))
    second, _ = train_heads([cache], *frozen(model), config, str(tmp_path / "b"))
    other_seed, _ = train_heads([cache], *frozen(model), train_config("hydra", depth=2, epochs=1, seed=1),
                                str(tmp_path / "c"))
    for name, value in first.state_dict().items():
        assert torch.equal(value, second.state_dict()[name])
    assert not torch.equal(first.mlps[0][0].weight, other_seed.mlps[0][0].weight)


def test_training_refuses_held_out_problems(cache, model, tmp_path):
    validation = open_cache(os.path.dirname(cache.hidden.filename))
    validation.meta["subsets"] = ["val"]                           # a cache of validation problems (policy selection)
    with pytest.raises(AssertionError, match="held-out"):
        train_heads([validation], *frozen(model), train_config("medusa"), str(tmp_path / "x"))
    untrained = MedusaHeads(train_config("medusa")["heads"], *frozen(model))
    assert len(evaluate_heads(untrained, validation)) == K         # evaluating on such a cache is what it is for

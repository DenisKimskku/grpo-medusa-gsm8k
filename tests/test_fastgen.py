"""CPU tests of grpo_medusa/common/fastgen.py on the tiny random Qwen3 (2 layers, hidden 64, real tokenizer and vocabulary)."""
import collections

import pytest
import torch

from grpo_medusa.common import fastgen
from grpo_medusa.common.modelio import load_tokenizer
from grpo_medusa.common.prompt import encode_prompt, special_ids
from grpo_medusa.common.tiny import make_tiny_model

MAX_NEW = 48
QUESTIONS = ["What is 2 + 3?",
             "Tom has 5 apples and eats 2 of them. Then he buys 7 more apples at the market. How many has he now?",
             "A train travels 60 miles per hour for 3 hours. How far does it go?",
             "Sum of 1 and 1?",
             "A farmer has 12 cows and sells 5.",
             "If x = 3, what is 4x?",
             "Anna reads 20 pages a day for a week. How many pages does she read in total during that week?",
             "7 * 8 = ?"]
PROJECTIONS = [("self_attn", n) for n in ("q_proj", "k_proj", "v_proj", "o_proj")] + \
              [("mlp", n) for n in ("gate_proj", "up_proj", "down_proj")]


def chaotic_tiny(dtype=torch.float32):
    """A freshly initialised tiny model repeats its last input token forever (the tied embedding dominates the
    residual stream), so any decoding bug would go unnoticed. Scaling up the output projections of the attention and
    MLP blocks makes the next token depend on the whole context, i.e. on positions, masks and the cache."""
    model = make_tiny_model(dtype=dtype)
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.o_proj.weight.mul_(30.0)
            layer.mlp.down_proj.weight.mul_(30.0)
    return model


def hf_greedy(model, prompts, max_new, stop_ids, pad_id):
    """Reference: model.generate(do_sample=False) on the left-padded batch; ids per row, cut after the stop token."""
    width = max(map(len, prompts))
    ids = torch.full((len(prompts), width), pad_id)
    att = torch.zeros_like(ids)
    for r, p in enumerate(prompts):
        ids[r, width - len(p):] = torch.tensor(p)
        att[r, width - len(p):] = 1
    out = model.generate(input_ids=ids, attention_mask=att, do_sample=False, max_new_tokens=max_new,
                         pad_token_id=pad_id, eos_token_id=list(stop_ids))
    rows = []
    for row in out[:, width:].tolist():
        cut = next((i + 1 for i, t in enumerate(row) if t in stop_ids), len(row))
        rows.append(row[:cut])
    return rows


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


@pytest.fixture(scope="module")
def pad_id(tok):
    return special_ids(tok).pad_id


@pytest.fixture(scope="module")
def prompts(tok):
    """Eight prompts of different lengths (thinking and non-thinking templates alternate)."""
    return [encode_prompt(tok, q, thinking=i % 2 == 0) for i, q in enumerate(QUESTIONS)]


@pytest.fixture(scope="module")
def model():
    return chaotic_tiny()


@pytest.fixture(scope="module")
def stop(model, prompts, pad_id, tok):
    """Stop ids for the tests: the three tokens the tiny model emits most often, so rows stop at different times."""
    free_run = hf_greedy(model, prompts, MAX_NEW, (special_ids(tok).im_end,), pad_id)
    counts = collections.Counter(t for row in free_run for t in row)
    return tuple(t for t, _ in counts.most_common(3))


@pytest.fixture(scope="module")
def reference(model, prompts, stop, pad_id):
    ref = hf_greedy(model, prompts, MAX_NEW, stop, pad_id)
    lengths = [len(r) for r in ref]
    assert len(set(lengths)) >= 4 and min(lengths) < MAX_NEW // 2, lengths      # the batch really is ragged
    assert len({len(p) for p in prompts}) >= 6
    return ref


def run(model, prompts, stop, pad_id, max_new=MAX_NEW, **kw):
    kw = {"greedy": True, "batch_size": len(prompts), **kw}
    return fastgen.generate(model, prompts, max_new, stop_ids=stop, pad_id=pad_id, **kw)


def test_greedy_is_token_identical_to_hf_generate(model, prompts, stop, pad_id, reference):
    tokens, finished, stats = run(model, prompts, stop, pad_id)
    assert tokens == reference
    assert finished == [row[-1] in stop for row in reference]
    assert any(finished) and stats["n_tokens"] == sum(map(len, reference))
    assert stats["steps"] == max(map(len, reference)) - 1          # one forward pass per token after the prefill
    assert stats["mean_rows"] < len(prompts)                       # finished rows were evicted


def test_reference_path_and_other_cohort_sizes(model, prompts, stop, pad_id, reference):
    assert run(model, prompts, stop, pad_id, lean=False)[0] == reference          # HF modules + HF cache + eviction
    assert run(model, prompts, stop, pad_id, batch_size=3)[0] == reference        # other padding, other evictions
    assert run(model, prompts, stop, pad_id, batch_size=1)[0] == reference        # no padding, no eviction at all
    tokens, _, stats = run(model, prompts, stop, pad_id, batch_size=5)
    assert tokens == reference and [c["rows"] for c in stats["cohorts"]] == [4, 4]    # 2 equal cohorts, not 5 + 3


def test_frequent_repacking_changes_nothing(monkeypatch, model, prompts, stop, pad_id, reference):
    """CHUNK = 3: the slabs are re-allocated every third step, so growing and eviction interleave in every order."""
    monkeypatch.setattr(fastgen, "CHUNK", 3)
    assert run(model, prompts, stop, pad_id)[0] == reference
    assert run(model, prompts, stop, pad_id, batch_size=5)[0] == reference


def test_eviction_keeps_rows_aligned_with_prompts(model, prompts, stop, pad_id, reference):
    """Eviction moves rows inside the batch; whatever the order, output i must belong to prompt i."""
    for order in ([7, 5, 3, 1, 0, 2, 4, 6], [2, 6, 0, 4, 7, 1, 5, 3]):
        tokens, finished, _ = run(model, [prompts[i] for i in order], stop, pad_id)
        assert tokens == [reference[i] for i in order]
        assert finished == [reference[i][-1] in stop for i in order]


def test_sampling_is_reproducible_and_depends_on_seed(model, prompts, stop, pad_id):
    a = run(model, prompts, stop, pad_id, greedy=False, temperature=0.05, seed=1)[0]
    b = run(model, prompts, stop, pad_id, greedy=False, temperature=0.05, seed=1)[0]
    c = run(model, prompts, stop, pad_id, greedy=False, temperature=0.05, seed=2)[0]
    assert a == b and a != c
    assert all(1 <= len(row) <= MAX_NEW for row in a)


def first_token_draws(model, prompt, pad_id, n=2000, **kw):
    """n independent first tokens for one prompt (max_new=1), and the reference logits from a plain HF forward."""
    tokens, _, _ = fastgen.generate(model, [prompt] * n, 1, batch_size=250, stop_ids=(pad_id,), pad_id=pad_id, **kw)
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([prompt])).logits[0, -1]
    return torch.tensor([t[0] for t in tokens]), logits


def test_default_sampling_covers_the_full_vocabulary(monkeypatch, model, prompts, pad_id):
    """With top_k / top_p left at their defaults the first token must follow softmax(logits / T) over all 151,936
    tokens, even if the model carries the generation_config of the real checkpoint (top_k=20, top_p=0.95).
    Tokens are binned by probability rank and every bin count must lie within 5 binomial standard deviations."""
    for name, value in (("do_sample", True), ("top_k", 20), ("top_p", 0.95), ("temperature", 0.6)):
        monkeypatch.setattr(model.generation_config, name, value)
    temperature, n = 0.05, 2000                     # at this temperature the tiny model's distribution is spread out
    draws, logits = first_token_draws(model, prompts[0], pad_id, n=n, temperature=temperature, seed=3)
    probs = torch.softmax(logits / temperature, -1)
    rank = torch.empty(len(probs), dtype=torch.long)                 # rank[token] = position in the sorted distribution
    rank[probs.argsort(descending=True)] = torch.arange(len(probs))
    sorted_probs = probs.sort(descending=True).values
    edges = [0, 1, 5, 20, 200, 2000, len(probs)]
    for lo, hi in zip(edges[:-1], edges[1:]):
        expected = sorted_probs[lo:hi].sum().item()
        assert 0.03 < expected < 0.5, (lo, hi, expected)             # every bin carries real probability mass
        observed = ((rank[draws] >= lo) & (rank[draws] < hi)).sum().item()
        tolerance = 5 * (n * expected * (1 - expected)) ** 0.5
        assert abs(observed - n * expected) < tolerance, (lo, hi, observed, n * expected)


def test_top_k_and_top_p_truncate_the_distribution(model, prompts, pad_id):
    temperature = 0.05
    draws, logits = first_token_draws(model, prompts[0], pad_id, n=250, temperature=temperature, top_k=20, seed=4)
    assert set(draws.tolist()) <= set(logits.topk(20).indices.tolist()) and len(set(draws.tolist())) > 5
    draws, logits = first_token_draws(model, prompts[0], pad_id, n=250, temperature=temperature, top_p=0.3, seed=5)
    probs, order = torch.softmax(logits / temperature, -1).sort(descending=True)
    nucleus = order[:int((probs.cumsum(0) - probs < 0.3).sum())]     # smallest prefix whose mass reaches 0.3
    assert set(draws.tolist()) <= set(nucleus.tolist()) and len(set(draws.tolist())) > 5


class MergedLinear(torch.nn.Module):
    """Stand-in for a wrapper with the effective_weight() hook: .weight is the frozen base matrix, the hook returns
    the matrix with the update b @ a merged in, and forward() uses that matrix."""

    def __init__(self, base, a, b):
        super().__init__()
        self.weight, self.a, self.b, self.calls = base.weight, a, b, 0

    def effective_weight(self):
        self.calls += 1
        return self.weight + self.b @ self.a

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight + self.b @ self.a)


class FactorLinear(torch.nn.Module):
    """Stand-in for a wrapper with the lora_factors() hook (the form of grpo_medusa.grpo.lora.LoRALinear): the update stays
    in its two factors, forward() computes x W^T + scale * (x A^T) B^T."""

    def __init__(self, base, a, b):
        super().__init__()
        self.weight, self.a, self.b, self.calls = base.weight, a, b, 0

    def lora_factors(self):
        self.calls += 1
        return self.a, self.b, 1.0

    def forward(self, x):
        return x @ self.weight.T + (x @ self.a.T) @ self.b.T


@pytest.mark.parametrize("wrapper", [MergedLinear, FactorLinear])
def test_lora_hooks(wrapper, prompts, stop, pad_id, reference):
    """Every projection of the model is wrapped in a module that changes it by a rank-4 update and exposes one of
    the two hooks. HF generate calls the wrappers' forward(); the lean decoder only sees the hooks and must produce
    the same tokens. For effective_weight() a second model with the merged matrices written into plain nn.Linear
    weights must agree as well."""
    wrapped, replaced = chaotic_tiny(), chaotic_tiny()
    torch.manual_seed(1)
    wrappers = []
    for layer_w, layer_r in zip(wrapped.model.layers, replaced.model.layers):
        for block, name in PROJECTIONS:
            base = getattr(getattr(layer_w, block), name)
            a = torch.randn(4, base.in_features)
            b = 0.25 * base.weight.std() * torch.randn(base.out_features, 4)     # b @ a: half as large as the weights
            wrappers.append(wrapper(base, a, b))
            setattr(getattr(layer_w, block), name, wrappers[-1])
            with torch.no_grad():
                getattr(getattr(layer_r, block), name).weight.add_(b @ a)
    expected = hf_greedy(wrapped, prompts, MAX_NEW, stop, pad_id)
    assert expected != reference                                     # the update really changes the output
    if wrapper is MergedLinear:
        assert hf_greedy(replaced, prompts, MAX_NEW, stop, pad_id) == expected
        assert run(replaced, prompts, stop, pad_id)[0] == expected
    assert run(wrapped, prompts, stop, pad_id, batch_size=3)[0] == expected
    assert [w.calls for w in wrappers] == [1] * len(wrappers)        # hooks are read once per generate() call
    assert run(wrapped, prompts, stop, pad_id, lean=False)[0] == expected


def test_wrapper_without_a_hook_is_refused(prompts, stop, pad_id):
    """A projection that is neither an nn.Linear nor offers a hook would silently be decoded with its base weight."""
    broken = chaotic_tiny()
    attention = broken.model.layers[0].self_attn
    attention.q_proj = torch.nn.Sequential(attention.q_proj)
    attention.q_proj.weight = attention.q_proj[0].weight
    with pytest.raises(AssertionError):
        run(broken, prompts[:2], stop, pad_id)


def test_out_of_memory_splits_the_cohort_and_retries(monkeypatch, model, prompts, stop, pad_id, reference):
    """One simulated torch.OutOfMemoryError in the middle of the cohort, after the first rows were evicted: the
    cohort is split in two, both halves start again and the greedy result is unchanged."""
    real_step, calls = fastgen.LeanDecoder.step, {"n": 0}
    fail_at = min(map(len, reference)) + 2

    def step(self, *args):
        calls["n"] += 1
        if calls["n"] == fail_at:
            raise torch.OutOfMemoryError("simulated")
        return real_step(self, *args)

    monkeypatch.setattr(fastgen.LeanDecoder, "step", step)
    tokens, finished, stats = run(model, prompts, stop, pad_id)
    assert tokens == reference and finished == [row[-1] in stop for row in reference]
    assert stats["oom_retries"] == 1 and [c["rows"] for c in stats["cohorts"]] == [4, 4]


def test_single_row_that_does_not_fit_raises(monkeypatch, model, prompts, stop, pad_id):
    def step(self, *args):
        raise torch.OutOfMemoryError("simulated")

    monkeypatch.setattr(fastgen.LeanDecoder, "step", step)
    with pytest.raises(RuntimeError, match="single row"):
        run(model, prompts[:2], stop, pad_id)


def test_bfloat16_model_runs(prompts, stop, pad_id):
    """bfloat16 rounds too coarsely for token identity with HF (near-ties flip), so this only checks that both
    paths run in that dtype and agree on the first token, which both take from the HF prefill."""
    model = chaotic_tiny(torch.bfloat16)
    lean, finished, _ = run(model, prompts, stop, pad_id, max_new=12)
    stock = run(model, prompts, stop, pad_id, max_new=12, lean=False)[0]
    assert [row[0] for row in lean] == [row[0] for row in stock]
    assert all(1 <= len(row) <= 12 for row in lean) and len(finished) == len(prompts)
    sampled = run(model, prompts, stop, pad_id, max_new=12, greedy=False, temperature=0.05)[0]
    assert all(1 <= len(row) <= 12 for row in sampled)


def test_suggest_batch_size(model):
    """Tiny model: 2 layers * 2 kv heads * head_dim 16, keys + values, float32 -> 512 bytes per cached token."""
    free = 10.5 / 0.8                                # room for 10.5 rows once 20% is set aside -> 10 rows
    assert fastgen.suggest_batch_size(model, 2048, 100, free * 512 * (100 + 600)) == 10      # thinking: 600 at the peak
    assert fastgen.suggest_batch_size(model, 2048, 100, free * 512 * (100 + 300), thinking=False) == 10
    assert fastgen.suggest_batch_size(model, 50, 100, free * 512 * (100 + 50)) == 10         # short run: every token
    assert fastgen.suggest_batch_size(model, 2048, 100, 1) == 1


@pytest.mark.parametrize("quantum,batch_size,token_budget", [(1, 5, None), (5, 6, None), (7, 3, None),
                                                              (5, 8, 120), (MAX_NEW + 5, 8, None)])
def test_time_slices_give_the_same_greedy_tokens(model, prompts, stop, pad_id, reference, quantum, batch_size,
                                                 token_budget):
    """Rows that are stopped after `quantum` tokens and continued later (from an HF forward pass over prompt + tokens
    so far, in another cohort) end with the tokens of an uninterrupted run."""
    tokens, finished, stats = run(model, prompts, stop, pad_id, quantum=quantum, batch_size=batch_size,
                                  token_budget=token_budget)
    assert tokens == reference and finished == [row[-1] in stop for row in reference]
    if quantum <= 7:
        assert len(stats["cohorts"]) > len(prompts) / batch_size             # rows really were resumed
    if token_budget:                                 # rows * (width + quantum) <= budget in every cohort of 2+ rows
        sizes = [c["rows"] for c in stats["cohorts"]]
        assert max(sizes) <= token_budget // (min(map(len, prompts)) + quantum) and 1 < max(sizes) < len(prompts)


def test_time_slices_keep_cohorts_full(model, prompts, stop, pad_id, reference):
    """The point of the slices: fewer decode steps for the same tokens than cohorts that wait for their longest row."""
    whole = run(model, prompts, stop, pad_id, batch_size=4)[2]
    sliced = run(model, prompts, stop, pad_id, batch_size=4, quantum=4)[2]
    assert sliced["n_tokens"] == whole["n_tokens"] == sum(map(len, reference))
    assert sliced["mean_rows"] > whole["mean_rows"]


def test_last_cohort_is_not_sliced(model, prompts, stop, pad_id, reference):
    """A cohort that holds every row still running has nobody to make room for: it runs on instead of stopping
    after `quantum` tokens (to the end without a token budget, as far as the budget allows with one)."""
    tokens, _, stats = run(model, prompts, stop, pad_id, quantum=3)          # all 8 rows fit into the first cohort
    assert tokens == reference and [c["rows"] for c in stats["cohorts"]] == [len(prompts)]
    widest = max(map(len, prompts))
    tokens, _, stats = run(model, prompts, stop, pad_id, quantum=3, token_budget=len(prompts) * (widest + 10))
    assert tokens == reference
    # a slice of 10 tokens, not 3: the prefill gives the first token and 9 decode steps the others
    assert stats["cohorts"][0] == dict(rows=len(prompts), steps=9, sec=stats["cohorts"][0]["sec"])
    assert 1 < len(stats["cohorts"]) < MAX_NEW // 3


def test_wide_prefill_in_blocks_is_the_same_computation(monkeypatch, model, prompts, stop, pad_id, reference):
    """Resumed rows are prefilled in column blocks when they are wide; forced here with a tiny bound and block size."""
    real_prefill, widths = fastgen._prefill, []

    def prefill(model_, ids, real, pos):
        widths.append(ids.shape[1])
        return real_prefill(model_, ids, real, pos)

    monkeypatch.setattr(fastgen, "PREFILL_BYTES", 1)
    monkeypatch.setattr(fastgen, "PREFILL_MIN_BLOCK", 7)
    monkeypatch.setattr(fastgen, "_prefill", prefill)
    tokens, _, _ = run(model, prompts, stop, pad_id, quantum=9)
    assert tokens == reference and max(widths) > 3 * 7                       # several blocks per forward pass


def sampled(model, prompts, stop, pad_id, **kw):
    kw = {"greedy": False, "temperature": 0.05, "top_k": 20, "top_p": 0.95, "row_streams": True, "seed": 7, **kw}
    return run(model, prompts, stop, pad_id, **kw)[0]


def test_row_streams_make_sampling_independent_of_batching(model, prompts, stop, pad_id, reference):
    """With one random stream per prompt a sampled answer depends on (seed, prompt) only: not on the batch size, the
    time slices, or which other prompts are in the call."""
    a = sampled(model, prompts, stop, pad_id)
    assert a != reference and len({tuple(row) for row in a}) == len(a)       # sampled, and rows differ
    assert sampled(model, prompts, stop, pad_id, batch_size=1) == a
    assert sampled(model, prompts, stop, pad_id, batch_size=3, quantum=5) == a
    assert sampled(model, prompts[2:5], stop, pad_id) == a[2:5]
    assert sampled(model, prompts[::-1], stop, pad_id, quantum=2, token_budget=150) == a[::-1]
    assert sampled(model, prompts, stop, pad_id, seed=8) != a
    with pytest.raises(AssertionError, match="equal prompts"):
        sampled(model, [prompts[0], prompts[0]], stop, pad_id)


def test_inverse_sampling_follows_the_truncated_distribution():
    """_sample_inverse with evenly spaced uniform numbers returns every token as often as its probability after
    temperature, top-k and nucleus truncation says (HF's order), to within one draw."""
    logits = torch.tensor([2.0, 0.5, 1.5, -1.0, 1.0, 0.0])
    n = 10000
    u = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    for temperature, top_k, top_p in [(1.0, 0, 1.0), (0.6, 4, 1.0), (0.6, 0, 0.8), (0.6, 4, 0.8), (0.7, 1, 0.5)]:
        draws = fastgen._sample_inverse(logits.repeat(n, 1), temperature, top_k, top_p, u)
        probs = torch.softmax(logits.double() / temperature, -1)
        order = probs.argsort(descending=True)
        if top_k:
            probs[order[top_k:]] = 0
            probs /= probs.sum()
        if top_p < 1:
            sorted_probs = probs[order]
            probs[order[sorted_probs.cumsum(0) - sorted_probs >= top_p]] = 0
            probs /= probs.sum()
        counts = torch.bincount(draws, minlength=len(logits)).double()
        assert (counts - n * probs).abs().max() <= 1.0, (temperature, top_k, top_p, counts, n * probs)
        assert draws[0] == order[0] and (counts[probs == 0] == 0).all()      # u near 0 gives the most likely token


def test_out_of_memory_in_a_time_slice_repeats_that_slice(monkeypatch, model, prompts, stop, pad_id, reference):
    """A simulated torch.OutOfMemoryError in a later slice: the cohort is split, the slice starts again from the
    tokens its rows had before it, and the result is unchanged."""
    real_step, calls = fastgen.LeanDecoder.step, {"n": 0}

    def step(self, *args):
        calls["n"] += 1
        if calls["n"] == 12:
            raise torch.OutOfMemoryError("simulated")
        return real_step(self, *args)

    monkeypatch.setattr(fastgen.LeanDecoder, "step", step)
    tokens, finished, stats = run(model, prompts, stop, pad_id, quantum=5)
    assert tokens == reference and finished == [row[-1] in stop for row in reference]
    assert stats["oom_retries"] == 1
    assert sampled(model, prompts, stop, pad_id, quantum=5) == sampled(model, prompts, stop, pad_id)


@pytest.mark.parametrize("kw", [dict(batch_size=3), dict(batch_size=3, quantum=5), dict(batch_size=8, quantum=7,
                                                                                         token_budget=400)])
def test_on_complete_reports_every_prompt_once_with_its_final_tokens(model, prompts, stop, pad_id, reference, kw):
    seen, calls = {}, []

    def on_complete(done):
        assert done and not set(done) & set(seen)                # never empty, never a prompt twice
        seen.update(done)
        calls.append(len(done))

    tokens, _, _ = run(model, prompts, stop, pad_id, greedy=True, on_complete=on_complete, **kw)
    assert tokens == reference
    assert [seen[i] for i in range(len(prompts))] == tokens
    assert len(calls) > 1                                        # reported while the run is going, not only at the end

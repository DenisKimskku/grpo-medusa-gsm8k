"""Problem sampler: mixed-group probability, decayed counts, Beta prior, floor, sampling without replacement,
rephrased questions, state round trip (pure numpy, no model)."""
import json
from collections import Counter

import numpy as np
import pytest

from grpo_medusa.grpo.sampler import ProblemSampler, mixed_group_probability


def toy_problems(n):
    return [dict(id=f"toy-{i}", index=100 + i, question=f"question {i}", gold=float(i)) for i in range(n)]


def test_mixed_group_probability():
    assert mixed_group_probability(0.0, 8) == 0.0 and mixed_group_probability(1.0, 8) == 0.0
    assert mixed_group_probability(0.5, 8) == pytest.approx(1 - 2 * 0.5 ** 8)       # 0.992
    assert mixed_group_probability(0.5, 2) == pytest.approx(0.5)        # two fair coins differ half of the time
    assert mixed_group_probability(0.3, 3) == pytest.approx(1 - 0.027 - 0.343)
    p = np.linspace(0, 1, 101)
    w = mixed_group_probability(p, 8)
    assert np.allclose(w, w[::-1]) and w.argmax() == 50                 # symmetric in p <-> 1 - p, largest at 0.5


def test_weights_for_never_half_and_always_solved_problems():
    sampler = ProblemSampler(toy_problems(4), group_size=8, prior=(1e-9, 1e-9), floor=0.05)   # almost no prior
    sampler.update(0, 8, 0)
    sampler.update(1, 8, 4)
    sampler.update(2, 8, 8)                                             # problem 3 has no data: p_hat = a / (a + b)
    assert sampler.p_hat() == pytest.approx([0.0, 0.5, 1.0, 0.5], abs=1e-9)
    assert sampler.weights() == pytest.approx([0.05, 1 - 2 * 0.5 ** 8 + 0.05, 0.05, 1 - 2 * 0.5 ** 8 + 0.05])


def test_beta_prior_posterior_mean():
    sampler = ProblemSampler(toy_problems(3), group_size=8, prior=(1.0, 1.0))
    sampler.update(1, 8, 8)
    sampler.update(2, 8, 0)
    assert sampler.p_hat() == pytest.approx([1 / 2, 9 / 10, 1 / 10])    # (solved + a) / (seen + a + b)
    assert ProblemSampler(toy_problems(1), 8, prior=(2.0, 6.0)).p_hat() == pytest.approx([0.25])
    assert 0.5 < sampler.weights()[1] < sampler.weights()[0]            # one solved group does not rule a problem out


def test_counts_decay_at_each_visit():
    sampler = ProblemSampler(toy_problems(2), group_size=8, decay=0.5)
    sampler.update(0, 8, 8)
    sampler.update(0, 8, 0)
    assert sampler.seen[0] == 0.5 * 8 + 8 and sampler.solved[0] == 0.5 * 8 + 0     # the old group counts half
    assert sampler.seen[1] == 0 and sampler.solved[1] == 0             # other problems are not touched
    for _ in range(50):                                     # always solved: the counts converge to G / (1 - decay)
        sampler.update(1, 8, 8)
    assert sampler.seen[1] == pytest.approx(16.0) and sampler.p_hat()[1] == pytest.approx(17 / 18)
    no_decay = ProblemSampler(toy_problems(1), group_size=8, decay=1.0)
    no_decay.update(0, 8, 8)
    no_decay.update(0, 8, 0)
    assert (no_decay.seen[0], no_decay.solved[0]) == (16, 8)


def test_sampling_is_without_replacement_and_reproducible():
    sampler = ProblemSampler(toy_problems(20), group_size=8)
    picks = sampler.sample(20, np.random.default_rng(0))
    assert sorted(p["pos"] for p in picks) == list(range(20))           # all 20, each exactly once
    for seed in range(20):
        assert len({p["pos"] for p in sampler.sample(5, np.random.default_rng(seed))}) == 5
    same = [[p["pos"] for p in sampler.sample(5, np.random.default_rng([3, 7]))] for _ in range(2)]
    assert same[0] == same[1]                                           # (seed, iteration) fixes the picks
    assert same[0] != [p["pos"] for p in sampler.sample(5, np.random.default_rng([3, 8]))]
    pick = sampler.sample(1, np.random.default_rng(0))[0]
    assert pick == dict(pos=pick["pos"], index=100 + pick["pos"], variant=-1, question=f"question {pick['pos']}",
                        gold=float(pick["pos"]), pool="original")
    with pytest.raises(ValueError):
        sampler.sample(21, np.random.default_rng(0))                    # more problems than exist


def test_sampling_frequencies_follow_the_weights():
    sampler = ProblemSampler(toy_problems(3), group_size=8, prior=(1e-9, 1e-9), floor=0.05)
    sampler.update(0, 8, 0)                                             # never solved  -> weight 0.05
    sampler.update(1, 8, 4)                                             # half solved   -> weight 1.042
    sampler.update(2, 8, 8)                                             # always solved -> weight 0.05
    rng = np.random.default_rng(0)
    counts = Counter(sampler.sample(1, rng)[0]["pos"] for _ in range(4000))
    expected = sampler.weights() / sampler.weights().sum()              # [0.044, 0.912, 0.044]
    assert [counts[i] / 4000 for i in range(3)] == pytest.approx(expected, abs=0.02)
    assert counts[0] > 0 and counts[2] > 0                              # the floor keeps every problem in play


def test_uniform_mode_ignores_the_statistics():
    sampler = ProblemSampler(toy_problems(3), group_size=8, mode="uniform")
    sampler.update(0, 8, 8)
    assert sampler.weights().tolist() == [1.0, 1.0, 1.0]
    with pytest.raises(AssertionError):
        ProblemSampler(toy_problems(3), group_size=8, mode="hardest")


def test_rephrased_questions():
    rephrased = {"100": [dict(question="alt A", gold=0.0), dict(question="alt B", gold="0")]}    # problem 0 only
    always = ProblemSampler(toy_problems(2), group_size=8, rephrased=rephrased, p_rephrased=1.0)
    seen_variants = set()
    for seed in range(30):
        by_pos = {p["pos"]: p for p in always.sample(2, np.random.default_rng(seed))}
        assert by_pos[0]["variant"] in (0, 1) and by_pos[0]["question"] == ("alt A", "alt B")[by_pos[0]["variant"]]
        assert by_pos[0]["index"] == 100 and by_pos[0]["gold"] == 0.0 and isinstance(by_pos[0]["gold"], float)
        assert by_pos[1]["variant"] == -1 and by_pos[1]["question"] == "question 1"     # it has no rephrasings
        seen_variants.add(by_pos[0]["variant"])
    assert seen_variants == {0, 1}
    never = ProblemSampler(toy_problems(2), group_size=8, rephrased=rephrased, p_rephrased=0.0)
    assert all(p["variant"] == -1 for seed in range(30) for p in never.sample(2, np.random.default_rng(seed)))
    half = ProblemSampler(toy_problems(1), group_size=8, rephrased=rephrased, p_rephrased=0.5)
    n = sum(half.sample(1, np.random.default_rng(seed))[0]["variant"] >= 0 for seed in range(400))
    assert 150 < n < 250


def test_initial_outcomes_from_json(tmp_path):
    path = tmp_path / "outcomes.json"
    path.write_text(json.dumps({"100": [8, 6], "102": [4, 0], "999": [5, 5]}))     # 999 is not a training problem
    sampler = ProblemSampler(toy_problems(3), group_size=8)
    sampler.load_outcomes(str(path))
    assert sampler.seen.tolist() == [8, 0, 4] and sampler.solved.tolist() == [6, 0, 0]
    assert sampler.p_hat() == pytest.approx([7 / 10, 1 / 2, 1 / 6])


def test_state_dict_round_trip():
    sampler = ProblemSampler(toy_problems(6), group_size=8)
    rng = np.random.default_rng(1)
    for _ in range(10):
        for pick in sampler.sample(3, rng):
            sampler.update(pick["pos"], 8, int(rng.integers(9)))
    state = json.loads(json.dumps(sampler.state_dict()))                # plain lists of floats: survives serialisation
    other = ProblemSampler(toy_problems(6), group_size=8)
    other.load_state_dict(state)
    assert np.array_equal(other.seen, sampler.seen) and np.array_equal(other.solved, sampler.solved)
    picks = [[p["pos"] for p in s.sample(3, np.random.default_rng(5))] for s in (sampler, other)]
    assert picks[0] == picks[1]
    for other_problems in (toy_problems(5), toy_problems(6)[::-1]):    # a different problem list, or another order
        with pytest.raises(AssertionError):
            ProblemSampler(other_problems, group_size=8).load_state_dict(state)


def test_backward_questions():
    rephrased = {"100": [dict(question="alt A", gold=0.0)]}
    backward = {"100": [dict(question="back A", gold=7.0), dict(question="back B", gold="8")]}      # problem 0 only
    always = ProblemSampler(toy_problems(2), group_size=8, rephrased=rephrased, p_rephrased=0.0, backward=backward,
                            p_backward=1.0)
    for seed in range(20):
        by_pos = {p["pos"]: p for p in always.sample(2, np.random.default_rng(seed))}
        assert by_pos[0]["pool"] == "backward" and by_pos[0]["question"] in ("back A", "back B")
        assert by_pos[0]["gold"] == (7.0 if by_pos[0]["question"] == "back A" else 8.0)
        assert by_pos[1]["pool"] == "original" and by_pos[1]["variant"] == -1                 # it has no variants
    mixed = ProblemSampler(toy_problems(1), group_size=8, rephrased=rephrased, p_rephrased=0.3, backward=backward,
                           p_backward=0.4)
    pools = [mixed.sample(1, np.random.default_rng(seed))[0]["pool"] for seed in range(2000)]
    for pool, share in (("backward", 0.4), ("rephrased", 0.3), ("original", 0.3)):
        assert abs(pools.count(pool) / 2000 - share) < 0.04
    # without a backward pool the picks are those of the earlier sampler (same random draws)
    old = ProblemSampler(toy_problems(1), group_size=8, rephrased=rephrased, p_rephrased=0.5)
    new = ProblemSampler(toy_problems(1), group_size=8, rephrased=rephrased, p_rephrased=0.5, backward=backward)
    for seed in range(50):
        a, b = (s.sample(1, np.random.default_rng(seed))[0] for s in (old, new))
        assert a == b and a["pool"] in ("original", "rephrased")


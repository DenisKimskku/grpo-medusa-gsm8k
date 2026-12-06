"""Offline simulator against the real decoder on a tiny backbone: with the same heads and the same policy the
simulator must return the decoder's round log without running the backbone."""
import json

import numpy as np
import pytest
import torch

from decoding_helpers import POLICIES, ScriptedHeads, greedy_ar, prompts, random_heads, sometimes, tiny_backbone
from p2.medusa.data import open_cache
from p2.medusa.decode import head_candidates, speculative_decode
from p2.medusa.metrics import summarize_rounds
from p2.medusa.policy import PolicyConfig
from p2.medusa.simulate import (TABLE_HEADER, compare_logs, fit_calibrators, grid_configs, load_sequences, simulate,
                                sweep, table_line)

N = 24


class MemoryCache:
    """Stand-in for data.HiddenCache with float32 rows (a real cache stores float16)."""

    def __init__(self, sequences: list):
        self.sequences, self.meta = sequences, {"n_seqs": len(sequences)}

    def seq(self, i: int):
        tokens, hidden = self.sequences[i]
        return hidden.numpy(), np.asarray(tokens, dtype=np.int32)


@pytest.fixture(scope="module")
def setup():
    model, prompt_list = tiny_backbone(), prompts(2)
    sequences = [greedy_ar(model, p, N) for p in prompt_list]          # (tokens, hidden) of two problems
    tokens = [t for seq, _ in sequences for t in seq]
    hidden = torch.cat([h for _, h in sequences])
    heads = {
        "mixed": ScriptedHeads(tokens, hidden, n_heads=3, right=sometimes()),
        "mixed_rank2": ScriptedHeads(tokens, hidden, n_heads=3, rank=2, right=sometimes()),
        "oracle_rank3": ScriptedHeads(tokens, hidden, n_heads=3, rank=3),
        "random_medusa": random_heads(model, "medusa"),
        "random_hydra": random_heads(model, "hydra"),
    }
    return model, prompt_list, sequences, heads


def assert_same_log(real: list, simulated: list):
    def exact(log):
        return [{k: v for k, v in r.items() if k != "q"} for r in log]
    assert exact(real) == exact(simulated)
    for a, b in zip(real, simulated):
        assert a["q"] == pytest.approx(b["q"], abs=1e-4)


def check_against_decoder(setup, heads, cfg, max_new=N, stop_ids=()):
    """Runs the decoder and the simulator on both problems; returns the decoder's rounds, calls and tokens."""
    model, prompt_list, sequences, _ = setup
    all_rounds, all_calls, all_tokens = [], 0, 0
    for prompt, (G, H) in zip(prompt_list, sequences):
        tokens, rounds, calls = speculative_decode(model, heads, prompt, max_new, cfg, stop_ids)
        n = len(tokens)
        assert tokens == G[:n]                               # what a cache of this run would contain
        table = head_candidates(heads, H[:n], torch.tensor(G[:n]), cfg.c_max[:cfg.max_depth])
        sim_rounds, sim_calls = simulate(G[:n], table, cfg, stop_ids, max_new)
        assert_same_log(rounds, sim_rounds)
        assert sim_calls == calls
        all_rounds, all_calls, all_tokens = all_rounds + rounds, all_calls + calls, all_tokens + n
    return all_rounds, all_calls, all_tokens


@pytest.mark.parametrize("kind, policy", [
    ("mixed", "chain2"), ("mixed", "chain3"), ("mixed", "wide"), ("mixed", "budget"), ("mixed", "adaptive"),
    ("mixed", "gated_tree"), ("mixed_rank2", "wide"), ("mixed_rank2", "budget"), ("mixed_rank2", "adaptive"),
    ("mixed_rank2", "gated_tree"), ("oracle_rank3", "wide"), ("oracle_rank3", "gated_tree"),
    ("random_medusa", "chain3"), ("random_medusa", "adaptive"), ("random_hydra", "wide"), ("random_hydra", "budget"),
    ("random_hydra", "adaptive"), ("random_hydra", "gated_tree")])
def test_simulator_returns_the_decoder_log(setup, kind, policy):
    rounds, _, _ = check_against_decoder(setup, setup[3][kind], POLICIES[policy])
    if kind == "mixed" and policy == "adaptive":             # the comparison covers every kind of round
        assert {r["gamma"] for r in rounds} == {0, 1, 2, 3} and {r["K"] for r in rounds} >= {0, 1, 2}
    if policy == "gated_tree":                               # a gated tree under a node budget (3 + 9 + 2 nodes fit)
        assert max(r["nodes"] for r in rounds) <= 14
        assert all(a >= t - 1e-6 for r in rounds for a, t in zip(r["q"], POLICIES[policy].min_accept))
        if kind == "mixed_rank2":                            # the budget is reached, and rounds stop at every depth
            assert max(r["nodes"] for r in rounds) == 14 and {r["gamma"] for r in rounds} == {0, 1, 2, 3}


@pytest.mark.parametrize("policy", ["chain3", "adaptive", "gated_tree"])
def test_simulator_handles_the_token_cap_and_stop_tokens(setup, policy):
    heads = setup[3]["mixed"]
    for max_new in (1, 2, 5, 11):                            # sequences cut by the cap (no stop token at the end)
        check_against_decoder(setup, heads, POLICIES[policy], max_new=max_new)
    for position in (0, 4, 9):                               # sequences ended by a stop token, well before the cap
        stops = {G[position] for G, _ in setup[2]}
        rounds, calls, n_tokens = check_against_decoder(setup, heads, POLICIES[policy], stop_ids=stops)
        assert n_tokens <= 2 * (position + 1)


def test_sweep_matches_decoder_metrics_and_marks_the_frontier(setup):
    heads = setup[3]["mixed_rank2"]
    configs = [POLICIES["chain2"], POLICIES["wide"], POLICIES["budget"], POLICIES["adaptive"],
               PolicyConfig(2, [3, 3], min_accept=[0.3, 0.3]), PolicyConfig(3, [2, 2, 2]), POLICIES["gated_tree"]]
    # one table for all policies, as wide as the widest of them: narrower policies read a part of it
    sequences = load_sequences(MemoryCache(setup[2]), heads, [4, 3, 2], "cpu", batch=128)
    rows = sweep(sequences, configs, (), N)
    for cfg, row in zip(configs, rows):
        rounds, calls, t = check_against_decoder(setup, heads, cfg)
        expected = summarize_rounds(rounds, t, t, calls, t, cfg.max_depth)
        assert {k: row[k] for k in expected} == expected and row["policy"]["c_max"] == cfg.c_max
    assert rows[0]["rho"] == 0.0 and rows[1]["rho"] > 0.3    # second-ranked true tokens: a chain never finds them
    assert rows[5]["rho_j"][2] > 0.3                         # three levels read from the wider table: depth 3 accepted
    for row in rows:
        beaten = any(o["rho"] >= row["rho"] and o["S_calls"] >= row["S_calls"]
                     and (o["rho"], o["S_calls"]) != (row["rho"], row["S_calls"]) for o in rows)
        assert row["frontier"] == (not beaten)
    assert not rows[0]["frontier"] and any(r["frontier"] for r in rows)
    for row in rows:                                         # the printed table: one cell per column of the header
        assert table_line(row).count(" | ") == TABLE_HEADER.count(" | ") == 9
    assert table_line(rows[6]).endswith("| 3 [3, 3, 2] [1.0, 1.0, 1.0] [0.5, 0.3, 0.2] 14")
    assert len(load_sequences(MemoryCache(setup[2]), heads, [1], "cpu", limit=1)) == 1


def test_calibrators_fitted_from_a_log_drive_the_gate(setup):
    heads = setup[3]["mixed"]
    rounds, _, _ = check_against_decoder(setup, heads, PolicyConfig(3, [2, 2, 2]))      # no gate: unbiased samples
    assert all(len(r["q"]) == r["gamma"] for r in rounds) and sum(r["gamma"] == 3 for r in rounds) > len(rounds) / 2
    calibrators = fit_calibrators(rounds, 3, min_count=4)
    assert len(calibrators) == 3 and calibrators == json.loads(json.dumps(calibrators))
    for cal in calibrators:
        assert np.all(np.diff(cal["x"]) > 0) and np.all(np.diff(cal["y"]) > 0)
        assert 0.0 <= cal["y"][0] and cal["y"][-1] <= 1.0
    # thresholds in the middle of each calibrator's range: some rounds must stop at every depth
    middle = [(cal["y"][0] + cal["y"][-1]) / 2 for cal in calibrators]
    gated = PolicyConfig(3, [2, 2, 2], min_accept=middle, calibrator=calibrators)
    gated_rounds, _, _ = check_against_decoder(setup, heads, gated)
    assert any(r["gamma"] == 0 for r in gated_rounds) and any(r["gamma"] > 0 for r in gated_rounds)
    for r in gated_rounds:                                   # the gate thresholds the calibrated a_j of every depth
        for depth, a in enumerate(r["q"], start=1):
            cal = calibrators[depth - 1]
            assert np.interp(a, cal["x"], cal["y"]) >= middle[depth - 1] - 1e-4


def test_float16_cache_directory(setup, tmp_path):
    """The simulator on a cache directory in the layout of p2/medusa/data.py (float16 rows)."""
    model, prompt_list, sequences, heads = setup
    hidden = torch.cat([h for _, h in sequences]).numpy().astype(np.float16)
    hidden.tofile(tmp_path / "hidden.f16")
    np.save(tmp_path / "tokens.npy", np.concatenate([t for t, _ in sequences]).astype(np.int32))
    np.save(tmp_path / "offsets.npy", np.cumsum([0] + [len(t) for t, _ in sequences], dtype=np.int64))
    (tmp_path / "meta.json").write_text(json.dumps(dict(n_seqs=2, N_total=len(hidden), d=hidden.shape[1])))
    cfg = POLICIES["adaptive"]
    cached = load_sequences(open_cache(str(tmp_path)), heads["mixed"], cfg.c_max, "cpu")
    for prompt, (tokens, table), (G, _) in zip(prompt_list, cached, sequences):
        assert tokens == G
        real = speculative_decode(model, heads["mixed"], prompt, N, cfg, ())[1]
        # scripted heads only use the hidden state to find their position, so float16 rounding cannot change them
        assert compare_logs(simulate(tokens, table, cfg, (), N)[0], real) == dict(
            rounds=len(real), identical=len(real), fraction=1.0)


def test_compare_logs_matches_rounds_by_position():
    def r(gamma, k):
        return dict(gamma=gamma, K=k, nodes=gamma, leaves=1, per_depth=[1] * gamma, q=[0.5] * gamma, ended_early=False)
    real = [r(2, 2), r(2, 0), r(2, 1), r(2, 2), r(1, 1)]     # base tokens at positions 0, 3, 4, 6, 9
    assert compare_logs(real, real) == dict(rounds=5, identical=5, fraction=1.0)
    # the simulation accepts one token more in the second round: its rounds start at 0, 3, 5, 6, 9
    simulated = [r(2, 2), r(2, 1), r(2, 0), r(2, 2), r(1, 1)]
    assert compare_logs(simulated, real) == dict(rounds=5, identical=3, fraction=0.6)
    noisy = [dict(x, q=[0.123]) for x in real]               # q is not compared
    assert compare_logs(noisy, real)["fraction"] == 1.0 and compare_logs([], [])["fraction"] == 0.0
    # one more round in the simulation (positions 0, 2, 3, 6, 9): its rounds at positions 3, 6 and 9 are the real
    # ones, although only one round has the same index in both logs
    shifted = [r(2, 1), r(1, 0), r(2, 2), r(2, 2), r(1, 1)]
    real = [r(2, 2), r(2, 2), r(2, 2), r(1, 1)]              # positions 0, 3, 6, 9
    assert compare_logs(shifted, real) == dict(rounds=4, identical=3, fraction=0.75)


def test_calibration_samples_are_taken_per_depth():
    rounds = [dict(gamma=1, K=0, q=[0.1]),           # depth 1 proposed with a_1 = 0.1 and rejected
              dict(gamma=2, K=1, q=[0.9, 0.3]),      # depth 1 accepted (a_1 = 0.9), depth 2 (a_2 = 0.3) not
              dict(gamma=2, K=2, q=[0.9, 0.7]),      # both accepted
              dict(gamma=1, K=1, q=[0.5])]           # depth 1 accepted; depth 2 was not proposed: no sample for it
    depth1, depth2, depth3 = fit_calibrators(rounds, 3, min_count=1)
    assert depth1["x"] == pytest.approx([0.1, 2.3 / 3]) and depth1["y"] == [0.0, 1.0]     # (0.5, 0.9, 0.9) pooled
    assert depth2 == {"x": [0.3, 0.7], "y": [0.0, 1.0]}
    assert depth3 == {"x": [0.0, 1.0], "y": [0.0, 1.0]}      # never proposed: identity


def test_policies_from_a_grid_or_from_a_list(tmp_path):
    (tmp_path / "cal.json").write_text(json.dumps([{"x": [0.0, 1.0], "y": [0.0, 1.0]}] * 2))
    (tmp_path / "grid.yaml").write_text(
        "max_depth: [2]\nc_max: [[1, 1], [3, 2]]\nmin_accept: [[0, 0], [0.5, 0.5], [0.7, 0.7]]\n"
        f"calibrator: [null, {tmp_path / 'cal.json'}]\n")
    configs = grid_configs(str(tmp_path / "grid.yaml"))      # a mapping: every combination of the alternatives
    assert len(configs) == 2 * 3 * 2
    assert {tuple(c.c_max) for c in configs} == {(1, 1), (3, 2)} and all(c.max_depth == 2 for c in configs)
    assert sum(c.calibrator is not None for c in configs) == 6 and configs[1].calibrator[0]["y"] == [0.0, 1.0]
    (tmp_path / "list.yaml").write_text(                     # a list: exactly these policies, in this order
        "- {max_depth: 3, c_max: [3, 2, 2], min_accept: [0.9, 0.9, 0.9]}\n"
        "- {max_depth: 3, c_max: [3, 2, 2], min_accept: [0.99, 0.99, 0.99], node_budget: 8}\n"
        "- {max_depth: 2, c_max: [1, 1]}\n")
    configs = grid_configs(str(tmp_path / "list.yaml"))
    assert [(c.max_depth, c.c_max, c.min_accept, c.node_budget) for c in configs] == [
        (3, [3, 2, 2], [0.9, 0.9, 0.9], 64), (3, [3, 2, 2], [0.99, 0.99, 0.99], 8), (2, [1, 1], [0.0, 0.0], 64)]

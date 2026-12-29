"""Offline simulator against the real decoder on a tiny backbone: with the same heads and the same policy the
simulator must return the decoder's round log without running the backbone."""
import gzip
import json
import sys

import numpy as np
import pytest
import torch

from decoding_helpers import (POLICIES, QUESTIONS, SAMPLED, ScriptedHeads, ar_decode, greedy_ar, prompts,
                              random_heads, sometimes, tiny_backbone)
from grpo_medusa.common.constants import REPO_ROOT
from grpo_medusa.common.rule import GREEDY
from grpo_medusa.common.modelio import load_tokenizer, weights_fingerprint
from grpo_medusa.medusa import simulate as simulate_module
from grpo_medusa.medusa.data import build_cache, open_cache
from grpo_medusa.medusa.decode import head_candidates, speculative_decode
from grpo_medusa.medusa.heads import save_heads
from grpo_medusa.medusa.metrics import summarize_rounds
from grpo_medusa.medusa.policy import PolicyConfig
from grpo_medusa.medusa.simulate import (TABLE_HEADER, compare_logs, fit_calibrators, grid_configs, load_sequences,
                                require_training_pool, simulate, sweep, sweep_cache, table_line)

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


def check_against_decoder(setup, heads, cfg, max_new=N, stop_ids=(), rule=GREEDY):
    """Runs the decoder and the simulator on both problems; returns the decoder's rounds, calls and tokens."""
    model, prompt_list, sequences, _ = setup
    all_rounds, all_calls, all_tokens = [], 0, 0
    for prompt, (G, H) in zip(prompt_list, sequences):
        tokens, rounds, calls = speculative_decode(model, heads, prompt, max_new, cfg, stop_ids, rule)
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


@pytest.mark.parametrize("policy", ["chain3", "wide", "adaptive", "gated_tree"])
def test_simulator_returns_the_decoder_log_under_a_sampled_rule(setup, policy):
    """The simulator only needs the AR tokens of the rule and their hidden states: with the sampled sequences it
    predicts the rounds of the decoder that verifies against the sampled rule."""
    model, prompt_list, greedy_sequences, _ = setup
    sequences = [ar_decode(model, p, N, rule=SAMPLED) for p in prompt_list]
    assert all(s[0] != g[0] for s, g in zip(sequences, greedy_sequences))
    tokens, hidden = [t for seq, _ in sequences for t in seq], torch.cat([h for _, h in sequences])
    for heads in (ScriptedHeads(tokens, hidden, n_heads=3, right=sometimes()), setup[3]["random_hydra"]):
        for max_new in (N, 7):
            check_against_decoder((model, prompt_list, sequences, None), heads, POLICIES[policy], max_new, rule=SAMPLED)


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


def test_sweep_over_a_cache_builds_one_table_per_tree_shape(setup, monkeypatch):
    heads = setup[3]["mixed_rank2"]
    configs = [POLICIES["wide"], POLICIES["chain2"], POLICIES["gated_tree"],
               PolicyConfig(2, [3, 3], min_accept=[0.3, 0.3]), POLICIES["adaptive"],
               PolicyConfig(2, [16, 16], node_budget=40)]
    widths = []

    def recording(cache, heads, c_max, *args):
        widths.append(c_max)
        return load_sequences(cache, heads, c_max, *args)

    monkeypatch.setattr(simulate_module, "load_sequences", recording)
    rows, logs = sweep_cache(MemoryCache(setup[2]), heads, configs, (), N, "cpu")
    assert widths == [[3, 3], [1, 1], [3, 3, 2], [3, 2, 2], [16, 16]]        # each shape once, never a mixed table
    for cfg, row in zip(configs, rows):                      # rows in the order of the policies, equal to the decoder
        rounds, calls, t = check_against_decoder(setup, heads, cfg)
        expected = summarize_rounds(rounds, t, t, calls, t, cfg.max_depth)
        assert {k: row[k] for k in expected} == expected and row["policy"]["c_max"] == cfg.c_max
    for row in rows:                                         # the frontier is marked over all shapes together
        beaten = any(o["rho"] >= row["rho"] and o["S_calls"] >= row["S_calls"]
                     and (o["rho"], o["S_calls"]) != (row["rho"], row["S_calls"]) for o in rows)
        assert row["frontier"] == (not beaten)
    first = [simulate(tokens, table, configs[0], (), N)[0] for tokens, table in
             load_sequences(MemoryCache(setup[2]), heads, [3, 3], "cpu")]
    assert logs == first and 38 < rows[5]["mean_nodes_per_round"] <= 40      # the wide tree fills its budget of 40


def test_calibrators_are_fitted_on_training_pool_caches_only(monkeypatch):
    pool = dict(train=[dict(id="gsm8k-train-0001")], medusa=[dict(id="gsm8k-train-0002"), dict(id="gsm8k-train-0003")])
    monkeypatch.setattr(simulate_module, "get_problems", lambda subset: pool[subset])
    require_training_pool(dict(subsets=["medusa"], ids=["gsm8k-train-0002", "gsm8k-train-0003", "gsm8k-train-0002"]))
    require_training_pool(dict(subsets=["train", "medusa"], ids=["gsm8k-train-0001"]))
    with pytest.raises(SystemExit, match="held-out"):        # a validation cache
        require_training_pool(dict(subsets=["val"], ids=["gsm8k-train-0002"]))
    with pytest.raises(SystemExit, match="held-out"):        # a mixed cache
        require_training_pool(dict(subsets=["medusa", "val"], ids=["gsm8k-train-0002"]))
    with pytest.raises(SystemExit, match="held-out"):        # an old cache: one of its problems left the training pool
        require_training_pool(dict(subsets=["medusa"], ids=["gsm8k-train-0002", "gsm8k-train-0777"]))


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
    """The simulator on a cache directory in the layout of grpo_medusa/medusa/data.py (float16 rows)."""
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


def test_the_example_policy_file_loads():
    configs = grid_configs(str(REPO_ROOT / "configs" / "ablations" / "policy_grid.yaml"))
    assert configs[0].min_accept == [0.0, 0.0, 0.0]          # the first policy has no gate (calibrator fit)
    shapes = {(tuple(c.c_max[:c.max_depth]), c.node_budget, c.min_accept[0]) for c in configs}
    assert {((16, 7), 64, 0.0), ((16, 7), 64, 0.9), ((16, 16), 128, 0.0), ((16, 16), 128, 0.9)} <= shapes
    assert {((1, 1), 64, 0.0), ((1, 1, 1), 64, 0.999), ((3, 2, 2), 64, 0.9)} <= shapes and len(configs) == 20


def test_the_submitted_policy_files_load():
    """configs/policy.yaml (the submitted gated chain) and the final sweep it was selected from."""
    from grpo_medusa.medusa.policy import load_policy
    submitted = load_policy(str(REPO_ROOT / "configs" / "policy.yaml"))
    assert (submitted.max_depth, submitted.c_max, submitted.min_accept) == (3, [1, 1, 1], [0.9995] * 3)
    sweep = grid_configs(str(REPO_ROOT / "configs" / "policy_sweep.yaml"))
    assert any((c.max_depth, c.c_max, c.min_accept) == (3, [1, 1, 1], [0.9995] * 3) for c in sweep)


@pytest.fixture
def command(setup, tmp_path, monkeypatch):
    """Everything `python -m grpo_medusa.medusa.simulate` needs, on the tiny model: caches written by grpo_medusa.medusa.data (one of
    training-pool problems, one of validation problems), a heads folder as written by grpo_medusa.medusa.train, a policy file.
    Returns a function that runs the command with extra arguments."""
    model, _, sequences, _ = setup
    problems = [dict(id=f"toy-{i}", question=q) for i, q in enumerate(QUESTIONS[:2])]
    for subset in ("medusa", "val"):
        build_cache(model, load_tokenizer(), problems, str(tmp_path / subset), thinking=True, max_new=N,
                    subsets=[subset], model_name="tiny",
                    generate=lambda model, prompts, max_new, **k: ([G for G, _ in sequences], [False, False], {}))
    heads_dir = tmp_path / "heads"
    save_heads(random_heads(model, "hydra"), str(heads_dir))
    record = dict(caches=[dict(fingerprint=weights_fingerprint(model))])
    (heads_dir / "train_metrics.json").write_text(json.dumps(record))
    (tmp_path / "policies.yaml").write_text("- {max_depth: 2, c_max: [2, 2]}\n"
                                            "- {max_depth: 2, c_max: [1, 1], min_accept: [0.0, 2.0]}\n"
                                            "- {max_depth: 3, c_max: [3, 2, 2], min_accept: [0.5, 0.3, 0.2]}\n")
    monkeypatch.setattr(simulate_module, "load_model", lambda path, dtype, device: model)
    monkeypatch.setattr(simulate_module, "get_problems", lambda subset: problems)        # "our training pool"

    def call(*extra, cache="medusa"):
        monkeypatch.setattr(sys, "argv", ["simulate", "--cache", str(tmp_path / cache), "--heads", str(heads_dir),
                                          "--model", "tiny", "--policies", str(tmp_path / "policies.yaml"), "--out",
                                          str(tmp_path / "sweep.json"), *extra])
        simulate_module.main()
    return call


def test_command_end_to_end(command, setup, tmp_path, capsys):
    model, prompt_list, _, _ = setup
    command("--fit-calibrator", str(tmp_path / "cal.json"))
    out = capsys.readouterr().out.splitlines()
    table = json.loads((tmp_path / "sweep.json").read_text())
    assert table["n_sequences"] == 2 and len(table["rows"]) == 3
    for row in table["rows"]:
        assert {"rho", "rho_j", "S_calls", "S_calls_per_branch", "rho_fixed_depth", "fraction_using_depth",
                "mean_nodes_per_round", "rounds_by_gamma", "frontier", "policy"} <= set(row)
    assert out.count(TABLE_HEADER) == 1 and sum(line.count(" | ") == 9 for line in out) == 4
    # the second policy never lets head 2 through: the warning follows its line of the table
    gated = next(i for i, line in enumerate(out) if line.endswith("2 [1, 1] [1.0, 1.0] [0.0, 2.0] 64"))
    assert out[gated + 1].strip() == ("WARNING: head 2 never participated: the assignment requires both required "
                                      "heads to participate") and sum("WARNING" in line for line in out) == 1
    calibrators = json.loads((tmp_path / "cal.json").read_text())            # fitted on the first policy (2 depths)
    assert len(calibrators) == 2 and all(set(c) == {"x", "y"} for c in calibrators)

    # the decoder's round log of the first policy, compared with the simulation of the same policy
    heads = simulate_module.load_heads(str(tmp_path / "heads"), model)
    with gzip.open(tmp_path / "rounds.jsonl.gz", "wt") as f:
        for i, prompt in enumerate(prompt_list):
            rounds = speculative_decode(model, heads, prompt, N, PolicyConfig(2, [2, 2]), ())[1]
            f.write(json.dumps(dict(id=f"toy-{i}", rounds=rounds)) + "\n")
    command("--compare-with", str(tmp_path / "rounds.jsonl.gz"), "--limit", "2")
    assert "rounds identical" in capsys.readouterr().out.splitlines()[-1]


def test_command_fits_nothing_on_held_out_sequences(command, tmp_path, monkeypatch):
    monkeypatch.setattr(simulate_module, "load_model", lambda *a: pytest.fail("the model was loaded"))
    with pytest.raises(SystemExit, match="held-out"):
        command("--fit-calibrator", str(tmp_path / "cal.json"), cache="val")
    assert not (tmp_path / "cal.json").exists() and not (tmp_path / "sweep.json").exists()
    with pytest.raises(SystemExit) as error:                 # 0 used to mean "all sequences"
        command("--limit", "0")
    assert error.value.code == 2
    (tmp_path / "policies.yaml").write_text("- {max_depth: 2, c_max: [1, 1], min_accept: [0.5, 0.5]}\n")
    with pytest.raises(SystemExit) as error:                 # samples of a gated policy would be biased
        command("--fit-calibrator", str(tmp_path / "cal.json"))
    assert error.value.code == 2 and not (tmp_path / "cal.json").exists()


def test_command_sweeps_a_validation_cache_and_checks_the_heads(command, tmp_path, capsys):
    command(cache="val")                                     # choosing thresholds on validation stays possible
    assert len(json.loads((tmp_path / "sweep.json").read_text())["rows"]) == 3
    (tmp_path / "heads" / "train_metrics.json").write_text(json.dumps(dict(caches=[dict(fingerprint="other")])))
    with pytest.raises(SystemExit, match="trained on another backbone"):
        command()

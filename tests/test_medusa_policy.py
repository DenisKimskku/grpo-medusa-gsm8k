"""Candidate policy: tree construction rules, the round-level gate, the verification walk and the calibrator
(no model needed)."""
import json

import numpy as np
import pytest

from grpo_medusa.medusa.metrics import round_record
from grpo_medusa.medusa.policy import PolicyConfig, accepted_path, build_tree, fit_calibrator, load_policy

BASE = 10
# Head 1: one row (the only path is the base token). Head 2: one row per depth-1 candidate, i.e. row r belongs to
# the r-th candidate of head 1 (11 -> row 0, 12 -> row 1, 13 -> row 2).
CANDS = [([[11, 12, 13]], [[0.5, 0.3, 0.1]]),
         ([[21, 22], [23, 24], [25, 26]], [[0.6, 0.2], [0.9, 0.05], [0.3, 0.3]])]
# path probabilities: 11: .5, 12: .3, 13: .1 | 21: .30, 22: .10 | 23: .27, 24: .015 | 25: .03, 26: .03
# a_1 = .5 + .3 + .1 = 0.9 and a_2 = 0.745 for the full tree; for the chain a_1 = 0.5 and a_2 = 0.5 * 0.6 = 0.3
THREE_LEVELS = [([[11, 12]], [[0.6, 0.4]]),
                ([[21, 22, 23], [24, 25, 26]], [[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]]),
                ([[31], [32], [33], [34], [35], [36]], [[0.9]] * 6)]


def tree_of(depth_cap=99, stop_ids=(), **fields):
    return build_tree(BASE, CANDS, PolicyConfig(**fields), depth_cap, stop_ids)


def test_chain_is_one_candidate_per_head():
    tree = tree_of(max_depth=2, c_max=[1, 1])
    assert (tree.tokens, tree.parent, tree.depth) == ([BASE, 11, 21], [-1, 0, 1], [0, 1, 2])
    assert tree.q == pytest.approx([0.5, 0.5 * 0.6])         # a_j of a chain: product of the top-1 probabilities


def test_fixed_width_tree_lists_parents_before_children():
    tree = tree_of(max_depth=2, c_max=[3, 2])
    assert tree.tokens == [BASE, 11, 12, 13, 21, 22, 23, 24, 25, 26]
    assert tree.parent == [-1, 0, 0, 0, 1, 1, 2, 2, 3, 3]
    assert tree.depth == [0, 1, 1, 1, 2, 2, 2, 2, 2, 2]
    assert tree.q == pytest.approx([0.9, 0.5 * 0.8 + 0.3 * 0.95 + 0.1 * 0.6])      # path probability covered per depth


def test_policy_narrower_than_the_candidate_table():
    # the table is 3 wide at depth 1; a policy that keeps 2 must still read the head-2 row of candidate 12 (row 1)
    tree = tree_of(max_depth=2, c_max=[2, 1])
    assert (tree.tokens, tree.parent) == ([BASE, 11, 12, 21, 23], [-1, 0, 0, 1, 2])


def test_three_levels_with_a_table_wider_than_the_policy():
    # head 2's rows are 3 wide and the policy keeps 2 children per node: the children of the r-th child of row s are
    # still found in row s * 3 + r of head 3 (the width of the table), i.e. in rows 0, 1, 3, 4
    tree = build_tree(BASE, THREE_LEVELS, PolicyConfig(max_depth=3, c_max=[2, 2, 1]), 99, ())
    assert tree.tokens == [BASE, 11, 12, 21, 22, 24, 25, 31, 32, 34, 35]
    assert tree.parent == [-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6] and tree.depth == [0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    assert tree.q == pytest.approx([1.0, 0.8, 0.72])         # 0.6 + 0.4 | (0.6 + 0.4) * (0.5 + 0.3) | 0.8 * 0.9


def test_max_depth_limits_the_heads_used():
    assert tree_of(max_depth=1, c_max=[3]).tokens == [BASE, 11, 12, 13]


def test_mass_rule_stops_adding_children():
    assert tree_of(max_depth=1, c_max=[3], mass=[0.7]).tokens == [BASE, 11, 12]        # 0.5 < 0.7 <= 0.5 + 0.3
    assert tree_of(max_depth=1, c_max=[3], mass=[0.5]).tokens == [BASE, 11]            # the first one is enough
    assert tree_of(max_depth=1, c_max=[2], mass=[0.99]).tokens == [BASE, 11, 12]       # c_max wins
    tree = tree_of(max_depth=2, c_max=[1, 2], mass=[1.0, 0.6])
    assert tree.tokens == [BASE, 11, 21]                                               # head 2: 0.6 reaches the mass
    # a head that puts all its probability on two tokens: mass 1.0 still means c_max children (a sum that reaches
    # 1.0 early must not end the list, or rounding in the last bit would decide how many nodes a round has)
    certain = [([[11, 12, 13, 14]], [[0.75, 0.25, 0.0, 0.0]])]
    assert build_tree(BASE, certain, PolicyConfig(1, [4]), 99, ()).tokens == [BASE, 11, 12, 13, 14]
    assert build_tree(BASE, certain, PolicyConfig(1, [4], mass=[0.999]), 99, ()).tokens == [BASE, 11, 12]


def test_gate_decides_once_per_round_and_depth():
    # full tree: a_2 = 0.745. The whole depth is proposed or not, whatever the single nodes look like
    tree = tree_of(max_depth=2, c_max=[3, 2], min_accept=[0.0, 0.7])
    assert len(tree.tokens) == 10 and tree.parent[8:] == [3, 3]       # also below 13, whose children cover only 0.6
    tree = tree_of(max_depth=2, c_max=[3, 2], min_accept=[0.0, 0.8])
    assert tree.tokens == [BASE, 11, 12, 13] and tree.q == pytest.approx([0.9])
    # chain: depth 2 needs 0.5 * 0.6 = 0.3, although head 2 alone gives its candidate 0.6
    assert tree_of(max_depth=2, c_max=[1, 1], min_accept=[0.4, 0.4]).tokens == [BASE, 11]
    assert tree_of(max_depth=2, c_max=[1, 1], min_accept=[0.4, 0.29]).tokens == [BASE, 11, 21]
    assert len(tree_of(max_depth=2, c_max=[3, 2], min_accept=[0.4, 0.4]).tokens) == 10      # the wider tree passes
    # depth 1 refused: nothing is proposed in this round, whatever the threshold of depth 2
    tree = tree_of(max_depth=2, c_max=[3, 2], min_accept=[0.95, 0.0])
    assert (tree.tokens, tree.parent, tree.depth, tree.q) == ([BASE], [-1], [0], [])
    assert round_record(tree, [0]) == dict(gamma=0, K=0, nodes=0, leaves=1, per_depth=[], q=[], ended_early=False)
    # three levels: a_2 = 0.8 is refused, so depth 3 is not proposed either although its threshold is 0
    tree = build_tree(BASE, THREE_LEVELS, PolicyConfig(max_depth=3, c_max=[2, 2, 1], min_accept=[0, 0.9, 0]), 99, ())
    assert tree.tokens == [BASE, 11, 12] and tree.q == pytest.approx([1.0])


def test_gate_uses_the_calibrated_probability():
    halve = {"x": [0.0, 1.0], "y": [0.0, 0.5]}                                         # estimate = a / 2
    same = {"x": [0.0, 1.0], "y": [0.0, 1.0]}
    assert len(tree_of(max_depth=1, c_max=[3], min_accept=[0.5]).tokens) == 4          # raw a_1 = 0.9 passes 0.5
    assert len(tree_of(max_depth=1, c_max=[3], min_accept=[0.5], calibrator=[halve]).tokens) == 1    # 0.45 does not
    assert len(tree_of(max_depth=1, c_max=[3], min_accept=[0.4], calibrator=[halve]).tokens) == 4
    # one calibrator per depth: a_2 = 0.745 is halved, a_1 is not
    assert len(tree_of(max_depth=2, c_max=[3, 2], min_accept=[0.8, 0.4], calibrator=[same, halve]).tokens) == 4
    assert len(tree_of(max_depth=2, c_max=[3, 2], min_accept=[0.8, 0.3], calibrator=[same, halve]).tokens) == 10
    tree = tree_of(max_depth=2, c_max=[3, 2], min_accept=[0.8, 0.3], calibrator=[same, halve])
    assert tree.q == pytest.approx([0.9, 0.745])             # the log keeps the raw values


def test_node_budget_fills_the_depths_in_order():
    tree = tree_of(max_depth=2, c_max=[3, 2], node_budget=4)             # depth 1 takes 3, one node is left
    assert (tree.tokens, tree.parent) == ([BASE, 11, 12, 13, 21], [-1, 0, 0, 0, 1])
    assert tree.q == pytest.approx([0.9, 0.30])                          # a_2 of the candidates that are kept
    tree = tree_of(max_depth=2, c_max=[3, 2], node_budget=6)             # best three of depth 2: 21, 23, 22
    assert (tree.tokens, tree.parent) == ([BASE, 11, 12, 13, 21, 22, 23], [-1, 0, 0, 0, 1, 1, 2])   # in proposal order
    assert tree_of(max_depth=2, c_max=[3, 2], node_budget=7).tokens[4:] == [21, 22, 23, 25]    # tie 25 / 26: the first
    tree = tree_of(max_depth=2, c_max=[3, 2], node_budget=2)             # depth 1 does not fit: its best two
    assert tree.tokens == [BASE, 11, 12] and tree.q == pytest.approx([0.8])
    assert tree_of(max_depth=2, c_max=[3, 2], node_budget=1).tokens == [BASE, 11]


def test_node_budget_is_applied_before_the_gate():
    # with every candidate a_2 = 0.745 passes 0.5; the single candidate that fits into the budget has a_2 = 0.30
    assert len(tree_of(max_depth=2, c_max=[3, 2], min_accept=[0.0, 0.5]).tokens) == 10
    tree = tree_of(max_depth=2, c_max=[3, 2], min_accept=[0.0, 0.5], node_budget=4)
    assert tree.tokens == [BASE, 11, 12, 13] and tree.q == pytest.approx([0.9])
    assert len(tree_of(max_depth=2, c_max=[3, 2], min_accept=[0.0, 0.3], node_budget=4).tokens) == 5


def test_nothing_is_proposed_below_a_stop_token():
    tree = tree_of(stop_ids={12}, max_depth=2, c_max=[3, 2])
    assert tree.tokens == [BASE, 11, 12, 13, 21, 22, 25, 26] and tree.parent[4:] == [1, 1, 3, 3]
    assert tree.q == pytest.approx([0.9, 0.5 * 0.8 + 0.1 * 0.6])         # a branch that ends cannot reach depth 2
    # accepting the stop token 12 ends the branch at depth 1 while other branches are 2 deep
    assert round_record(tree, [0, 2]) == dict(gamma=2, K=1, nodes=7, leaves=5, per_depth=[3, 4], q=[0.9, 0.46],
                                              ended_early=True)
    tree = tree_of(stop_ids={11}, max_depth=2, c_max=[1, 1])             # the only candidate is a stop token
    assert tree.tokens == [BASE, 11] and tree.q == pytest.approx([0.5])


def test_remaining_token_budget_caps_the_depth():
    assert tree_of(depth_cap=1, max_depth=2, c_max=[1, 1]).tokens == [BASE, 11]
    assert tree_of(depth_cap=0, max_depth=2, c_max=[1, 1]).tokens == [BASE]


def test_accepted_path_follows_the_backbone_tokens():
    tree = tree_of(max_depth=2, c_max=[3, 2])                # nodes: 0 | 11 12 13 | 21 22 | 23 24 | 25 26
    after = {0: 12, 2: 24, 7: 99}                            # backbone: 12 after the base token, 24 after 12
    assert accepted_path(tree, after.get) == [0, 2, 7]
    assert accepted_path(tree, {0: 12, 2: 21}.get) == [0, 2]     # 21 is proposed, but below 11, not below 12
    assert accepted_path(tree, {0: 99}.get) == [0]               # rejection round
    record = round_record(tree, [0, 2, 7])
    assert record == dict(gamma=2, K=2, nodes=9, leaves=6, per_depth=[3, 6], q=[0.9, 0.745], ended_early=False)
    rejected = round_record(tree, [0])                       # q does not depend on what was accepted
    assert (rejected["K"], rejected["q"], rejected["ended_early"]) == (0, [0.9, 0.745], False)


def test_calibrator_is_monotone_and_close_to_the_true_frequency():
    rng = np.random.default_rng(0)
    a = rng.uniform(size=20000)
    hit = rng.uniform(size=20000) < a ** 2                   # over-confident heads: true acceptance is a^2
    cal = fit_calibrator(a, hit)                             # 20 bins of 1000 samples
    assert cal == json.loads(json.dumps(cal))                # plain lists: JSON-serialisable
    assert np.all(np.diff(cal["x"]) > 0) and np.all(np.diff(cal["y"]) > 0)
    grid = np.linspace(0.05, 0.95, 10)
    assert np.abs(np.interp(grid, cal["x"], cal["y"]) - grid ** 2).max() < 0.05


def test_calibrator_resolves_thresholds_close_to_one():
    """Toy rounds in the region where the thresholds are chosen: 1 - a is log-uniform over [1e-4, 1] (a quarter of
    the rounds in each of [0, .9), [.9, .99), [.99, .999), [.999, .9999)) and the heads are over-confident: a round
    with a_j = a accepts depth j with probability 1 - 2 (1 - a). The fitted table is printed (pytest -s)."""
    def truth(a):
        return np.clip(1 - 2 * (1 - a), 0, 1)

    rng = np.random.default_rng(0)
    a = 1 - 10 ** rng.uniform(-4, 0, size=400_000)
    cal = fit_calibrator(a, rng.uniform(size=len(a)) < truth(a))         # 400 bins of 1000 samples before pooling
    x, y = np.array(cal["x"]), np.array(cal["y"])
    assert np.all(np.diff(x) > 0) and np.all(np.diff(y) > 0)
    at = np.array([0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995])
    estimate = np.interp(at, x, y)
    print(f"\ncalibrator with {len(x)} points; points with x in [0, .9): {(x < .9).sum()}, [.9, .99): "
          f"{((x >= .9) & (x < .99)).sum()}, [.99, .999): {((x >= .99) & (x < .999)).sum()}, "
          f"[.999, 1): {(x >= .999).sum()}")
    for row in zip(at, estimate, truth(at)):
        print("a = %.4f   estimated acceptance %.4f   true %.4f" % row)
    print("points above 0.99: " + "  ".join(f"{u:.5f}->{v:.4f}" for u, v in zip(x, y) if u >= 0.99))
    assert np.all(np.abs(estimate - truth(at)) < [0.03, 0.03, 0.02, 0.01, 0.006, 0.004, 0.003, 0.002, 0.0015, 0.001])
    assert ((x >= 0.9) & (x < 0.99)).sum() >= 5 and ((x >= 0.99) & (x < 0.999)).sum() >= 5 and (x >= 0.999).sum() >= 5

    # When few rounds are that confident (a uniform in [0, 1]: 1% above 0.99), 20 equal-count bins end with one point
    # at 0.975 and say 0.95 for everything above it; bins of 1000 samples still follow the truth up to 0.999.
    a = rng.uniform(size=400_000)
    hit = rng.uniform(size=len(a)) < truth(a)
    fine, coarse = fit_calibrator(a, hit), fit_calibrator(a, hit, min_count=len(a) // 20)
    high = np.array([0.99, 0.995, 0.999])
    assert np.abs(np.interp(high, fine["x"], fine["y"]) - truth(high)).max() < 0.01
    assert np.abs(np.interp(high, coarse["x"], coarse["y"]) - truth(high)).min() > 0.02 and len(coarse["x"]) <= 20


def test_calibrator_pools_violations_and_handles_degenerate_input():
    cal = fit_calibrator([0.1, 0.2, 0.3, 0.4], [1, 0, 1, 1], min_count=1)   # 1, 0 violates monotonicity -> pooled
    assert cal["x"] == pytest.approx([0.15, 0.35]) and cal["y"] == pytest.approx([0.5, 1.0])
    cal = fit_calibrator([0.7] * 50, [1] * 25 + [0] * 25, min_count=5)      # one value of a -> one point
    assert cal["x"] == pytest.approx([0.7]) and cal["y"] == pytest.approx([0.5])
    cal = fit_calibrator([0.2, 0.4, 0.6, 0.8], [0, 0, 1, 1])                # fewer samples than min_count: one bin
    assert cal["x"] == pytest.approx([0.5]) and cal["y"] == pytest.approx([0.5])
    assert fit_calibrator([], []) == {"x": [0.0, 1.0], "y": [0.0, 1.0]}     # no sample: the identity


def test_load_policy_reads_yaml_and_calibrator_file(tmp_path):
    (tmp_path / "cal.json").write_text(json.dumps([{"x": [0.0, 1.0], "y": [0.0, 0.5]}]))
    (tmp_path / "policy.yaml").write_text(f"max_depth: 1\nc_max: [3]\nmin_accept: [0.4]\n"
                                          f"calibrator: {tmp_path / 'cal.json'}\n")
    cfg = load_policy(str(tmp_path / "policy.yaml"))
    assert (cfg.max_depth, cfg.c_max, cfg.mass, cfg.min_accept, cfg.node_budget) == (1, [3], [1.0], [0.4], 64)
    assert cfg.calibrator == [{"x": [0.0, 1.0], "y": [0.0, 0.5]}]
    assert PolicyConfig().mass == [1.0, 1.0] and PolicyConfig().min_accept == [0.0, 0.0]

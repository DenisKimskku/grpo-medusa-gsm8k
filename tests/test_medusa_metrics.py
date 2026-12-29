"""Acceptance and call metrics on hand-made round logs (definitions of the assignment, slide "Stage 2 metrics")."""
import pytest

from grpo_medusa.medusa.metrics import participation_warnings, rho, rho_j, s_calls, summarize_rounds

def _round(gamma, k, nodes, leaves, per_depth, q, ended_early=False):
    return dict(gamma=gamma, K=k, nodes=nodes, leaves=leaves, per_depth=per_depth, q=q, ended_early=ended_early)


ROUNDS = [
    _round(2, 2, 2, 1, [1, 1], [0.9, 0.8]),      # chain, everything accepted
    _round(2, 0, 2, 1, [1, 1], [0.4, 0.2]),      # rejection round: counts with K = 0
    _round(2, 1, 6, 4, [2, 4], [0.9, 0.5]),      # tree: K and gamma are depths, not numbers of nodes
    _round(0, 0, 0, 1, [], []),                  # nothing proposed (gate closed)
    _round(1, 1, 3, 3, [3], [0.7]),              # only head 1 used, three candidates
]


def test_rho_is_accepted_depth_over_proposed_depth():
    assert rho(ROUNDS) == pytest.approx(4 / 7)                   # K: 2 + 0 + 1 + 0 + 1, gamma: 2 + 2 + 2 + 0 + 1
    assert rho(ROUNDS[:2]) == pytest.approx(2 / 4)               # the rejection round stays in the denominator
    assert rho(ROUNDS + [ROUNDS[3]] * 10) == pytest.approx(4 / 7)    # rounds without proposal add nothing
    assert rho([ROUNDS[3]]) == 0.0 and rho([]) == 0.0            # nothing proposed at all


def test_rho_j_conditions_on_rounds_that_proposed_depth_j():
    assert rho_j(ROUNDS, 1) == pytest.approx(3 / 4)              # 4 rounds proposed depth >= 1, 3 accepted it
    assert rho_j(ROUNDS, 2) == pytest.approx(1 / 3)              # 3 rounds proposed depth 2, 1 accepted it
    assert rho_j(ROUNDS, 3) == 0.0                               # never proposed


def test_s_calls():
    assert s_calls(n_ar=10, t_ar=10, n_medusa=6, t_medusa=10) == pytest.approx(10 / 6)
    assert s_calls(n_ar=120, t_ar=120, n_medusa=50, t_medusa=100) == pytest.approx(1.0 / 0.5)   # T may differ
    assert s_calls(n_ar=7, t_ar=7, n_medusa=7, t_medusa=7) == 1.0                               # no head ever right


def test_summary_of_a_log():
    # 5 rounds + the prefill = 6 target calls for 10 tokens; AR: 10 calls for 10 tokens
    s = summarize_rounds(ROUNDS, n_ar=10, t_ar=10, n_medusa=6, t_medusa=10, max_depth=2)
    assert s["rho"] == pytest.approx(4 / 7) and s["rho_j"] == pytest.approx([3 / 4, 1 / 3])
    assert (s["accepted"], s["proposed"], s["rounds"]) == (4, 7, 5)
    assert s["rho_fixed_depth"] == pytest.approx(4 / (2 * 5))    # gamma counted as max_depth = 2 in all 5 rounds
    assert s["mean_accepted_per_round"] == pytest.approx(4 / 5)
    assert (s["N_AR"], s["T_AR"], s["N_Medusa"], s["T_Medusa"]) == (10, 10, 6, 10)
    assert s["S_calls"] == pytest.approx(10 / 6)
    assert s["N_Medusa_per_branch"] == 1 + (1 + 1 + 4 + 1 + 3)   # prefill + one call per branch of every tree
    assert s["S_calls_per_branch"] == pytest.approx(10 / 11)
    assert s["mean_nodes_per_round"] == pytest.approx(13 / 5) and s["mean_leaves_per_round"] == pytest.approx(10 / 5)
    assert s["mean_nodes_per_depth"] == pytest.approx([7 / 5, 6 / 5])
    assert s["rounds_by_gamma"] == [1, 1, 3]
    assert s["rounds_using_depth"] == [4, 3] and s["fraction_using_depth"] == pytest.approx([0.8, 0.6])
    assert s["rounds_branch_ended_early"] == 0               # every K < gamma above is a rejection
    # a tree whose accepted depth-1 node has no children (e.g. a stop token) while another branch is 2 deep
    lopsided = [_round(2, 1, 4, 3, [2, 2], [0.9, 0.4], ended_early=True)]
    assert summarize_rounds(lopsided, 3, 3, 2, 3, 2)["rounds_branch_ended_early"] == 1


def test_summary_without_rounds():
    # a problem whose first token is the stop token: one call (the prefill), one token, no round
    s = summarize_rounds([], n_ar=1, t_ar=1, n_medusa=1, t_medusa=1, max_depth=2)
    assert (s["rho"], s["rounds"], s["S_calls"], s["rounds_by_gamma"]) == (0.0, 0, 1.0, [0, 0, 0])


def test_participation_warnings_name_the_heads_that_never_took_part():
    required = ": the assignment requires both required heads to participate"
    assert participation_warnings(summarize_rounds(ROUNDS, 10, 10, 6, 10, 2)) == []       # heads 1 and 2 were used
    # a policy with three heads whose gate never let depth 2 or 3 through
    gated = summarize_rounds([_round(1, 1, 1, 1, [1], [0.9]), _round(0, 0, 0, 1, [], [])], 3, 3, 3, 3, 3)
    assert participation_warnings(gated) == ["WARNING: head 2 never participated" + required,
                                             "WARNING: head 3 never participated although the policy uses it"]
    # a policy that stops at depth 1: head 2 is required all the same
    one_head = summarize_rounds([_round(1, 1, 1, 1, [1], [0.9])], 2, 2, 2, 2, 1)
    assert participation_warnings(one_head) == ["WARNING: head 2 never participated" + required]
    assert participation_warnings(summarize_rounds([], 1, 1, 1, 1, 2)) == [
        "WARNING: head 1 never participated" + required, "WARNING: head 2 never participated" + required]

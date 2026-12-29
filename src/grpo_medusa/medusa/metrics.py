"""Acceptance and call metrics of speculative decoding, computed from round logs.

A round is one verification pass of the backbone (one target call). Its record (round_record) holds
  gamma      maximum depth proposed by the additional heads in this round (0 if nothing was proposed)
  K          accepted additional-head prefix depth: how many proposed tokens were accepted, on the committed branch
  nodes      number of candidate tokens verified in the pass (the whole tree, without the base token)
  leaves     number of root-to-leaf branches of the tree (1 for a chain, and 1 if nothing was proposed)
  per_depth  number of candidate tokens at depth 1, 2, ...
  q          a_j for every proposed depth j = 1..gamma: the probability, estimated from the head probabilities, that
             the round accepts depth j (the quantity the gate of policy.py thresholds; input of policy.fit_calibrator)
  ended_early  the accepted branch stopped at a node that had no candidates below it although the tree is deeper on
             another branch: K < gamma without a rejection on the committed branch
The base token of a round (original next-token head; it is also the bonus / correction token of the previous round)
appears in neither K nor gamma, and a round in which every proposal is rejected stays in the log with K = 0.
"""


def round_record(tree, path: list) -> dict:
    """tree: policy.Tree proposed in the round; path: accepted nodes, base token first (policy.accepted_path)."""
    n, inner, gamma = len(tree.tokens), set(tree.parent), max(tree.depth)       # inner: nodes that have children
    return dict(gamma=gamma, K=len(path) - 1, nodes=n - 1, leaves=sum(i not in inner for i in range(n)),
                per_depth=[tree.depth.count(j) for j in range(1, gamma + 1)], q=[round(a, 6) for a in tree.q],
                ended_early=path[-1] not in inner and len(path) - 1 < gamma)


def rho(rounds: list) -> float:
    """Overall acceptance rate: sum_r K_r / sum_r gamma_r over all rounds (rejection rounds included)."""
    proposed = sum(r["gamma"] for r in rounds)
    return sum(r["K"] for r in rounds) / proposed if proposed else 0.0


def rho_j(rounds: list, j: int) -> float:
    """Position-wise acceptance: among the rounds that proposed depth >= j, the fraction that accepted depth >= j."""
    tried = [r for r in rounds if r["gamma"] >= j]
    return sum(r["K"] >= j for r in tried) / len(tried) if tried else 0.0


def s_calls(n_ar: int, t_ar: int, n_medusa: int, t_medusa: int) -> float:
    """Call speedup (N_AR / T_AR) / (N_Medusa / T_Medusa): target calls per generated token, AR over speculative."""
    return (n_ar / t_ar) / (n_medusa / t_medusa)


def summarize_rounds(rounds: list, n_ar: int, t_ar: int, n_medusa: int, t_medusa: int, max_depth: int) -> dict:
    """Everything the report needs. n_*: target calls, t_*: generated tokens; max_depth: deepest head of the policy."""
    R = max(len(rounds), 1)
    depths = range(1, max_depth + 1)
    accepted = sum(r["K"] for r in rounds)
    # Pessimistic reading of "count all target calls, including branches": every branch of a tree as its own call.
    n_branches = n_medusa - len(rounds) + sum(r["leaves"] for r in rounds)
    return dict(
        rho=rho(rounds), rho_j=[rho_j(rounds, j) for j in depths],
        rho_fixed_depth=accepted / (max_depth * R),     # reading in which gamma_r = max_depth in every round
        accepted=accepted, proposed=sum(r["gamma"] for r in rounds), rounds=len(rounds),
        mean_accepted_per_round=accepted / R,
        N_AR=n_ar, T_AR=t_ar, N_Medusa=n_medusa, T_Medusa=t_medusa, S_calls=s_calls(n_ar, t_ar, n_medusa, t_medusa),
        N_Medusa_per_branch=n_branches, S_calls_per_branch=s_calls(n_ar, t_ar, n_branches, t_medusa),
        mean_nodes_per_round=sum(r["nodes"] for r in rounds) / R,
        mean_leaves_per_round=sum(r["leaves"] for r in rounds) / R,
        # candidates at depth j per round, averaged over ALL rounds (a round that did not propose depth j adds 0)
        mean_nodes_per_depth=[sum(r["per_depth"][j - 1] for r in rounds if r["gamma"] >= j) / R for j in depths],
        rounds_by_gamma=[sum(r["gamma"] == g for r in rounds) for g in range(max_depth + 1)],
        rounds_branch_ended_early=sum(r["ended_early"] for r in rounds),
        # head participation: in how many rounds head j (depth j) was used at all
        rounds_using_depth=[sum(r["gamma"] >= j for r in rounds) for j in depths],
        fraction_using_depth=[sum(r["gamma"] >= j for r in rounds) / R for j in depths])


def participation_warnings(summary: dict) -> list:
    """One warning per head that never took part in a verification round. Heads 1 and 2 are required by the
    assignment ("both required heads must participate in speculative decoding"), also if the policy stops at depth 1;
    a deeper head is reported only if the policy asked for it."""
    used = summary["rounds_using_depth"]
    return [f"WARNING: head {j} never participated" + (": the assignment requires both required heads to participate"
                                                      if j <= 2 else " although the policy uses it")
            for j in range(1, max(len(used), 2) + 1) if j > len(used) or used[j - 1] == 0]

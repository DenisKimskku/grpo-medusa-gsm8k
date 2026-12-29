"""Candidate policy: which future tokens one verification round proposes.

At the hidden state h that produced the base token b = y_{t+1}, additional head j proposes tokens for y_{t+1+j}. The
proposals of a round form a tree below b: the children of b are candidates of head 1, their children are candidates of
head 2 given that path, and so on (candidate trees: Medusa, Cai et al. 2024; heads that depend on the path: Hydra,
Ankner et al. 2024). The verifier then accepts one path of the tree, starting at b.

`build_tree` is a pure function of the heads' top candidates and a PolicyConfig, so the real decoder (decode.py) and
the offline simulator (simulate.py) take the same decisions. A chain (one candidate per head) and a fixed-width tree
are special cases.

The gate makes the proposed depth adaptive (adaptive candidate length is the idea of SpecDec++, Huang et al. 2024;
instead of their trained acceptance predictor we threshold the heads' own probabilities). It decides once per round and
depth, because of how the acceptance rate rho = sum_r K_r / sum_r gamma_r counts. gamma_r is the depth of the deepest
branch of round r, so proposing depth j at all costs 1 in the denominator, once per round; what it gains is the
probability that the committed branch reaches depth j:
    P(K_r >= j) = sum over the nodes i at depth j - 1 of  P(i is accepted) * P(a child of i is accepted | i accepted).
With the head probabilities as estimates this is a_j, the sum of the path probabilities of all candidates at depth j
(path probability = product of the head probabilities along the path; in a chain a_j is the product of the top-1
probabilities). Depth j is proposed only if a_j, mapped through a calibrator if one is given, reaches min_accept[j];
otherwise the tree of this round ends at depth j - 1.
"""
import json
from dataclasses import dataclass

import numpy as np
import yaml


@dataclass
class PolicyConfig:
    """The per-depth lists are indexed by depth - 1 (depth j = head j = token y_{t+1+j}); extra entries are ignored."""
    max_depth: int = 2          # deepest head used (at most the number of trained heads)
    c_max: list = (1, 1)        # most children a node gets at each depth
    mass: list = None           # children are added, most probable first, until they cover this much of the head's
    #                             probability or there are c_max of them; default 1.0 = always c_max children
    min_accept: list = None     # gate: depth j is proposed in a round only if the estimated probability that the
    #                             round accepts depth j reaches this value; default 0.0 = always propose
    node_budget: int = 64       # most candidate nodes per round, base token not counted: the depths are filled in
    #                             order, and a depth that does not fit keeps its most probable paths
    calibrator: list = None     # per depth {"x": [...], "y": [...]} (fit_calibrator), or the name of a JSON file with
    #                             that list; None = use a_j as it is

    def __post_init__(self):
        self.c_max = list(self.c_max)
        self.mass = list(self.mass or [1.0] * self.max_depth)
        self.min_accept = list(self.min_accept or [0.0] * self.max_depth)
        assert all(len(v) >= self.max_depth for v in (self.c_max, self.mass, self.min_accept)), "one entry per depth"
        if isinstance(self.calibrator, str):
            with open(self.calibrator) as f:
                self.calibrator = json.load(f)


def load_policy(path: str) -> PolicyConfig:
    """Reads a YAML file with the PolicyConfig fields."""
    with open(path) as f:
        return PolicyConfig(**yaml.safe_load(f))


@dataclass
class Tree:
    """Flattened candidate tree. Node 0 is the base token; a parent always precedes its children."""
    tokens: list     # token of every node
    parent: list     # index of the parent node, -1 for the base token
    depth: list      # 0 for the base token, j for a candidate of head j
    q: list          # q[j - 1] = a_j, the summed path probability of the candidates at depth j (before calibration)


def accept_estimate(cfg: PolicyConfig, depth: int, a: float) -> float:
    """Estimated probability that the round accepts `depth`, given the path probability a of its candidates there."""
    if cfg.calibrator is None:
        return a
    cal = cfg.calibrator[depth - 1]
    return float(np.interp(a, cal["x"], cal["y"]))       # piecewise linear between the fitted points, flat outside


def build_tree(base: int, cands: list, cfg: PolicyConfig, depth_cap: int, stop_ids) -> Tree:
    """The candidate tree of one round, built depth by depth.

    base: the base token (root). cands[j - 1] = (tokens, probs) of head j: one row per candidate path of j - 1 tokens,
    holding that path's most probable next tokens, best first; entry r of row s continues in row s * width + r of head
    j + 1 (the layout produced by decode.head_candidates). depth_cap: how many tokens may still be emitted after the
    base token, so that nothing is proposed beyond the token limit.
    The node budget cuts a depth BEFORE the gate looks at it: the gate (and a calibrator fitted on the logged a_j) sees
    exactly the candidates that will be verified, and a tree is never deeper than the gate allowed.
    """
    tree = Tree([base], [-1], [0], [])
    p_path, row = [1.0], [0]                    # of every node: path probability; row of its children in the next table
    frontier = [0]                              # nodes of the previous depth
    for j in range(1, min(cfg.max_depth, depth_cap) + 1):
        cand_tokens, cand_probs = cands[j - 1]
        width, level = len(cand_tokens[0]), []  # level: candidates of depth j as (path probability, parent, token, row)
        for i in frontier:
            if tree.tokens[i] in stop_ids:      # generation ends with a stop token: nothing can follow it
                continue
            probs = cand_probs[row[i]][:cfg.c_max[j - 1]]
            mass, n = cfg.mass[j - 1], 1        # children: until they cover `mass` of the head's probability. mass >= 1
            while n < len(probs) and (mass >= 1 or sum(probs[:n]) < mass):     # means all of them: sums of floats
                n += 1                          # can reach 1.0 early, and then last-bit noise would decide the count
            level += [(p_path[i] * probs[r], i, cand_tokens[row[i]][r], row[i] * width + r) for r in range(n)]
        # Node budget: the most probable paths that still fit (sorted() is stable; the kept ones stay in their order).
        room = cfg.node_budget - (len(tree.tokens) - 1)
        best = sorted(range(len(level)), key=lambda k: -level[k][0])[:room]
        level = [level[k] for k in sorted(best)]
        a = sum(p for p, _, _, _ in level)      # a_j: estimated probability that this round accepts depth j
        if not level or accept_estimate(cfg, j, a) < cfg.min_accept[j - 1]:
            break                               # gate: neither depth j nor anything deeper is proposed in this round
        frontier = list(range(len(tree.tokens), len(tree.tokens) + len(level)))
        for p, parent, token, next_row in level:
            tree.tokens.append(token)
            tree.parent.append(parent)
            tree.depth.append(j)
            p_path.append(p)
            row.append(next_row)
        tree.q.append(a)
    return tree


def accepted_path(tree: Tree, next_token) -> list:
    """Verification walk. next_token(i) is the backbone's own greedy token after node i (after the prefix and the path
    to node i); it is only asked for nodes that have children. Starting at the base token, the child that carries this
    token is accepted and the walk continues from it; it stops at a node without such a child. Returns the accepted
    nodes, base token first."""
    path = [0]
    while True:
        children = {tree.tokens[i]: i for i, p in enumerate(tree.parent) if p == path[-1]}     # token -> node
        accepted = children.get(next_token(path[-1])) if children else None
        if accepted is None:
            return path
        path.append(accepted)


def fit_calibrator(a, hit, min_count: int = 1000) -> dict:
    """Monotone map from a raw a_j to the observed frequency of "the round accepted depth j", for accept_estimate.

    a[i]: the a_j of a round of a policy without gate; hit[i]: 1 if that round accepted depth j (K_r >= j). The samples
    are sorted by a and cut into bins of about `min_count` samples, each bin giving a point (mean a, acceptance rate).
    Bins of equal count are narrow where the samples are dense, which for trained heads is the region just below 1
    where the thresholds are chosen; they must not be small, because a frequency of 0.999 can only be told from 0.99
    with thousands of samples. Neighbouring points that are not increasing are pooled into one (pool-adjacent-violators,
    i.e. isotonic regression on the binned points), which leaves an increasing table {"x": [...], "y": [...]}.
    """
    a, hit = np.asarray(a, dtype=float), np.asarray(hit, dtype=float)
    if len(a) == 0:                             # this depth was never proposed: leave a_j as it is
        return {"x": [0.0, 1.0], "y": [0.0, 1.0]}
    points = []                                 # [mean a, acceptance rate, number of samples]
    for idx in np.array_split(np.argsort(a), max(1, len(a) // min_count)):
        points.append([a[idx].mean(), hit[idx].mean(), len(idx)])
        while len(points) > 1 and (points[-2][1] >= points[-1][1] or points[-2][0] >= points[-1][0]):
            x2, y2, n2 = points.pop()
            x1, y1, n1 = points[-1]
            points[-1] = [(x1 * n1 + x2 * n2) / (n1 + n2), (y1 * n1 + y2 * n2) / (n1 + n2), n1 + n2]
    return {"x": [float(p[0]) for p in points], "y": [float(p[1]) for p in points]}

"""Offline simulator: what the speculative decoder does on a problem, without running the backbone.

Verification is an exact match against AR decoding under the decoding rule (greedy, or sampled with fixed random
numbers per problem and position: grpo_medusa.common.rule). So if the AR tokens c_0 .. c_{n-1} of a problem and the hidden
states that produced them are cached (data.py: row j is the state from which the base head predicts c_j), a round
with base token c_j is fully determined: the heads read row j, the policy builds the same tree as in the decoder,
and the backbone's own token after an accepted node at depth d is c_{j+d+1}. After K accepted tokens the bonus token
is c_{j+K+1}, the base token of the next round. Policies can therefore be compared in seconds per policy: the head
candidates are computed once per row and tree shape (head_candidates, batched over rows), then every policy is
replayed in Python.

The cache stores float16 hidden states and the decoder computes them in float32. A simulated log can therefore differ
from the real one where a probability is within rounding distance of a threshold or two candidates are almost tied
(and, for the rest of a problem, if rounding in the decoder's backbone pass ever decides a token differently from the
run that produced the cached tokens); compare_logs measures how often that happens.

Run:  python -m grpo_medusa.medusa.simulate --cache <dir> --heads <dir> --model <dir|base> --grid configs/ablations/policy_grid.yaml
          --out <sweep.json> [--limit N] [--fit-calibrator <calibrator.json>] [--compare-with <decode round log>]
--grid (or --policies) names a YAML file with either a list of policies or, for every PolicyConfig field, a list of
alternatives; the first policy is the one --fit-calibrator and --compare-with refer to. --fit-calibrator accepts
only caches of train / medusa problems (nothing is fitted on held-out sequences) and a first policy without gate.
"""
import argparse
import gzip
import itertools
import json
from dataclasses import asdict

import numpy as np
import torch
import yaml

from grpo_medusa.common.constants import BASE_MODEL
from grpo_medusa.common.data import get_problems
from grpo_medusa.common.modelio import load_model, load_tokenizer, weights_fingerprint
from grpo_medusa.common.prompt import special_ids

from .data import open_cache
from .decode import candidates_at, check_heads_backbone, head_candidates
from .heads import load_heads
from .metrics import participation_warnings, round_record, summarize_rounds
from .policy import PolicyConfig, accepted_path, build_tree, fit_calibrator


def simulate(tokens: list, table: list, cfg: PolicyConfig, stop_ids, max_new: int) -> tuple:
    """(round log, number of target calls) of decode.speculative_decode for one cached sequence.
    tokens: its AR tokens; table: head_candidates on all its hidden rows with the tokens as base tokens."""
    limit = max_new if tokens[-1] in stop_ids else len(tokens)   # no stop token at the end: the cap ended the sequence
    rounds, emitted = [], 1                                       # the prefill emits c_0

    def finished():                                               # same test as in the decoder
        return tokens[emitted - 1] in stop_ids or emitted >= limit

    while not finished():
        j = emitted - 1                                           # row of this round's base token
        tree = build_tree(tokens[j], candidates_at(table, j), cfg, limit - emitted, stop_ids)
        path = accepted_path(tree, lambda i: tokens[j + tree.depth[i] + 1])
        rounds.append(round_record(tree, path))
        emitted += len(path) - 1                                  # accepted tokens
        if not finished():
            emitted += 1                                          # bonus token
    return rounds, 1 + len(rounds)


def load_sequences(cache, heads, c_max: list, device: str, limit: int = None, batch: int = 256) -> list:
    """(tokens, head candidate table of width c_max) for the first `limit` sequences of a hidden-state cache."""
    sequences = []
    for i in range(min(limit or cache.meta["n_seqs"], cache.meta["n_seqs"])):
        hidden, tokens = cache.seq(i)
        base = torch.from_numpy(np.asarray(tokens, dtype=np.int64)).to(device)
        h = torch.from_numpy(np.asarray(hidden, dtype=np.float32)).to(device)
        sequences.append((base.tolist(), head_candidates(heads, h, base, c_max, batch)))
    return sequences


def sweep(sequences: list, configs: list, stop_ids, max_new: int) -> list:
    """One row per policy: its settings and its metrics over all sequences (N_AR = T_AR = number of cached tokens).
    sequences: output of load_sequences with a table at least as wide as every policy's c_max."""
    t = sum(len(tokens) for tokens, _ in sequences)
    rows = []
    for cfg in configs:
        rounds, calls = [], 0
        for tokens, table in sequences:
            log, n = simulate(tokens, table, cfg, stop_ids, max_new)
            rounds += log
            calls += n
        rows.append(dict(policy=asdict(cfg), **summarize_rounds(rounds, t, t, calls, t, cfg.max_depth)))
    return mark_frontier(rows)


def mark_frontier(rows: list) -> list:
    """Sets row["frontier"]: no other row has both a rho and an S_calls at least as high (and one of them higher)."""
    for row in rows:
        row["frontier"] = not any(o["rho"] >= row["rho"] and o["S_calls"] >= row["S_calls"]
                                  and (o["rho"], o["S_calls"]) != (row["rho"], row["S_calls"]) for o in rows)
    return rows


def sweep_cache(cache, heads, configs: list, stop_ids, max_new: int, device: str, limit: int = None) -> tuple:
    """Sweep of policies with any tree shapes over a cache. Returns (one row per policy, in the order of `configs`;
    the round logs of the first policy, one per sequence).
    Every tree shape (c_max up to max_depth) gets its own candidate table. One table for all policies would have to
    be as wide as the widest of them at every depth, and its number of paths is the product of the widths: [16, 16]
    next to [3, 2, 2] would mean 256 evaluations of head 3 per row instead of 6."""
    def shape(cfg):
        return tuple(cfg.c_max[:cfg.max_depth])

    indexed, logs = [], None
    for wanted in dict.fromkeys(shape(cfg) for cfg in configs):          # the shapes, in order of first appearance
        sequences = load_sequences(cache, heads, list(wanted), device, limit)
        members = [i for i, cfg in enumerate(configs) if shape(cfg) == wanted]
        indexed += zip(members, sweep(sequences, [configs[i] for i in members], stop_ids, max_new))
        if logs is None:                                                 # the first shape is the first policy's
            logs = [simulate(tokens, table, configs[0], stop_ids, max_new)[0] for tokens, table in sequences]
    return mark_frontier([row for _, row in sorted(indexed, key=lambda pair: pair[0])]), logs


def require_training_pool(meta: dict):
    """Course rule: nothing is fitted on held-out problems. Stops unless the cache holds train / medusa sequences
    only: by its label and, because a cache can be older than the split file, by its problem ids (the two checks of
    grpo_medusa.medusa.train)."""
    allowed = {p["id"] for subset in ("train", "medusa") for p in get_problems(subset)}
    if not (set(meta["subsets"]) <= {"train", "medusa"} and set(meta["ids"]) <= allowed):
        raise SystemExit("--fit-calibrator needs a cache of train / medusa problems only: nothing is fitted on "
                         "held-out sequences (thresholds can still be chosen on a validation cache by sweeping)")


def fit_calibrators(rounds: list, max_depth: int, min_count: int = 1000) -> list:
    """One calibrator per depth from the round log of a policy WITHOUT gate (use training-pool sequences). The sample
    of depth j is one pair per round that proposed depth j: (its a_j, whether the round accepted depth j)."""
    calibrators = []
    for j in range(1, max_depth + 1):
        tried = [r for r in rounds if r["gamma"] >= j]
        calibrators.append(fit_calibrator([r["q"][j - 1] for r in tried], [r["K"] >= j for r in tried], min_count))
    return calibrators


def compare_logs(sim_log: list, real_log: list) -> dict:
    """How well a simulated round log reproduces the decoder's log of the same problem. Rounds are matched by the
    position of their base token (a round emits K + 1 tokens), so that one deviating round does not make every later
    round count as different; `q` is left out because it is a float."""
    def by_start(log):
        out, start = {}, 0
        for r in log:
            out[start] = {k: v for k, v in r.items() if k != "q"}
            start += r["K"] + 1
        return out

    sim, real = by_start(sim_log), by_start(real_log)
    identical = sum(sim.get(start) == r for start, r in real.items())
    return dict(rounds=len(real), identical=identical, fraction=identical / max(len(real), 1))


def grid_configs(path: str) -> list:
    """Policies of a YAML file: either a list of policies (each a mapping with PolicyConfig fields), or one mapping
    that gives a list of alternatives for PolicyConfig fields, in which case every combination is a policy."""
    with open(path) as f:
        spec = yaml.safe_load(f)
    if isinstance(spec, dict):
        spec = [dict(zip(spec, values)) for values in itertools.product(*spec.values())]
    return [PolicyConfig(**fields) for fields in spec]


TABLE_HEADER = ("rho | rho_j | rho_fixed_depth | S_calls | S_calls_per_branch | fraction_using_depth | "
                "mean_nodes_per_round | rounds_by_gamma | frontier | max_depth c_max mass min_accept node_budget")


def table_line(row: dict) -> str:
    """One policy of a sweep: the numbers policies are ranked by, then its settings."""
    def numbers(values):
        return "/".join(f"{v:.3f}" for v in values)
    policy, d = row["policy"], row["policy"]["max_depth"]
    return (f"{row['rho']:.4f} | {numbers(row['rho_j'])} | {row['rho_fixed_depth']:.4f} | {row['S_calls']:.3f} | "
            f"{row['S_calls_per_branch']:.3f} | {numbers(row['fraction_using_depth'])} | "
            f"{row['mean_nodes_per_round']:.2f} | {row['rounds_by_gamma']} | {'*' if row['frontier'] else '-'} | "
            f"{d} {policy['c_max'][:d]} {policy['mass'][:d]} {policy['min_accept'][:d]} {policy['node_budget']}")


def main():
    ap = argparse.ArgumentParser(description="Replay proposal policies on a hidden-state cache.")
    ap.add_argument("--cache", required=True, help="directory written by grpo_medusa.medusa.data")
    ap.add_argument("--heads", required=True, help="directory written by grpo_medusa.medusa.train")
    ap.add_argument("--model", default="base", help="backbone of the heads (they use its LM head and embedding)")
    ap.add_argument("--grid", "--policies", required=True, dest="grid",
                    help="YAML: a list of policies, or for every PolicyConfig field a list of alternatives")
    ap.add_argument("--out", required=True, help="JSON file for the table")
    ap.add_argument("--limit", type=int, default=None, help="first N sequences of the cache")
    ap.add_argument("--fit-calibrator", default=None, help="write calibrators fitted on the log of the first policy")
    ap.add_argument("--compare-with", default=None, help="round log of grpo_medusa.medusa.decode run with the first policy")
    args = ap.parse_args()
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be at least 1")

    cache, configs = open_cache(args.cache), grid_configs(args.grid)
    if args.fit_calibrator:
        if any(configs[0].min_accept[:configs[0].max_depth]):
            ap.error("--fit-calibrator fits on the log of the first policy: that policy must have no gate")
        require_training_pool(cache.meta)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(BASE_MODEL if args.model == "base" else args.model, "float32", device)
    fingerprint = weights_fingerprint(model)
    assert fingerprint == cache.meta["fingerprint"], "the cache was built from another backbone"
    check_heads_backbone(args.heads, fingerprint)
    heads = load_heads(args.heads, model).eval()
    assert max(cfg.max_depth for cfg in configs) <= heads.n_heads
    stop_ids, max_new = special_ids(load_tokenizer()).stop_ids, cache.meta["generation"]["max_new"]

    rows, logs = sweep_cache(cache, heads, configs, stop_ids, max_new, device, args.limit)
    rows = sorted(rows, key=lambda r: -r["rho"])
    with open(args.out, "w") as f:
        json.dump(dict(cache=args.cache, heads=args.heads, n_sequences=len(logs), rows=rows), f, indent=1)
    print(TABLE_HEADER)
    for row in rows:
        print(table_line(row))
        for warning in participation_warnings(row):
            print("    " + warning)

    if args.fit_calibrator:
        with open(args.fit_calibrator, "w") as f:
            json.dump(fit_calibrators([r for log in logs for r in log], configs[0].max_depth), f)
    if args.compare_with:
        with gzip.open(args.compare_with, "rt") as f:
            real = {record["id"]: record["rounds"] for record in map(json.loads, f)}
        parts = [compare_logs(log, real[i]) for log, i in zip(logs, cache.meta["ids"]) if i in real]
        n, same = sum(p["rounds"] for p in parts), sum(p["identical"] for p in parts)
        print(f"simulated vs decoded: {same} of {n} rounds identical ({same / max(n, 1):.4f}) in {len(parts)} problems")


if __name__ == "__main__":
    main()

"""Offline simulator: what the speculative decoder does on a problem, without running the backbone.

Verification is an exact match against greedy decoding. So if the greedy tokens c_0 .. c_{n-1} of a problem and the
hidden states that produced them are cached (data.py: row j is the state from which the base head predicts c_j), a
round with base token c_j is fully determined: the heads read row j, the policy builds the same tree as in the decoder,
and the backbone's greedy token after an accepted node at depth d is c_{j+d+1}. After K accepted tokens the bonus token
is c_{j+K+1}, the base token of the next round. Policies can therefore be compared in seconds per policy: the head
candidates are computed once per row (head_candidates, batched over rows), then every policy is replayed in Python.

The cache stores float16 hidden states and the decoder computes them in float32. A simulated log can therefore differ
from the real one where a probability is within rounding distance of a threshold or two candidates are almost tied
(and, for the rest of a problem, if the decoder's backbone pass ever resolves a near-tie between two logits differently
from the run that produced the cached tokens); compare_logs measures how often that happens.

Run:  python -m p2.medusa.simulate --cache <dir> --heads <dir> --model <dir|base> --grid configs/policy_grid.yaml
          --out <sweep.json> [--limit N] [--fit-calibrator <calibrator.json>] [--compare-with <decode round log>]
--grid (or --policies) names a YAML file with either a list of policies or, for every PolicyConfig field, a list of
alternatives; the first policy is the one --fit-calibrator and --compare-with refer to.
"""
import argparse
import gzip
import itertools
import json
from dataclasses import asdict

import numpy as np
import torch
import yaml

from p2.common.constants import BASE_MODEL
from p2.common.modelio import load_model, load_tokenizer, weights_fingerprint
from p2.common.prompt import special_ids

from .data import open_cache
from .decode import candidates_at, head_candidates
from .heads import load_heads
from .metrics import round_record, summarize_rounds
from .policy import PolicyConfig, accepted_path, build_tree, fit_calibrator


def simulate(tokens: list, table: list, cfg: PolicyConfig, stop_ids, max_new: int) -> tuple:
    """(round log, number of target calls) of decode.speculative_decode for one cached sequence.
    tokens: its greedy tokens; table: head_candidates on all its hidden rows with the tokens as base tokens."""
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
    `frontier` marks the policies for which no other policy has both a higher rho and a higher S_calls."""
    t = sum(len(tokens) for tokens, _ in sequences)
    rows = []
    for cfg in configs:
        rounds, calls = [], 0
        for tokens, table in sequences:
            log, n = simulate(tokens, table, cfg, stop_ids, max_new)
            rounds += log
            calls += n
        rows.append(dict(policy=asdict(cfg), **summarize_rounds(rounds, t, t, calls, t, cfg.max_depth)))
    for row in rows:
        row["frontier"] = not any(o["rho"] >= row["rho"] and o["S_calls"] >= row["S_calls"]
                                  and (o["rho"], o["S_calls"]) != (row["rho"], row["S_calls"]) for o in rows)
    return rows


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
    ap.add_argument("--cache", required=True, help="directory written by p2.medusa.data")
    ap.add_argument("--heads", required=True, help="directory written by p2.medusa.train")
    ap.add_argument("--model", default="base", help="backbone of the heads (they use its LM head and embedding)")
    ap.add_argument("--grid", "--policies", required=True, dest="grid",
                    help="YAML: a list of policies, or for every PolicyConfig field a list of alternatives")
    ap.add_argument("--out", required=True, help="JSON file for the table")
    ap.add_argument("--limit", type=int, default=None, help="first N sequences of the cache")
    ap.add_argument("--fit-calibrator", default=None, help="write calibrators fitted on the log of the first policy")
    ap.add_argument("--compare-with", default=None, help="round log of p2.medusa.decode run with the first policy")
    args = ap.parse_args()

    cache, configs = open_cache(args.cache), grid_configs(args.grid)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(BASE_MODEL if args.model == "base" else args.model, "float32", device)
    assert weights_fingerprint(model) == cache.meta["fingerprint"], "the cache was built from another backbone"
    heads = load_heads(args.heads, model).eval()
    stop_ids, max_new = special_ids(load_tokenizer()).stop_ids, cache.meta["generation"]["max_new"]
    depth = max(cfg.max_depth for cfg in configs)
    assert depth <= heads.n_heads
    widths = [max(cfg.c_max[j] for cfg in configs if cfg.max_depth > j) for j in range(depth)]
    sequences = load_sequences(cache, heads, widths, device, args.limit)

    rows = sorted(sweep(sequences, configs, stop_ids, max_new), key=lambda r: -r["rho"])
    with open(args.out, "w") as f:
        json.dump(dict(cache=args.cache, heads=args.heads, n_sequences=len(sequences), rows=rows), f, indent=1)
    print(TABLE_HEADER)
    for row in rows:
        print(table_line(row))

    if args.fit_calibrator or args.compare_with:               # both use the per-problem logs of the first policy
        logs = [simulate(tokens, table, configs[0], stop_ids, max_new)[0] for tokens, table in sequences]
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

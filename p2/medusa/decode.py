"""Speculative decoding with future-token heads on a frozen backbone (Stage 2), lossless.

"The backbone's own next token" below means the token the decoding rule (p2.common.rule) picks from the backbone's
logits: the most likely token under the greedy rule; under a sampled rule the token at which the cumulative
distribution (temperature, top-k, nucleus) passes the uniform number of (seed, prompt, position). That number is
fixed before decoding starts, so the sampled rule is as deterministic as the greedy one and is verified the same way.

Before a round the backbone's own LM head (the base head) has fixed the next token b at hidden state h. One round is
one backbone forward pass (one target call):
  1. the additional heads read the same h and propose a tree of candidates for the tokens after b (policy.py);
  2. the backbone processes b and all candidates at once on top of the cached prefix; every candidate attends only to
     the prefix and to its own ancestors (tree attention, Cai et al. 2024), so the pass yields the backbone's own
     next token after every node;
  3. starting at b, the child that equals the backbone's own token is accepted, then the same below that child, and
     so on. Accepted tokens are exactly the tokens autoregressive (AR) decoding with the same rule produces, so the
     output is the AR output (only floating-point rounding could make them differ: a near-tie between two logits
     under the greedy rule, a cumulative probability within rounding distance of the uniform number under a
     sampled rule);
  4. the backbone's own token after the last accepted node comes for free (bonus token); it is the next round's b.
Call counting: the prefill is one target call and every round is one; no call is made after the final token. This is
the convention under which AR decoding needs exactly one call per generated token.

Run:  python -m p2.medusa.decode --model <dir|base> --heads <dir> --policy configs/policy_chain.yaml --out <file.json>
          (--subset val | --subset test --final | --indices-file f) [--limit N] [--shard i/n]
          [--ar-results <run_eval file>] [--max-new N] [--temperature T --top-k K --top-p P --seed S]
--heads must be the output folder of p2.medusa.train for this very backbone (its weight fingerprint is checked).
Without --temperature the rule is greedy; with it, the sampled rule of p2.eval.run_eval with the same options.
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import time
from dataclasses import asdict

import torch
import yaml

from p2.common.constants import BASE_MODEL, REPO_ROOT
from p2.common.data import SUBSETS, get_problems, load_gsm8k
from p2.common.modelio import load_model, load_tokenizer, weights_fingerprint
from p2.common.prompt import decode_completion, encode_prompt, special_ids
from p2.common.results import read_results, score_completion, write_results
from p2.common.rule import GREEDY, DecodingRule, add_rule_arguments, rule_from_args

from .heads import count_parameters, load_heads
from .metrics import participation_warnings, round_record, summarize_rounds
from .policy import PolicyConfig, Tree, accepted_path, build_tree, load_policy


@torch.no_grad()
def head_candidates(heads, h: torch.Tensor, base: torch.Tensor, c_max: list, batch: int = 256) -> list:
    """Top candidates of every head for every candidate path (the simulator calls this on all rows of a sequence).

    h [n, d]: hidden states; base [n]: the base token chosen at each of them. Head k is evaluated once per path of
    k - 1 candidate tokens, because a head may depend on the tokens before its target (prev_tokens = base token, depth-1
    token, ...). Returns for k = 1..len(c_max) a pair (tokens, probs), each [n, paths_k, c_max[k - 1]], best candidate
    first, with paths_1 = 1; candidate r of path s continues as path s * c_max[k - 1] + r of head k + 1.
    """
    n, table = len(h), []
    prev = base.view(n, 1)                                  # tokens along every path so far: [n * paths_k, k]
    for k, c in enumerate(c_max, start=1):
        owner = torch.arange(n, device=h.device).repeat_interleave(len(prev) // n)     # hidden state of each path
        tokens, probs = [], []
        for s in range(0, len(prev), batch):                # full-vocabulary logits are large: keep the top c only
            logits = heads.head_logits(k, h[owner[s:s + batch]], prev[s:s + batch])
            top = torch.softmax(logits.float(), dim=-1).topk(c, dim=-1)
            tokens.append(top.indices)
            probs.append(top.values)
        tokens, probs = torch.cat(tokens), torch.cat(probs)
        table.append((tokens.view(n, -1, c).cpu(), probs.view(n, -1, c).cpu()))
        prev = torch.cat([prev.repeat_interleave(c, dim=0), tokens.view(-1, 1)], dim=1)
    return table


def candidates_at(table: list, row: int) -> list:
    """The part of a head_candidates table that belongs to one hidden state, as plain lists for policy.build_tree."""
    return [(tokens[row].tolist(), probs[row].tolist()) for tokens, probs in table]


@torch.no_grad()
def tree_forward(model, past, tree: Tree) -> torch.Tensor:
    """One backbone pass over all nodes of the tree on top of the cached prefix. Returns the final hidden states [N, d]:
    row i is what the backbone computes after the prefix followed by the path from the base token to node i.

    The 4-D mask replaces the model's causal mask, so it encodes everything: a node attends to the whole prefix, to
    its ancestors and to itself. It must be additive (0 = attend, most negative float = blocked). Position ids follow
    the depth, so siblings share a position, exactly as if each path were the only continuation of the prefix.
    """
    n, prefix = len(tree.tokens), past.get_seq_length()
    see = torch.zeros(n, prefix + n, dtype=torch.bool)
    see[:, :prefix] = True
    for i, p in enumerate(tree.parent):
        if p >= 0:
            see[i, prefix:] = see[p, prefix:]               # the parent's ancestors (parents precede their children)
        see[i, prefix + i] = True
    mask = torch.zeros(1, 1, n, prefix + n, dtype=model.dtype).masked_fill(~see, torch.finfo(model.dtype).min)
    out = model.model(input_ids=torch.tensor([tree.tokens], device=model.device), past_key_values=past,
                      attention_mask=mask.to(model.device), use_cache=True,
                      position_ids=torch.tensor([[prefix + d for d in tree.depth]], device=model.device))
    return out.last_hidden_state[0]                         # `past` now also holds the keys/values of all n nodes


def commit(past, prefix_len: int, path: list):
    """Keeps the prefix and the accepted nodes of the last tree pass in the KV cache and drops the rejected nodes, so
    that the cache is again the cache of one plain sequence. path: accepted node indices, base token first."""
    keep = torch.tensor(list(range(prefix_len)) + [prefix_len + i for i in path], device=past.layers[0].keys.device)
    for layer in past.layers:                               # keys / values: [1, kv heads, sequence, head dim]
        layer.keys, layer.values = layer.keys.index_select(2, keep), layer.values.index_select(2, keep)


@torch.no_grad()
def speculative_decode(model, heads, prompt_ids: list, max_new: int, policy_cfg: PolicyConfig, stop_ids,
                       rule: DecodingRule = GREEDY) -> tuple:
    """Returns (generated tokens, round log, number of target calls). The tokens end with the first stop token or
    after max_new tokens, like AR decoding with the same rule and limit."""
    assert policy_cfg.max_depth <= heads.n_heads
    uniform = rule.uniforms(prompt_ids, max_new)             # sampled rule: one number per output position

    def own_tokens(hidden, positions):
        """The backbone's own token at output position positions[i] (0 = first generated token), read from hidden
        row i. A position beyond the limit is never used (nothing is proposed there); it reads the last number."""
        u = None if uniform is None else uniform[[min(p, max_new - 1) for p in positions]]
        return rule.pick(model.lm_head(hidden), u).tolist()

    out = model.model(input_ids=torch.tensor([prompt_ids], device=model.device), use_cache=True)   # call 1: prefill
    past, h = out.past_key_values, out.last_hidden_state[0, -1]
    tokens, rounds = own_tokens(h[None], [0]), []            # tokens[-1] is the base token of the coming round

    def finished():
        return tokens[-1] in stop_ids or len(tokens) >= max_new

    while not finished():
        table = head_candidates(heads, h[None], torch.tensor([tokens[-1]], device=h.device),
                                policy_cfg.c_max[:policy_cfg.max_depth])
        tree = build_tree(tokens[-1], candidates_at(table, 0), policy_cfg, max_new - len(tokens), stop_ids)
        prefix_len = past.get_seq_length()
        hidden = tree_forward(model, past, tree)             # one target call verifies the whole tree
        # the backbone's own next token after every node: a node at depth d is output position len(tokens) - 1 + d
        own = own_tokens(hidden, [len(tokens) + d for d in tree.depth])
        path = accepted_path(tree, lambda i: own[i])
        commit(past, prefix_len, path)
        rounds.append(round_record(tree, path))
        tokens += [tree.tokens[i] for i in path[1:]]
        if not finished():                                   # otherwise the output ends with an accepted token
            tokens.append(own[path[-1]])                     # bonus token
            h = hidden[path[-1]]
    return tokens, rounds, 1 + len(rounds)


def decode_problem(model, tok, heads, cfg: PolicyConfig, problem: dict, thinking: bool, max_new: int,
                   rule: DecodingRule = GREEDY) -> dict:
    """One result row: the fields of every result file plus the counters of speculative decoding."""
    ids, start = special_ids(tok), time.time()
    prompt = encode_prompt(tok, problem["question"], thinking)
    tokens, rounds, calls = speculative_decode(model, heads, prompt, max_new, cfg, ids.stop_ids, rule)
    row = score_completion(problem, tokens, tokens[-1] in ids.stop_ids, decode_completion(tok, tokens), ids.think_close)
    row.update(tokens=tokens, rounds=len(rounds), accepted=sum(r["K"] for r in rounds),
               proposed=sum(r["gamma"] for r in rounds), target_calls=calls, nodes=sum(r["nodes"] for r in rounds),
               seconds=round(time.time() - start, 3), round_log=rounds)
    return row


def read_parts(out: str, run_id: str) -> dict:
    """Rows already decoded by any shard of this run, by problem id (this is what makes a run resumable)."""
    rows = {}
    for path in glob.glob(glob.escape(out) + ".part*.jsonl"):
        with open(path) as f:
            for line in f:
                try:
                    record = json.loads(line)
                except ValueError:                           # blank line, or a line cut off when a run was killed
                    continue
                if record["run"] != run_id:
                    raise SystemExit(f"{path} belongs to a run with other settings: delete it or change --out")
                rows[record["row"]["id"]] = record["row"]
    return rows


def check_heads_backbone(heads_dir: str, fingerprint: str):
    """Stops unless the heads were trained on the backbone with this weight fingerprint (p2.medusa.train records the
    backbone of its caches in train_metrics.json). Heads of another backbone would decode without any error, only
    with an acceptance rate near zero."""
    path = os.path.join(heads_dir, "train_metrics.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: --heads must be the output folder of p2.medusa.train")
    with open(path) as f:
        trained_on = sorted({cache["fingerprint"] for cache in json.load(f)["caches"]})
    if trained_on != [fingerprint]:
        raise SystemExit(f"the heads in {heads_dir} were trained on another backbone: {trained_on}, not {fingerprint}")


def check_ar_results(ar_file: str, ids: list, meta: dict):
    """Run before decoding, so that hours of work are not lost on a file that cannot be compared: the AR result file
    must hold every problem and, where both files state it, the same backbone and decoding settings."""
    ar = read_results(ar_file)
    missing = set(ids) - {r["id"] for r in ar["results"]}
    different = [k for k in ("model_fingerprint", "thinking", "max_new_tokens", "dtype", "decoding")
                 if k in meta and k in ar["meta"] and meta[k] != ar["meta"][k]]
    if missing or different:
        raise SystemExit(f"{ar_file} cannot be compared with this run: {len(missing)} of {len(ids)} problems are "
                         f"missing, settings that differ: {different}")


def compare_with_ar(rows: list, ar_file: str) -> dict:
    """Token-level agreement with the AR run of the same model and decoding rule (result file of p2.eval.run_eval)."""
    ar = {r["id"]: r["tokens"] for r in read_results(ar_file)["results"]}
    differing = []
    for r in rows:
        a, b = ar[r["id"]], r["tokens"]
        if a != b:
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            differing.append(dict(id=r["id"], first_difference=first, n_tokens_ar=len(a), n_tokens_medusa=len(b)))
    return dict(ar_results=ar_file, ar_differing_problems=len(differing), ar_differences=differing,
                T_AR=sum(len(ar[r["id"]]) for r in rows))


def run(model, tok, heads, cfg: PolicyConfig, problems: list, out: str, meta: dict, thinking: bool, max_new: int,
        shard: tuple = (0, 1), ar_results: str = None, rule: DecodingRule = GREEDY):
    """Decodes the problems of this shard (problems[i::n]), appending one line per problem to a part file next to
    `out`. Once the part files of all shards cover every problem, writes the result file `out` and the per-round log
    `out`.rounds.jsonl.gz and returns the summary. Starting the same command again continues an interrupted run.
    The settings in `meta` and the problem list identify the run: part files of any other run (another policy, a
    smaller --limit, ...) are refused, so they can neither be mixed in nor make this call overwrite a full result."""
    ids = [p["id"] for p in problems]
    meta = dict(meta, n=len(ids), problem_ids_sha1=hashlib.sha1(" ".join(ids).encode()).hexdigest())
    run_id = hashlib.sha1(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:12]
    if ar_results:
        check_ar_results(ar_results, ids, meta)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    done = read_parts(out, run_id)
    with open(f"{out}.part{shard[0]}of{shard[1]}.jsonl", "a") as f:
        f.write("\n")                                        # the previous run may have died in the middle of a line
        for problem in problems[shard[0]::shard[1]]:
            if problem["id"] not in done:
                row = decode_problem(model, tok, heads, cfg, problem, thinking, max_new, rule)
                f.write(json.dumps(dict(run=run_id, row=row), ensure_ascii=False) + "\n")
                f.flush()
    done = read_parts(out, run_id)
    if any(p["id"] not in done for p in problems):
        print(f"{len(done)} of {len(problems)} problems decoded; the result file is written when all shards are done")
        return None
    rows = [done[p["id"]] for p in problems]
    logs = [r.pop("round_log") for r in rows]
    with gzip.open(out + ".rounds.jsonl.gz", "wt") as f:
        for r, log in zip(rows, logs):
            f.write(json.dumps(dict(id=r["id"], rounds=log)) + "\n")
    # Without an AR run to compare with, N_AR and T_AR follow from losslessness: same tokens, one AR call per token.
    t_medusa = sum(r["n_tokens"] for r in rows)
    extra = compare_with_ar(rows, ar_results) if ar_results else dict(T_AR=t_medusa, ar_results=None)
    extra.update(summarize_rounds([r for log in logs for r in log], n_ar=extra["T_AR"], t_ar=extra["T_AR"],
                                  n_medusa=sum(r["target_calls"] for r in rows), t_medusa=t_medusa,
                                  max_depth=cfg.max_depth))
    extra["decode_seconds"] = sum(r["seconds"] for r in rows)        # batch size 1, summed over all shards
    summary = write_results(out, meta, rows, extra)
    for warning in participation_warnings(summary):
        print(warning)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Speculative decoding of a GSM8K subset with Medusa heads.")
    ap.add_argument("--model", default="base", help="checkpoint directory, or 'base' for the original Qwen3-0.6B")
    ap.add_argument("--heads", required=True, help="directory written by p2.medusa.train")
    ap.add_argument("--policy", required=True, help="YAML file with the PolicyConfig fields")
    ap.add_argument("--subset", choices=SUBSETS + ("test",), help="our subsets of official train, or test")
    ap.add_argument("--indices-file", help='json {"indices": [...]}: these official-train problems instead of --subset')
    ap.add_argument("--final", action="store_true", help="required with --subset test (final runs only)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems")
    ap.add_argument("--protocol", default="main", help="entry of configs/eval_protocol.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1", help="i/n: decode every n-th problem starting at i (parallel processes)")
    ap.add_argument("--ar-results", default=None, help="AR result file of the same model and rule, for agreement")
    ap.add_argument("--max-new", type=int, default=None, help="override the protocol's token limit")
    add_rule_arguments(ap)
    args = ap.parse_args()
    if (args.subset is None) == (args.indices_file is None):
        ap.error("give exactly one of --subset and --indices-file")
    if args.subset == "test" and not args.final:
        ap.error("--subset test reads the official test split: final runs only, add --final")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be at least 1")

    with open(REPO_ROOT / "configs" / "eval_protocol.yaml") as f:
        protocol = yaml.safe_load(f)[args.protocol]
    if args.indices_file:                                    # same file format and meaning as in p2.eval.run_eval
        with open(args.indices_file) as f:
            indices = json.load(f)["indices"]
        train, subset = load_gsm8k("train"), "train-indices:" + os.path.basename(args.indices_file)
        problems = [train[i] for i in indices][:args.limit]
    else:
        problems, subset = get_problems(args.subset, args.limit), args.subset
    path = BASE_MODEL if args.model == "base" else args.model
    tok = load_tokenizer()                                   # fine-tuning does not change the tokenizer
    model = load_model(path, protocol["dtype"], "cuda" if torch.cuda.is_available() else "cpu")
    fingerprint = weights_fingerprint(model)                 # identifies the exact weights (caches record the same)
    check_heads_backbone(args.heads, fingerprint)
    heads = load_heads(args.heads, model).eval()
    cfg, rule = load_policy(args.policy), rule_from_args(args, protocol)
    # One problem at a time (the protocol's batch size and time slices are for AR runs). The token limit and the
    # decoding rule can be overridden as in p2.eval.run_eval; the result file states what was used.
    settings = dict(thinking=protocol["thinking"], dtype=protocol["dtype"], batch_size=1, decoding=rule.describe(),
                    max_new_tokens=args.max_new or protocol["max_new_tokens"])
    if not rule.greedy:
        settings["random_streams"] = "per problem"           # as p2.eval.run_eval states it
    meta = dict(system="medusa", model=path, model_fingerprint=fingerprint, heads=args.heads,
                heads_fingerprint=weights_fingerprint(heads), heads_config=heads.config,
                head_parameters=count_parameters(heads), policy=asdict(cfg), subset=subset,
                protocol=args.protocol, **settings)
    summary = run(model, tok, heads, cfg, problems, args.out, meta, protocol["thinking"], settings["max_new_tokens"],
                  tuple(int(x) for x in args.shard.split("/")), args.ar_results, rule)
    if summary:
        print(json.dumps({k: summary[k] for k in ("n", "accuracy", "mean_tokens", "rho", "rho_j", "S_calls", "N_AR",
                                                  "T_AR", "N_Medusa", "T_Medusa", "mean_nodes_per_round")}))


if __name__ == "__main__":
    main()

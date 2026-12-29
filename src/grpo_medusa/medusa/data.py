"""Cache of the backbone's own outputs together with the final hidden states that produced them.
The Medusa heads are trained on these rows (grpo_medusa/medusa/train.py), so the backbone runs once and never during head
training; the offline simulator (grpo_medusa/medusa/simulate.py) replays them to choose a proposal policy.

"Own outputs" are the tokens of AR decoding under one decoding rule (grpo_medusa.common.rule): greedy by default, or the
sampled rule of the evaluation protocol with its per-problem random streams (--temperature ... --seed). The heads
then learn to continue exactly the sequences that speculative decoding with this rule has to reproduce.

For a sequence with generated tokens c_0 .. c_{n-1} (c_{n-1} is the stop token unless the token cap was hit) the cache
holds n rows: row j is the final hidden state at the position just before c_j, i.e. the state from which the base head
predicts c_j (row 0 is the last prompt position). Additional head k at row j therefore has target tokens[j + k] and
previous tokens tokens[j : j + k].

Files in a cache directory:
  hidden.f16   float16 [N_total, d]   hidden rows of all sequences, one after the other (opened as np.memmap)
  tokens.npy   int32   [N_total]      generated tokens, aligned with the rows
  offsets.npy  int64   [n_seqs + 1]   sequence i owns rows offsets[i] : offsets[i + 1]
  meta.json    which backbone (path + weight fingerprint), subsets, problem id and question variant of every sequence,
               generation settings, and `rule_match`: the share of rows at which the decoding rule, applied to the
               base head's logits, gives the stored token. Written last, and only if rule_match >= 0.99: a directory
               without it is not a cache

Build:  python -m grpo_medusa.medusa.data --model <dir|base> --subset medusa [--subset train] [--rephrased 1] --out <dir>
        python -m grpo_medusa.medusa.data --model <dir|base> --subset val --from-results <run_eval file> --out <dir>
        (both with [--temperature T --top-k K --top-p P --seed S] for a sampled rule, [--quantum N] for time slices)
The second form reuses the tokens of an evaluation run (validation problems: for policy selection, never for training).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import DynamicCache

from grpo_medusa.common.constants import BASE_MODEL
from grpo_medusa.common.data import SUBSETS, get_problems
from grpo_medusa.common.modelio import load_model, load_tokenizer, weights_fingerprint
from grpo_medusa.common.prompt import encode_prompt, special_ids
from grpo_medusa.common.results import code_version, read_results
from grpo_medusa.common.rule import GREEDY, DecodingRule, add_rule_arguments, rule_from_args


class HiddenCache:
    """Read-only view of a cache directory: .hidden (memmap), .tokens, .offsets, .meta."""

    def __init__(self, path: str):
        with open(os.path.join(path, "meta.json")) as f:
            self.meta = json.load(f)
        self.tokens = np.load(os.path.join(path, "tokens.npy"))
        self.offsets = np.load(os.path.join(path, "offsets.npy"))
        self.hidden = np.memmap(os.path.join(path, "hidden.f16"), dtype=np.float16, mode="r",
                                shape=(self.meta["N_total"], self.meta["d"]))

    def seq(self, i: int):
        """(hidden rows [n, d], tokens [n]) of sequence i."""
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.hidden[a:b], self.tokens[a:b]


def open_cache(path: str) -> HiddenCache:
    return HiddenCache(path)


def length_batches(lengths: list, token_budget: int) -> list:
    """Groups sequence indices of similar length so that a padded batch holds at most `token_budget` tokens."""
    batches, batch = [], []
    for i in sorted(range(len(lengths)), key=lambda i: lengths[i]):
        if batch and (len(batch) + 1) * lengths[i] > token_budget:     # lengths[i] is the longest so far
            batches.append(batch)
            batch = []
        batch.append(i)
    return batches + [batch] if batch else batches


FORWARD_BYTES = 2 ** 29   # bound on the attention entries (rows * heads * columns * width) of one forward pass


@torch.no_grad()
def forward_hidden(model, ids: torch.Tensor, max_bytes: int = None) -> torch.Tensor:
    """Final hidden states [rows, width, d] of right-padded ids. Padding on the right needs no attention mask:
    attention is causal, so no real position sees a later pad.
    A batch whose attention matrices (rows * heads * width * width entries) would exceed max_bytes is fed in blocks
    of columns, each attending to the cached keys/values of the blocks before it: the same computation (fastgen's
    prefill does it for resumed rows), with rows * heads * block * width entries per pass. One sequence of 8,000
    tokens needs 4 GiB per attention matrix in a single float32 pass, which does not fit an 8 GB card."""
    max_bytes = max_bytes or FORWARD_BYTES
    rows, width = ids.shape
    per_column = rows * model.config.num_attention_heads * width * model.dtype.itemsize
    if per_column * width <= max_bytes:
        # use_cache=False: the keys/values of a whole batch would be returned otherwise and nobody reads them.
        return model.model(input_ids=ids, use_cache=False).last_hidden_state
    block, cache, parts = max(1, max_bytes // per_column), DynamicCache(config=model.config), []
    for a in range(0, width, block):
        b = min(width, a + block)
        position_ids = torch.arange(a, b, device=ids.device)[None].expand(rows, -1)
        parts.append(model.model(input_ids=ids[:, a:b], position_ids=position_ids, past_key_values=cache,
                                 use_cache=True).last_hidden_state)
    return torch.cat(parts, dim=1)


@torch.no_grad()
def write_hidden(model, prompts: list, tokens: list, hidden, offsets, pad_id: int, token_budget: int,
                 rule: DecodingRule = GREEDY, max_new: int = None, logit_rows: int = 1024) -> int:
    """One teacher-forced forward per sequence; fills `hidden` and returns how many rows reproduce their token under
    the decoding rule (a sampled rule needs max_new, the token limit of the run that produced the tokens)."""
    device = model.lm_head.weight.device
    inputs = [p + t[:-1] for p, t in zip(prompts, tokens)]     # the last generated token is never an input
    n_match = 0
    for batch in length_batches([len(x) for x in inputs], token_budget):
        ids = torch.full((len(batch), max(len(inputs[i]) for i in batch)), pad_id, dtype=torch.long)
        for r, i in enumerate(batch):
            ids[r, :len(inputs[i])] = torch.tensor(inputs[i])
        h = forward_hidden(model, ids.to(device))
        for r, i in enumerate(batch):
            rows = h[r, len(prompts[i]) - 1:len(inputs[i])]    # n rows; rows[j] is the state that predicts tokens[i][j]
            uniform, stored = rule.uniforms(prompts[i], max_new), torch.tensor(tokens[i], device=device)
            for s in range(0, len(rows), logit_rows):          # logits [n, 151936]: 0.6 GB for 1024 float32 rows
                part = rows[s:s + logit_rows]                  # row s + j decides output position s + j
                u = None if uniform is None else uniform[s:s + len(part)]
                n_match += (rule.pick(model.lm_head(part), u) == stored[s:s + len(part)]).sum().item()
            hidden[offsets[i]:offsets[i + 1]] = rows.half().cpu().numpy()
    return n_match


def build_cache(model, tok, problems: list, out_dir: str, *, thinking: bool, max_new: int, subsets: list,
                model_name: str, results_file: str = None, generate=None, batch_size: int = 24,
                token_budget: int = 8192, rule: DecodingRule = GREEDY, generate_args: dict = None) -> dict:
    """problems: dicts with "id" and "question" (and "variant" for a rephrased question); one sequence per problem.
    rule: the decoding rule whose outputs are cached (a sampled rule needs distinct prompts: one random stream each).
    results_file: a grpo_medusa.eval.run_eval result file; its rows ("id", "tokens") are used instead of generating. Its meta
    block must state this decoding rule, thinking mode and token cap and, where it records them, float32 and the
    weight fingerprint of `model`: the tokens have to be this model's own outputs under the rule.
    generate: generation function with the signature of grpo_medusa.common.fastgen.generate (the default); generate_args:
    further keyword arguments for it (time slices: quantum, token_budget).
    The model must be float32: the teacher-forced pass then reproduces the stored choices except where rounding
    decides (float32 rounding depends on how rows are batched: a near-tie of two logits under the greedy rule, a
    cumulative probability next to the uniform number under a sampled rule); rule_match measures this. Returns the
    meta dict.
    An interrupted build is continued: if out_dir holds the generated tokens (tokens.npy, offsets.npy) but no
    meta.json, they are reused and only the hidden states are computed. Generating them can take hours, and they
    are checked like any tokens: rule_match says whether this model produces them after these prompts."""
    ids, fingerprint = special_ids(tok), weights_fingerprint(model)
    if results_file:
        run = read_results(results_file)
        want = dict(decoding=rule.describe(), thinking=thinking, max_new_tokens=max_new, dtype="float32",
                    model_fingerprint=fingerprint)
        stated = {k: run["meta"].get(k, v if k in ("dtype", "model_fingerprint") else None) for k, v in want.items()}
        assert stated == want, ("the result file was produced with other settings (decoding / thinking / max_new / "
                                f"dtype / model): it states {stated}")
        by_id = {p["id"]: p for p in problems}
        assert len(by_id) == len(problems), "result rows are matched by problem id: ids must be unique"
        rows = [r for r in run["results"] if r["id"] in by_id]  # the file may hold more problems than are selected
        missing = sorted(set(by_id) - {r["id"] for r in rows})
        assert not missing, f"the result file lacks {len(missing)} of the selected problems, e.g. {missing[:3]}"
        problems, tokens = [by_id[r["id"]] for r in rows], [list(r["tokens"]) for r in rows]
    saved = [os.path.join(out_dir, name) for name in ("tokens.npy", "offsets.npy")]
    interrupted = (not results_file and all(os.path.exists(path) for path in saved)
                   and not os.path.exists(os.path.join(out_dir, "meta.json")))
    prompts = [encode_prompt(tok, p["question"], thinking) for p in problems]
    if interrupted:
        flat, offsets = np.load(saved[0]), np.load(saved[1])
        assert len(offsets) == len(problems) + 1 and offsets[-1] == len(flat), \
            f"{out_dir} holds the tokens of {len(offsets) - 1} sequences, this build has {len(problems)} problems"
        tokens = [flat[a:b].tolist() for a, b in zip(offsets[:-1], offsets[1:])]
        print(f"continuing an interrupted build: the tokens in {out_dir} are reused", flush=True)
    else:
        os.makedirs(out_dir)                                   # fails if it exists: a cache is never overwritten
    if not results_file and not interrupted:
        if generate is None:
            from grpo_medusa.common.fastgen import generate             # imported here so that tests can run without it
        tokens = generate(model, prompts, max_new, batch_size=batch_size, stop_ids=ids.stop_ids, pad_id=ids.pad_id,
                          **rule.generate_args(), **(generate_args or {}))[0]

    offsets = np.cumsum([0] + [len(t) for t in tokens], dtype=np.int64)
    n_total, d = int(offsets[-1]), model.config.hidden_size
    if not interrupted:
        np.save(saved[0], np.concatenate(tokens).astype(np.int32))
        np.save(saved[1], offsets)
    print(f"{len(tokens)} sequences, {n_total} tokens: writing their hidden states to {out_dir}", flush=True)
    hidden = np.memmap(os.path.join(out_dir, "hidden.f16"), dtype=np.float16, mode="w+", shape=(n_total, d))
    n_match = write_hidden(model, prompts, tokens, hidden, offsets, ids.pad_id, token_budget, rule, max_new)
    hidden.flush()
    meta = dict(model=model_name, fingerprint=fingerprint, subsets=list(subsets),
                ids=[p["id"] for p in problems], variants=[p.get("variant", "original") for p in problems],
                n_seqs=len(tokens), N_total=n_total, d=d, dtype="float16",
                generation=dict(thinking=thinking, max_new=max_new, decoding=rule.describe(),
                                source=results_file or "generated", backbone_dtype=str(model.lm_head.weight.dtype)),
                rule_match=n_match / n_total, written=time.strftime("%Y-%m-%d %H:%M:%S"),
                code_version=code_version())
    if meta["rule_match"] < 0.99:                              # no meta.json: the directory stays visibly incomplete
        raise SystemExit(f"rule_match = {meta['rule_match']:.4f} is far below 1: the tokens were not produced by "
                         f"this model with this prompt and decoding rule. {out_dir} is left without meta.json")
    with open(os.path.join(out_dir, "meta.json"), "w") as f:   # written last: a cache without meta.json is incomplete
        json.dump(meta, f, indent=1)
    return meta


def rephrased_problems(subset: str, originals: list) -> list:
    """Reworded versions of the given problems of `subset`: more head-training sequences from the same problems."""
    from grpo_medusa.data.metamath import load_rephrased                # needs its data file; imported only when asked for
    by_seed = load_rephrased(subset)                           # official train index -> [{"question", "gold"}, ...]
    return [dict(id=p["id"], question=r["question"], variant=f"rephrased-{n}")
            for p in originals for n, r in enumerate(by_seed.get(p["index"], []))]


def main():
    ap = argparse.ArgumentParser(description="Build a hidden-state cache from a backbone's own outputs.")
    ap.add_argument("--model", default="base", help="checkpoint directory, or 'base' for the original Qwen3-0.6B")
    ap.add_argument("--subset", action="append", required=True, choices=SUBSETS)
    ap.add_argument("--rephrased", type=int, default=0, help="1: add rephrased questions of the same problems")
    ap.add_argument("--limit", type=int, default=None, help="first N problems of every subset (smoke runs)")
    ap.add_argument("--thinking", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=2048, help="token cap (with --from-results: the cap of that run)")
    ap.add_argument("--from-results", default=None, help="run_eval result file whose tokens are reused")
    ap.add_argument("--batch-size", type=int, default=24, help="generation batch size")
    ap.add_argument("--token-budget", type=int, default=8192, help="padded tokens per teacher-forced forward")
    ap.add_argument("--quantum", type=int, default=None, help="generate in time slices of this many tokens")
    ap.add_argument("--gen-token-budget", type=int, default=None, help="with --quantum: cache columns per cohort")
    ap.add_argument("--out", required=True)
    add_rule_arguments(ap)
    args = ap.parse_args()

    problems = []
    for subset in args.subset:
        originals = get_problems(subset, args.limit)
        problems += originals
        if args.rephrased:
            problems += rephrased_problems(subset, originals)
    path = BASE_MODEL if args.model == "base" else args.model
    tok = load_tokenizer()                                     # fine-tuning does not change the tokenizer
    model = load_model(path, "float32", "cuda" if torch.cuda.is_available() else "cpu")
    slices = dict(quantum=args.quantum, token_budget=args.gen_token_budget) if args.quantum else None
    meta = build_cache(model, tok, problems, args.out, thinking=bool(args.thinking), max_new=args.max_new,
                       subsets=args.subset, model_name=path, results_file=args.from_results,
                       batch_size=args.batch_size, token_budget=args.token_budget, rule=rule_from_args(args),
                       generate_args=slices)
    print(json.dumps({k: meta[k] for k in ("n_seqs", "N_total", "rule_match")}))


if __name__ == "__main__":
    main()

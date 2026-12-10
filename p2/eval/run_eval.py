"""Evaluation command: one model, one problem set, one decoding protocol -> one result file.

    python -m p2.eval.run_eval --model base --subset val --protocol main --out $P2_ARTIFACTS/runs/val/base_main.json
    python -m p2.eval.run_eval --model <checkpoint dir> --subset val --protocol fallback --out ...

--protocol takes thinking / max_new_tokens / dtype and the decoding rule from configs/eval_protocol.yaml: greedy
(main, fallback) or sampled with a seed (sampled: --seed, default the protocol's first seed); always one response per
problem. --thinking, --max-new, --dtype and --temperature exist for experiments; a run that uses them is marked in
its meta block ("overrides") and is not a protocol run. The official test split additionally needs --final.

Reproducibility: with the same batch size a greedy run gives the same tokens again. Another batch size changes
float32 logits by ~1e-4 (rounding) and can flip a token where the two best logits are that close, so the batch size
is part of the protocol (configs/eval_protocol.yaml) and is recorded in the meta block.
Sampled runs use one random stream per problem (p2.common.fastgen, row_streams): the answer to a problem depends on
the seed and the problem, not on the batch, on --limit or on --quantum (up to float32 rounding, as for greedy runs: a
token can change where the random number falls right at the boundary between two tokens).

Faster runs for validation work (not protocol runs, marked in "overrides"):
  --quantum N       time slices: cohorts stay full instead of waiting for their longest answer (see fastgen). The
                    sampled protocol itself runs in time slices (its `quantum`); there this is no override.
  --lora CKPT       the original model with a GRPO checkpoint's LoRA update applied unmerged, which is the policy the
                    GRPO sampler used; with --dtype bfloat16 this halves the memory per cached token, so twice as
                    many answers are decoded together. (A merged float32 export must not be cast to bfloat16: the
                    update is rounded away, see p2/grpo/lora.py.)
"""
import argparse
import json
import os
import sys
import time

# Must be set before the first CUDA allocation: lets the allocator merge freed blocks, which the slab cache of
# fastgen needs (without it the same run reserved 7.4 GiB instead of 5.7 GiB and was 20% slower).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import transformers
import yaml

from p2.common import fastgen
from p2.common.answer import extract_answer, is_correct
from p2.common.constants import BASE_MODEL, BASE_REVISION, PROMPT_SUFFIX, REPO_ROOT
from p2.common.data import get_problems, load_gsm8k
from p2.common.modelio import load_model, load_tokenizer, weights_fingerprint
from p2.common.prompt import decode_completion, encode_prompt, special_ids
from p2.common.results import score_completion, write_results
from p2.common.rule import rule_from_args


def accuracy_by_cap(tok, problems, token_lists, caps):
    """{N: accuracy if every response were cut after N generated tokens}. The first N tokens of a greedy run do not
    depend on what follows, so cutting the ids and parsing again gives exactly the result of a max_new_tokens=N run."""
    return {str(cap): sum(is_correct(extract_answer(decode_completion(tok, ids[:cap])).value, p["gold"])
                          for p, ids in zip(problems, token_lists)) / len(problems) for cap in caps}


class Progress:
    """fastgen.generate's on_complete callback: at most one line per `every` seconds on stderr while a run is going.
    The accuracy is over the answers that are final so far. With --quantum these are the shortest answers, which are
    right more often than the rest, so the figure starts high and falls towards the result."""

    def __init__(self, tok, problems, every=60.0):
        self.tok, self.problems, self.every = tok, problems, every
        self.n = self.correct = self.tokens = 0
        self.t0 = self.last = time.time()

    def __call__(self, done):
        for i, ids in done.items():
            self.n += 1
            self.tokens += len(ids)
            self.correct += is_correct(extract_answer(decode_completion(self.tok, ids)).value,
                                       self.problems[i]["gold"])
        now = time.time()
        if now - self.last >= self.every or self.n == len(self.problems):
            self.last = now
            print(f"[progress] {self.n}/{len(self.problems)} answers final after {now - self.t0:.0f} s: "
                  f"{self.correct} correct ({100 * self.correct / self.n:.1f}% of them), "
                  f"mean {self.tokens / self.n:.0f} tokens", file=sys.stderr, flush=True)


def evaluate(model, tok, problems, thinking, max_new, batch_size, temperature=None, seed=0, caps=(), top_k=0,
             top_p=1.0, quantum=None, token_budget=None):
    """Generate one response per problem (greedy unless a temperature is given) and score it.
    Returns (result rows, extra summary fields, generation statistics)."""
    sp = special_ids(tok)
    prompts = [encode_prompt(tok, p["question"], thinking) for p in problems]
    greedy = temperature is None
    tokens, finished, stats = fastgen.generate(model, prompts, max_new, greedy=greedy,
                                               temperature=1.0 if greedy else temperature, batch_size=batch_size,
                                               seed=seed, top_k=top_k, top_p=top_p, stop_ids=sp.stop_ids,
                                               pad_id=sp.pad_id, row_streams=not greedy, quantum=quantum,
                                               token_budget=token_budget, on_complete=Progress(tok, problems))
    rows = []
    for problem, ids, fin in zip(problems, tokens, finished):
        row = score_completion(problem, ids, fin, decode_completion(tok, ids), sp.think_close)
        row["tokens"] = ids                                  # later stages (Medusa data, re-scoring) need the ids
        rows.append(row)
    think = [r["n_think_tokens"] for r in rows if r["n_think_tokens"] is not None]
    extra = dict(by_cap=accuracy_by_cap(tok, problems, tokens, [c for c in caps if c <= max_new]),
                 mean_think_tokens=sum(think) / len(think) if think else None,     # over responses that closed <think>
                 unclosed_think_rate=sum(extract_answer(r["response"]).think_closed is False for r in rows) / len(rows),
                 strict_format_rate=sum(r["strict"] for r in rows) / len(rows))   # answered as "#### <number>"
    return rows, extra, stats


def run_settings(args, protocol: dict):
    """(thinking, max_new, dtype, decoding rule, quantum, overrides) of a run: the protocol line, changed by the
    command-line options. `overrides` names the options that make the run differ from the line; a seed never does
    (a sampled line is run once per seed)."""
    thinking = protocol["thinking"] if args.thinking is None else bool(args.thinking)
    max_new = args.max_new or protocol["max_new_tokens"]
    dtype = args.dtype or protocol["dtype"]
    rule = rule_from_args(args, protocol)                    # the protocol's rule unless --temperature is given
    quantum = args.quantum or protocol.get("quantum")
    overrides = [name for name in ("thinking", "max_new", "dtype", "temperature", "lora")
                 if getattr(args, name) is not None] + ["quantum"] * (quantum != protocol.get("quantum"))
    if args.batch_size and args.batch_size != protocol.get("batch_size"):
        overrides.append("batch_size")                       # float32 rounding, hence near-tie tokens, depend on it
    return thinking, max_new, dtype, rule, quantum, overrides


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help='"base" (original Qwen3-0.6B) or a checkpoint directory')
    ap.add_argument("--subset", choices=["val", "train", "medusa", "test"], help="subset of official train, or test")
    ap.add_argument("--indices-file", help='json {"indices": [...]}: these official-train problems instead of --subset')
    ap.add_argument("--final", action="store_true", help="required with --subset test (final runs only)")
    ap.add_argument("--protocol", choices=["main", "sampled", "fallback"], required=True)
    ap.add_argument("--thinking", type=int, choices=[0, 1], help="override the protocol")
    ap.add_argument("--max-new", type=int, help="override the protocol")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], help="override the protocol")
    ap.add_argument("--temperature", type=float, help="sample at this temperature instead of the protocol's rule")
    ap.add_argument("--seed", type=int, help="sampling seed (default: the first seed of a sampled protocol, else 0)")
    ap.add_argument("--top-k", type=int, default=0, help="with --temperature: keep the k most likely tokens (0 = off)")
    ap.add_argument("--top-p", type=float, default=1.0, help="with --temperature: nucleus sampling (1.0 = off)")
    ap.add_argument("--limit", type=int, help="only the first N problems")
    ap.add_argument("--batch-size", type=int, help="rows per cohort (default: the protocol's batch size)")
    ap.add_argument("--quantum", type=int, help="time slices of this many tokens (default: cohorts run to the end)")
    ap.add_argument("--lora", help="GRPO checkpoint (.pt): apply its LoRA update, unmerged, to --model base")
    ap.add_argument("--vram-gib", type=float, default=7.0, help="GPU memory this process may reserve")
    ap.add_argument("--system", help="label stored in the result file (default: the model name)")
    ap.add_argument("--out", required=True, help="result file (.json)")
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    if (args.subset is None) == (args.indices_file is None):
        ap.error("give exactly one of --subset and --indices-file")
    if args.subset == "test" and not args.final:
        ap.error("--subset test reads the official test split: final runs only, add --final")
    if args.lora and args.model != "base":
        ap.error("--lora applies a checkpoint to the original model: use --model base")
    t0 = time.time()

    with open(REPO_ROOT / "configs" / "eval_protocol.yaml") as f:
        config = yaml.safe_load(f)
    protocol = config[args.protocol]
    thinking, max_new, dtype, rule, quantum, overrides = run_settings(args, protocol)

    if args.indices_file:
        with open(args.indices_file) as f:
            indices = json.load(f)["indices"]
        train = load_gsm8k("train")
        problems = [train[i] for i in (indices[:args.limit] if args.limit else indices)]
        subset = "train-indices:" + os.path.basename(args.indices_file)
    else:
        problems, subset = get_problems(args.subset, args.limit), args.subset

    path = BASE_MODEL if args.model == "base" else args.model
    tok = load_tokenizer()                                   # always the base tokenizer: same prompts for all systems
    model = load_model(path, dtype)
    if args.lora:
        from p2.grpo.lora import inject_lora, load_lora
        ckpt = torch.load(args.lora, map_location="cpu", weights_only=True)
        inject_lora(model, ckpt["config"]["lora_r"], ckpt["config"]["lora_alpha"])
        load_lora(model, ckpt["lora"])
    # Cap this process: a cohort that is too big then fails at the cap (fastgen splits it) instead of filling the card.
    cap = args.vram_gib * 2 ** 30
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / torch.cuda.get_device_properties(0).total_memory))
    # The protocol fixes the batch size (it is part of the numerics, see the module docstring). Runs that override
    # thinking / max_new / dtype fall back to what fits.
    batch_size = args.batch_size or (None if overrides else protocol.get("batch_size"))
    token_budget = None
    if quantum:
        # Time slices: the cache may hold this many token columns (80% of the free memory, as suggest_batch_size
        # budgets it); the batch size is only an upper bound on the rows of a cohort.
        cfg = model.config
        token_bytes = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * model.dtype.itemsize
        token_budget = int(0.8 * (cap - torch.cuda.memory_reserved()) / token_bytes)
        batch_size = batch_size or 64
    if batch_size is None:
        longest_prompt = max(len(encode_prompt(tok, p["question"], thinking)) for p in problems)
        batch_size = fastgen.suggest_batch_size(model, max_new, longest_prompt, cap - torch.cuda.memory_reserved(),
                                                thinking)

    rows, extra, stats = evaluate(model, tok, problems, thinking, max_new, batch_size, rule.temperature, rule.seed,
                                  config["cap_sensitivity"], rule.top_k, rule.top_p, quantum, token_budget)
    meta = dict(system=args.system or args.model, model=path, model_fingerprint=weights_fingerprint(model),
                base_model=BASE_MODEL, base_revision=BASE_REVISION,
                subset=subset, n=len(problems), protocol=args.protocol, overrides=overrides, thinking=thinking,
                max_new_tokens=max_new, dtype=dtype,
                decoding=rule.describe(),                    # "greedy" or "sample T=.. top_k=.. top_p=.. seed=.."
                random_streams=None if rule.greedy else "per problem",
                lora_checkpoint=args.lora, quantum=quantum, token_budget=token_budget,
                batch_size=batch_size, vram_cap_gib=args.vram_gib, prompt_suffix=PROMPT_SUFFIX,
                torch=torch.__version__, transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
                wall_sec=round(time.time() - t0, 1), generation_sec=round(stats["wall_sec"], 1),
                tokens_per_sec=round(stats["tok_per_s"], 1),
                peak_mem_gib=stats["peak_mem_gib"] and round(stats["peak_mem_gib"], 2),      # None without a GPU
                decode_steps=stats["steps"], mean_rows_per_step=round(stats["mean_rows"], 1),
                oom_retries=stats["oom_retries"], argv=sys.argv[1:])
    summary = write_results(args.out, meta, rows, extra)
    print(json.dumps(dict(out=args.out, **summary, tokens_per_sec=meta["tokens_per_sec"],
                          peak_mem_gib=meta["peak_mem_gib"], batch_size=batch_size, wall_sec=meta["wall_sec"])))


if __name__ == "__main__":
    main()

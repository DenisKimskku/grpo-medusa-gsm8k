"""Pre-pass for the problem sampler: how often does the policy solve each training problem?

    python -m p2.grpo.prepass --config configs/grpo_think.yaml --samples 2 --out <dir> [--limit N] [--checkpoint <ckpt>]

The trainer's sampler prefers problems whose group of rollouts is likely to get mixed rewards, but it learns a
problem's solve rate only by visiting it. This script gives it a head start: every training problem (original
wording) is rolled out `samples` times with the base model, or with a LoRA checkpoint, through the trainer's own
generation and reward code (thinking mode, temperature, max_new_tokens and batch size of the config). Written to <dir>:
  outcomes.json            {problem index: [n_seen, n_solved]}: the file the config key `sampler_init` expects
  rollouts_0000.jsonl.gz   ... one file per CHUNK problems, rows as in the trainer's rollout files
  summary.json             pass rate, finished rate, mean length, tokens per second
The run is long on the real model, so it can be interrupted: a chunk whose file exists is not generated again.
"""
import argparse
import gzip
import json
import os
import time
from pathlib import Path

import torch

from p2.common.prompt import encode_prompt
from p2.grpo.lora import load_lora
from p2.grpo.trainer import Trainer, load_config

CHUNK = 256     # problems per rollout file


def prepass(trainer: Trainer, out_dir, samples: int, limit: int = None, checkpoint: str = None,
            chunk: int = CHUNK) -> dict:
    """Roll out the training problems of `trainer` (the first `limit` of them, if given). Returns the summary."""
    cfg, out_dir = trainer.cfg, Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if checkpoint:
        load_lora(trainer.model, torch.load(checkpoint, map_location=trainer.model.device, weights_only=True)["lora"])
    problems = trainer.sampler.problems[:limit]
    rows, new_tokens, seconds = [], 0, 0.0
    for c, start in enumerate(range(0, len(problems), chunk)):
        path = out_dir / f"rollouts_{c:04d}.jsonl.gz"
        owners = [p for p in problems[start:start + chunk] for _ in range(samples)]     # the problem of each rollout
        if not path.exists():
            prompts = [encode_prompt(trainer.tok, p["question"], cfg["thinking"]) for p in owners]
            seed = cfg["seed"] * 1_000_003 + c              # one seed per chunk: a redone chunk comes out the same
            torch.manual_seed(seed)
            t0 = time.time()
            tokens, finished = trainer.generate(prompts, cfg["max_new_tokens"], greedy=False, seed=seed)
            seconds, new_tokens = seconds + time.time() - t0, new_tokens + sum(len(t) for t in tokens)
            with gzip.open(path.with_suffix(".tmp"), "wt") as f:
                for p, t, done in zip(owners, tokens, finished):
                    reward, _ = trainer.reward_fn(t, done, p["gold"])
                    f.write(json.dumps(dict(problem=p["index"], variant=-1, tokens=t, finished=bool(done),
                                            reward=reward)) + "\n")
            os.replace(path.with_suffix(".tmp"), path)      # the file appears only once the chunk is complete
            print(f"chunk {c}: {len(owners)} rollouts, {new_tokens / seconds:.0f} tokens/s so far", flush=True)
        with gzip.open(path, "rt") as f:
            chunk_rows = [json.loads(line) for line in f]
        assert [r["problem"] for r in chunk_rows] == [p["index"] for p in owners], \
            f"{path} was written with other settings: use an empty output directory"
        rows += chunk_rows
    outcomes = {p["index"]: [0, 0] for p in problems}
    for row in rows:
        outcomes[row["problem"]][0] += 1
        outcomes[row["problem"]][1] += row["reward"] > 0                # "solved" as the sampler counts it
    summary = dict(n_problems=len(problems), samples=samples,
                   pass_rate=sum(r["reward"] > 0 for r in rows) / len(rows),
                   finished_rate=sum(r["finished"] for r in rows) / len(rows),
                   mean_len=sum(len(r["tokens"]) for r in rows) / len(rows),
                   tokens_per_s=new_tokens / seconds if seconds else None)     # of the chunks generated in this call
    for name, content in (("outcomes.json", outcomes), ("summary.json", summary)):
        with open(out_dir / name, "w") as f:
            json.dump(content, f)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--checkpoint")
    args = ap.parse_args()
    print(json.dumps(prepass(Trainer(load_config(args.config)), args.out, args.samples, args.limit, args.checkpoint)))

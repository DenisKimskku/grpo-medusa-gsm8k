"""Training of the Medusa heads on cached backbone outputs (see grpo_medusa/medusa/data.py for the cache).

The backbone is frozen and its hidden states are on disk, so training needs only the frozen LM head / embedding
weights and the head parameters. Two things are sized for our machine (8 GB GPU, caches on a hard disk):
  * the logits [rows, 151936] are computed in bf16 and only for `logit_rows` rows of one head at a time;
  * a cache can be larger than the RAM, and rows in fully random order would cost one disk seek each. An epoch
    therefore visits chunks of consecutive rows in random order, reads `pool_batches` batches worth of them into
    memory in one sweep and shuffles inside that pool.

Loss, as in Medusa-1 (Cai et al. 2024):  sum_k decay^k * CE(head k at row j, tokens[j + k]),  decay = 0.8.
Hydra heads (Ankner et al. 2024) get the true previous tokens tokens[j : j + k] (teacher forcing): a proposed path
is accepted only up to its first wrong token, so a head never matters when the tokens before its target are wrong.

Usage:  python -m grpo_medusa.medusa.train --cache <dir> [--cache <dir2>] --model <dir|base> --config configs/medusa_heads.yaml
                                  --out <heads dir>
Writes heads.safetensors + config.json (grpo_medusa/medusa/heads.py), train_log.jsonl and train_metrics.json.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from grpo_medusa.common.constants import BASE_MODEL
from grpo_medusa.common.data import get_problems
from grpo_medusa.common.modelio import load_model, weights_fingerprint
from grpo_medusa.medusa.data import open_cache
from grpo_medusa.medusa.heads import MedusaHeads, count_parameters, save_heads

TOP_C = (1, 4, 16)       # accuracy is reported as "true token among the c most likely tokens of the head"
CHUNK_ROWS = 4096        # consecutive rows that are read from disk together (8 MB of hidden states)


class Rows:
    """The rows of one or more caches seen as a single table (row ids run through the caches in order)."""

    def __init__(self, caches: list):
        self.caches = caches
        self.starts = np.cumsum([0] + [len(c.tokens) for c in caches])          # first row id of every cache
        self.tokens = np.concatenate([c.tokens for c in caches]).astype(np.int64)
        seq_end = np.concatenate([np.repeat(c.offsets[1:], np.diff(c.offsets)) + s
                                  for c, s in zip(caches, self.starts)])
        # Tokens that follow row r inside its own sequence: head k has a target at row r only if left[r] >= k.
        self.left = seq_end - 1 - np.arange(len(self.tokens))

    def hidden(self, rows: np.ndarray) -> np.ndarray:
        """Hidden states [len(rows), d] (float16) of the sorted row ids `rows`."""
        return np.concatenate([c.hidden[rows[(rows >= a) & (rows < b)] - a]
                               for c, a, b in zip(self.caches, self.starts, self.starts[1:])])

    def batch(self, hidden: np.ndarray, rows: np.ndarray, n_heads: int, device) -> tuple:
        """Tensors for the hidden states of `rows`: hidden [B, d] float32, window [B, K + 1] and left [B].
        window[:, k] is the token k places after the row's own token, so head k has prev_tokens = window[:, :k] and
        target = window[:, k] (meaningless where left < k: those entries are masked by the caller)."""
        ahead = np.minimum(rows[:, None] + np.arange(n_heads + 1), len(self.tokens) - 1)
        return (torch.from_numpy(hidden).to(device).float(), torch.from_numpy(self.tokens[ahead]).to(device),
                torch.from_numpy(self.left[rows]).to(device))


def split_rows(caches: list, holdout: float, rng) -> tuple:
    """Row ids for training and for monitoring. Whole problems are held out (every sequence of `holdout` of the
    problem ids), so a rephrased version of a monitored question is never trained on."""
    ids = np.array([i for c in caches for i in c.meta["ids"]])                  # problem id of every sequence
    lengths = np.concatenate([np.diff(c.offsets) for c in caches])
    problems = np.unique(ids)
    held = rng.permutation(problems)[:max(1, round(holdout * len(problems)))]
    is_held = np.repeat(np.isin(ids, held), lengths)
    return np.flatnonzero(~is_held), np.flatnonzero(is_held)


def epoch_pools(rows: np.ndarray, pool_rows: int, rng, chunk_rows: int = CHUNK_ROWS) -> list:
    """One epoch as a list of pools: sorted row ids, `pool_rows` per pool (the last pool may be shorter). The chunks
    of consecutive rows are shuffled, so a pool mixes many places of the cache and is still read in a few sweeps."""
    chunks = np.array_split(rows, max(1, len(rows) // chunk_rows))
    order = np.concatenate([chunks[i] for i in rng.permutation(len(chunks))])
    return [np.sort(order[i:i + pool_rows]) for i in range(0, len(order), pool_rows)]


def autocast(device):
    """bf16 on a GPU (halves the logits tensor, the usual mixed-precision trade); plain float32 on the CPU."""
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def train_step(heads: MedusaHeads, hidden, window, left, decay: float, logit_rows: int) -> list:
    """Accumulates the gradient of sum_k decay^k * CE_k for one batch (see Rows.batch); returns [CE_1, .., CE_K].
    The heads share no trainable parameter and Adam divides every step by the running size of the gradient, so the
    factor decay^k acts only through Adam's epsilon (while gradients are tiny, i.e. in the first steps). It is kept
    because it is part of the Medusa-1 objective."""
    losses = []
    for k in range(1, heads.n_heads + 1):
        valid = (left >= k).nonzero().squeeze(1)
        ce = 0.0
        # Back-propagating after every `logit_rows` rows of one head frees their [rows, 151936] logits (and the
        # softmax gradients of the same size) before the next piece is computed; the gradients simply add up.
        for part in valid.split(logit_rows):
            with autocast(hidden.device):
                logits = heads.head_logits(k, hidden[part], window[part, :k])
            loss = F.cross_entropy(logits.float(), window[part, k], reduction="sum") / max(len(valid), 1)
            (decay ** k * loss).backward()
            ce += loss.item()
        losses.append(ce)
    return losses


@torch.no_grad()
def accuracy(heads: MedusaHeads, data: Rows, rows: np.ndarray, batch_rows: int = 1024) -> list:
    """Per head: number of rows with a target, cross-entropy and top-1/4/16 accuracy (hydra: true previous tokens)."""
    device = heads.lm_head.device
    measures = ["loss"] + [f"top{c}" for c in TOP_C]
    table = [dict(head=k, n=0, **dict.fromkeys(measures, 0.0)) for k in range(1, heads.n_heads + 1)]
    for i in range(0, len(rows), batch_rows):
        part = rows[i:i + batch_rows]
        hidden, window, left = data.batch(data.hidden(part), part, heads.n_heads, device)
        for entry in table:
            k = entry["head"]
            valid = left >= k
            target = window[valid, k]
            with autocast(device):
                logits = heads.head_logits(k, hidden[valid], window[valid, :k])
            ranked = logits.topk(max(TOP_C)).indices == target[:, None]         # [rows, 16]: True where the target is
            entry["n"] += len(target)
            entry["loss"] += F.cross_entropy(logits.float(), target, reduction="sum").item()
            for c in TOP_C:
                entry[f"top{c}"] += ranked[:, :c].sum().item()
    for entry in table:                                                         # sums -> means
        for m in measures:
            entry[m] /= max(entry["n"], 1)
    return table


def evaluate_heads(heads: MedusaHeads, cache) -> list:
    """Accuracy table of the heads on every row of one cache, e.g. the validation cache."""
    return accuracy(heads, Rows([cache]), np.arange(len(cache.tokens)))


def learning_rate(step: int, total: int, warmup: int, peak: float) -> float:
    """Linear warm-up to `peak`, then half a cosine down to zero at the last step."""
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def train_heads(caches: list, lm_head: torch.Tensor, emb: torch.Tensor, config: dict, out_dir: str,
                device: str = "cpu") -> tuple:
    """caches: HiddenCache objects of one backbone; lm_head / emb: its frozen weights [V, d]; config: the "heads" and
    "train" sections of configs/medusa_heads.yaml and configs/ablations/medusa1_heads.yaml. Returns (heads, final metrics)."""
    hp, device = config["train"], torch.device(device)
    for c in caches:
        assert set(c.meta["subsets"]) <= {"train", "medusa"}, "course rule: no head training on held-out problems"
    assert len({c.meta["fingerprint"] for c in caches}) == 1, "the caches come from different backbones"
    torch.manual_seed(hp["seed"])                      # head initialisation
    rng = np.random.default_rng(hp["seed"])            # held-out problems and row order
    # The frozen weights are copied to the device once, in the dtype the logits are computed in (bf16 on a GPU:
    # 311 MB instead of 622 MB). With tied weights (Qwen3) the LM head and the embedding stay one tensor.
    frozen_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    lm = lm_head.to(device, frozen_dtype)
    heads = MedusaHeads(config["heads"], lm, lm if emb is lm_head else emb.to(device, frozen_dtype)).to(device)
    opt = torch.optim.AdamW(heads.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])

    data = Rows(caches)
    train_rows, held_rows = split_rows(caches, hp["holdout"], rng)
    total = hp["epochs"] * math.ceil(len(train_rows) / hp["batch_rows"])
    os.makedirs(out_dir, exist_ok=True)
    step, t0 = 0, time.time()
    with open(os.path.join(out_dir, "train_log.jsonl"), "w") as log:
        def record(**entry):
            log.write(json.dumps(dict(step=step, seconds=round(time.time() - t0, 1), **entry)) + "\n")
            log.flush()
            return entry

        last = record(heldout=accuracy(heads, data, held_rows))                 # untrained heads = the base head
        for epoch in range(hp["epochs"]):
            for pool in epoch_pools(train_rows, hp["pool_batches"] * hp["batch_rows"], rng):
                pool_hidden = data.hidden(pool)        # one sweep over the disk; the batches below come from memory
                order = rng.permutation(len(pool))
                for i in range(0, len(pool), hp["batch_rows"]):
                    pick = order[i:i + hp["batch_rows"]]
                    lr = learning_rate(step, total, hp["warmup_steps"], hp["lr"])
                    for group in opt.param_groups:
                        group["lr"] = lr
                    losses = train_step(heads, *data.batch(pool_hidden[pick], pool[pick], heads.n_heads, device),
                                        hp["decay"], hp["logit_rows"])
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    step += 1
                    if step % hp["log_every"] == 0:
                        record(epoch=epoch, lr=lr, loss=losses)
            last = record(epoch=epoch + 1, heldout=accuracy(heads, data, held_rows))

    save_heads(heads, out_dir)
    metrics = dict(heldout=last["heldout"], parameters_per_head=count_parameters(heads),
                   train_rows=len(train_rows), heldout_rows=len(held_rows), steps=step,
                   seconds=round(time.time() - t0, 1), config=config,
                   caches=[{k: c.meta[k] for k in ("model", "fingerprint", "subsets", "n_seqs", "N_total")}
                           for c in caches])
    with open(os.path.join(out_dir, "train_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    return heads, metrics


def main():
    ap = argparse.ArgumentParser(description="Train Medusa heads on hidden-state caches.")
    ap.add_argument("--cache", action="append", required=True, help="cache directory (repeatable)")
    ap.add_argument("--model", default="base", help="backbone the caches were built from: directory or 'base'")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, help="output folder for the heads (the submitted medusa/ folder)")
    args = ap.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    caches = [open_cache(path) for path in args.cache]
    # A cache can be older than the split file: every sequence must come from a problem the split allows today.
    allowed = {p["id"] for subset in ("train", "medusa") for p in get_problems(subset)}
    assert all(set(c.meta["ids"]) <= allowed for c in caches), "course rule: no head training on held-out problems"
    # The backbone stays on the CPU: it is loaded only to read its LM head / embedding weights.
    model = load_model(BASE_MODEL if args.model == "base" else args.model, "float32", "cpu")
    assert weights_fingerprint(model) == caches[0].meta["fingerprint"], "the caches were built from another backbone"
    _, metrics = train_heads(caches, model.lm_head.weight, model.get_input_embeddings().weight, config, args.out,
                             "cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps(metrics["heldout"], indent=1))


if __name__ == "__main__":
    main()

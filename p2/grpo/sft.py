"""Optional SFT warm start before GRPO: imitate correct teacher completions (distillation on hard targets).

    python -m p2.grpo.sft --results $R/teacher/train.json [--results ...] --out $R/<name> [--init <ckpt.pt>]
    GRPO from it: config key `init_lora: $R/<name>/checkpoints/epoch_02.pt` (same lora_r / lora_alpha)

Teacher result files: p2.eval.run_eval with a larger Qwen3 model on our "train" subset. Qwen3 models share tokenizer
and chat template, so the teacher's generated ids are the targets as they are, after the student's own prompt ids
(encode_prompt, in the thinking mode of the teacher run): nothing is decoded and re-tokenized. Only correct, finished
completions of problems we may train on are kept; held-out problems stop the command (select_traces).
The loss is the mean negative log-likelihood (temperature 1) of the teacher's tokens over all tokens of an optimizer
step, computed by the GRPO code (sft_step), not by new loss code. Checkpoints have the GRPO trainer's layout, so
p2.grpo.export and the trainer's init_lora read them unchanged.
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch

from p2.common.constants import BASE_MODEL
from p2.common.data import load_gsm8k, load_split
from p2.common.modelio import load_model, load_tokenizer
from p2.common.prompt import encode_prompt, special_ids
from p2.common.results import read_results
from p2.grpo.lora import inject_lora, load_lora, lora_state_dict
from p2.grpo.objective import accumulate_gradients, build_microbatches, token_logprobs
from p2.grpo.trainer import append_jsonl, atomic_save

WARMUP_STEPS, FINAL_LR_FRACTION, CHUNK = 20, 0.1, 1024


def select_traces(paths: list, subsets=("train",), shortest: bool = False) -> list:
    """Teacher result files -> [dict(id, index, thinking, tokens)] that may be trained on.

    Every row is checked BEFORE any filtering: one row of a held-out problem (our "val" or "excluded" subsets, the
    official test split) or with an id we cannot place exits with an error, because such a file should not exist
    in a training pipeline at all. Rows of our other subsets that are not in `subsets` (e.g. "medusa") are dropped.
    shortest=True keeps one trace per problem, the one with the fewest tokens (ties: the later file wins)."""
    split = load_split()
    held_out = set(split["val"]) | {e["index"] for e in split["excluded"]}
    known = held_out | set(split["train"]) | set(split["medusa"])
    allowed = {i for name in subsets for i in split[name]}
    kept, counts = [], dict(rows=0, incorrect_or_unfinished=0, other_subset=0)
    for path in paths:
        data = read_results(path)
        thinking = data["meta"]["thinking"]                 # the student prompt must match the teacher's mode
        for row in data["results"]:
            match = re.fullmatch(r"gsm8k-train-(\d+)", row["id"])
            index = int(match.group(1)) if match else None
            if index is None or index in held_out or index not in known:
                raise SystemExit(f"refusing {path}: row {row['id']!r} is held out (val / excluded / test) or unknown")
            counts["rows"] += 1
            if not (row["correct"] is True and row["finished"] is True):
                counts["incorrect_or_unfinished"] += 1
            elif index not in allowed:
                counts["other_subset"] += 1
            else:
                kept.append(dict(id=row["id"], index=index, thinking=bool(thinking), tokens=list(row["tokens"])))
    if shortest:        # longest first, so the shortest trace of a problem is the one its dict entry ends with
        kept = list({t["id"]: t for t in sorted(kept, key=lambda t: -len(t["tokens"]))}.values())
    print(f"teacher rows: {counts}, kept {len(kept)}", flush=True)
    return kept


def build_sequences(tok, traces: list, max_len: int) -> tuple:
    """traces -> (traces kept, [(student prompt ids, teacher ids, 1.0)]): the (prompt, completion, advantage)
    triples of GRPO. Sequences longer than max_len are dropped (counted), not cut: a cut trace would teach the model
    to stop in mid-solution."""
    questions = load_gsm8k("train")
    pairs = [(t, (encode_prompt(tok, questions[t["index"]]["question"], t["thinking"]), t["tokens"], 1.0))
             for t in traces]
    pairs = [(t, s) for t, s in pairs if len(s[0]) + len(s[1]) <= max_len]
    print(f"{len(traces) - len(pairs)} sequences longer than {max_len} tokens dropped", flush=True)
    return [t for t, _ in pairs], [s for _, s in pairs]


def learning_rate(cfg: dict, step: int, total: int) -> float:
    """Linear warm-up over WARMUP_STEPS, then cosine from lr down to FINAL_LR_FRACTION * lr at the last step."""
    if step <= WARMUP_STEPS:
        return cfg["lr"] * step / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, total - WARMUP_STEPS)
    return cfg["lr"] * (FINAL_LR_FRACTION + (1 - FINAL_LR_FRACTION) * 0.5 * (1 + math.cos(math.pi * progress)))


def sft_step(model, batch: list, cfg: dict, pad_id: int) -> tuple:
    """Accumulate the gradient of the token-mean NLL of `batch` into the LoRA .grad -> (loss, n_tokens).

    GRPO with advantage 1, beta = 0 and no old log-probs: the ratio pi / pi_old is exactly 1, inside the clip range,
    so the gradient is -sum_t w_t grad log pi(o_t), w_t = 1 / n_tokens. That pass records the ratio, not the
    log-probs: the logged NLL comes from one extra no-grad pass (a forward, ~25% more compute per step)."""
    n_tokens = sum(len(gen) for _, gen, _ in batch)
    batches = build_microbatches(batch, len(batch), n_tokens, cfg["max_tokens_per_microbatch"], "token", pad_id,
                                 model.device)
    loss = -sum(float((token_logprobs(model, mb, 1.0, CHUNK) * mb.weight).sum()) for mb in batches)
    for mb in batches:
        accumulate_gradients(model, mb, temperature=1.0, clip_eps=0.2, beta=0.0, chunk=CHUNK)
    return loss, n_tokens


def train(cfg: dict, sequences: list, model, run_dir: Path, pad_id: int) -> list:
    """SFT of base model + fresh LoRA (or the LoRA of cfg["init"]) -> checkpoint paths, one per epoch.
    Hyper-parameters mirror the GRPO trainer (AdamW without weight decay, clip 1.0, gradient checkpointing)."""
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    params = inject_lora(model, cfg["lora_r"], cfg["lora_alpha"], cfg["seed"])
    if cfg["init"]:     # continue from a GRPO (or SFT) model: same rank (else load fails) and same scale alpha / r
        ckpt = torch.load(cfg["init"], map_location=model.device, weights_only=True)
        assert ckpt["config"]["lora_alpha"] / ckpt["config"]["lora_r"] == cfg["lora_alpha"] / cfg["lora_r"]
        load_lora(model, ckpt["lora"])
    model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    per_epoch = math.ceil(len(sequences) / cfg["batch_sequences"])
    total, step, saved = cfg["epochs"] * per_epoch, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        order = np.random.default_rng([cfg["seed"], epoch]).permutation(len(sequences))     # a function of the seed
        for b in range(per_epoch):
            t0, step = time.time(), step + 1
            lr = learning_rate(cfg, step, total)
            for group in optimizer.param_groups:
                group["lr"] = lr
            batch = [sequences[i] for i in order[b * cfg["batch_sequences"]:(b + 1) * cfg["batch_sequences"]]]
            loss, n_tokens = sft_step(model, batch, cfg, pad_id)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if math.isfinite(grad_norm):        # as in the trainer: a non-finite gradient skips the step
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            row = dict(step=step, epoch=epoch, loss=loss, tokens=n_tokens, lr=lr, grad_norm=grad_norm,
                       seconds=round(time.time() - t0, 2))
            append_jsonl(run_dir / "train_log.jsonl", row)
            print(json.dumps(row), flush=True)
        # The GRPO checkpoint layout (sampler None: no problem statistics; best_val -1: no validation here).
        path = run_dir / "checkpoints" / f"epoch_{epoch:02d}.pt"
        atomic_save(dict(iteration=step, config=cfg, lora=lora_state_dict(model), optimizer=optimizer.state_dict(),
                         sampler=None, best_val=-1.0), path)
        saved.append(path)
    return saved


def main(argv=None, model=None):
    """Command line; `model` (a tiny float32 model) replaces Qwen3-0.6B in tests."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", action="append", required=True, help="teacher result file (repeatable)")
    ap.add_argument("--out", required=True, help="run directory: train_log.jsonl, data.json, checkpoints/")
    ap.add_argument("--init", help="trainer checkpoint whose LoRA is the starting point (default: fresh LoRA)")
    for name, kind, default in (("epochs", int, 2), ("lr", float, 1e-5), ("lora-r", int, 32), ("lora-alpha", float, 64),
                                ("max-tokens-per-microbatch", int, 12000), ("seed", int, 0)):
        ap.add_argument("--" + name, type=kind, default=default)
    ap.add_argument("--batch-sequences", type=int, default=32, help="sequences per optimizer step")
    ap.add_argument("--max-len", type=int, default=4096, help="longer prompt + completion sequences are dropped")
    ap.add_argument("--subset-check", nargs="+", choices=["train", "medusa"], default=["train"],
                    help="our subsets whose problems may be trained on (val / excluded / test always refuse)")
    ap.add_argument("--shortest-per-problem", action="store_true", help="one trace per problem: the shortest")
    cfg = vars(ap.parse_args(argv))
    out = Path(cfg["out"])
    assert not (out / "train_log.jsonl").exists(), f"{out} already holds a run: use another --out"
    traces = select_traces(cfg["results"], cfg["subset_check"], cfg["shortest_per_problem"])     # may refuse
    tok = load_tokenizer()
    traces, sequences = build_sequences(tok, traces, cfg["max_len"])
    assert sequences, "no training sequences left"
    if model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = load_model(BASE_MODEL, "bfloat16" if device == "cuda" else "float32", device)
    assert max(max(gen) for _, gen, _ in sequences) < model.get_input_embeddings().num_embeddings, "foreign token ids"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "data.json", "w") as f:     # what the report has to state about the teacher data
        json.dump(dict(results=cfg["results"], n_sequences=len(sequences), n_problems=len({t["id"] for t in traces}),
                       n_tokens=sum(len(gen) for _, gen, _ in sequences), ids=sorted({t["id"] for t in traces})), f)
    return train(cfg, sequences, model, out, special_ids(tok).pad_id)


if __name__ == "__main__":
    main()

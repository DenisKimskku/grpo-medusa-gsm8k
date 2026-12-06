"""GPU checks of p2/common/fastgen.py on the real model. Uses problems of the official TRAIN split only.

  python scripts/check_fastgen.py identity --indices-file dev.json --n 32 --max-new 512
      float32 greedy: fastgen (one cohort / cohorts of 7 / lean=False) against model.generate, token by token;
      for every row that differs: the position and the logits of the two candidate tokens
  python scripts/check_fastgen.py bench --indices-file dev.json --n 300 --dtype bfloat16 --temperature 0.8 \
      --max-new 1536 --batch-size 64
      throughput and peak memory (omit --temperature for greedy decoding)

dev.json: {"indices": [...]} into the official train split.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # see the fastgen module docstring
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from p2.common import fastgen
from p2.common.data import load_gsm8k
from p2.common.modelio import load_model, load_tokenizer
from p2.common.prompt import encode_prompt, special_ids


def hf_greedy(model, prompts, max_new, sp, batch=16):
    """model.generate(do_sample=False) on left-padded batches of 16 rows (its cache does not shrink, more rows do not
    fit next to the float32 model); generated ids per row, cut after the stop token."""
    rows = []
    for i in range(0, len(prompts), batch):
        chunk = prompts[i:i + batch]
        width = max(map(len, chunk))
        ids = torch.full((len(chunk), width), sp.pad_id)
        att = torch.zeros_like(ids)
        for r, p in enumerate(chunk):
            ids[r, width - len(p):] = torch.tensor(p)
            att[r, width - len(p):] = 1
        out = model.generate(input_ids=ids.to(model.device), attention_mask=att.to(model.device), do_sample=False,
                             max_new_tokens=max_new, pad_token_id=sp.pad_id, eos_token_id=list(sp.stop_ids))
        for row in out[:, width:].tolist():
            cut = next((j + 1 for j, t in enumerate(row) if t in sp.stop_ids), len(row))
            rows.append(row[:cut])
    return rows


@torch.no_grad()
def logit_gap(model, prompt, prefix, a, b):
    """Logits of two candidate tokens after prompt + prefix (plain forward of one unpadded row) and the top two."""
    logits = model(input_ids=torch.tensor([prompt + prefix], device=model.device)).logits[0, -1].float()
    return dict(logit_fastgen=logits[a].item(), logit_generate=logits[b].item(), top2=logits.topk(2).values.tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["identity", "bench"])
    ap.add_argument("--indices-file", required=True)
    ap.add_argument("--n", type=int, default=24, help="number of problems")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=24, help="bench only")
    ap.add_argument("--temperature", type=float, help="bench only: sample at this temperature")
    ap.add_argument("--vram-gib", type=float, default=7.0, help="GPU memory this process may reserve")
    args = ap.parse_args()

    train = load_gsm8k("train")
    with open(args.indices_file) as f:
        problems = [train[i] for i in json.load(f)["indices"][:args.n]]
    tok, model = load_tokenizer(), load_model(dtype=args.dtype)
    sp = special_ids(tok)
    prompts = [encode_prompt(tok, p["question"], thinking=True) for p in problems]
    stop = dict(stop_ids=sp.stop_ids, pad_id=sp.pad_id)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_gib * 2 ** 30 / total))
    torch.cuda.reset_peak_memory_stats()

    if args.mode == "bench":
        tokens, finished, stats = fastgen.generate(model, prompts, args.max_new, greedy=args.temperature is None,
                                                   temperature=args.temperature or 1.0, batch_size=args.batch_size,
                                                   **stop)
        stats = {k: round(v, 2) if isinstance(v, float) else v for k, v in stats.items()}
        print(json.dumps(dict(dtype=args.dtype, temperature=args.temperature, n=len(prompts), max_new=args.max_new,
                              batch_size=args.batch_size, finished=sum(finished),
                              peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), **stats)))
        return

    reference = hf_greedy(model, prompts, args.max_new, sp)
    lengths = [len(p) for p in prompts]
    print(f"reference model.generate: {len(reference)} rows, {sum(map(len, reference))} tokens, prompt lengths "
          f"{min(lengths)}..{max(lengths)}, output lengths {min(map(len, reference))}..{max(map(len, reference))}")
    for name, options in (("lean, one cohort", dict(batch_size=len(prompts))),
                          ("lean, cohorts of 7", dict(batch_size=7)),
                          ("lean=False (HF modules + HF cache)", dict(batch_size=len(prompts), lean=False))):
        tokens, finished, stats = fastgen.generate(model, prompts, args.max_new, greedy=True, **options, **stop)
        same = sum(a == b for a, b in zip(tokens, reference))
        print(f"{name}: {same}/{len(reference)} rows identical, {sum(map(len, tokens))} tokens, "
              f"finished flags correct: {finished == [r[-1] in sp.stop_ids for r in reference]}, "
              f"{stats['tok_per_s']:.0f} tok/s")
        for i, (a, b) in enumerate(zip(tokens, reference)):
            if a != b:
                pos = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                gap = logit_gap(model, prompts[i], a[:pos], a[pos], b[pos]) if pos < min(len(a), len(b)) else None
                print(f"   row {i}: first difference at generated token {pos} "
                      f"(fastgen {len(a)} tokens, generate {len(b)}): {gap}")


if __name__ == "__main__":
    main()

# GRPO and Lossless Medusa Decoding for Qwen3-0.6B on GSM8K

> Final project of *Advanced Topics in Large Language Models*, Fall 2026, Sungkyunkwan University, taught by
> Prof. Kyuhong Shim.

The project has two stages, each built for a single 8 GB GPU (RTX 3070):

1. **Stage 1: reasoning with GRPO.** `Qwen/Qwen3-0.6B` is fine-tuned on GSM8K with a GRPO implementation written
   from scratch in plain PyTorch, using LoRA adapters on every attention and MLP projection. There is no TRL, PEFT or
   Liger code.
2. **Stage 2: speculative decoding with Medusa.** Future-token heads are trained on the frozen Stage 1 model. A
   candidate is accepted only when it equals the token that the evaluation's own decoding rule would pick. The output
   therefore equals autoregressive (AR) decoding under the same seed, sampling included.

## Results

Complete GSM8K test set (1,319 problems). Thinking mode, sampled at temperature 0.6, top-k 20 and top-p 0.95, with an
8,192-token cap, float32 and one response per problem:

| System | Accuracy (%) | ρ (%) | Mean tokens | S_calls |
|---|---:|---:|---:|---:|
| Qwen3-0.6B, original | 77.56 | – | 1,507 | – |
| **GRPO (AR)** | **81.20** | – | 1,854 | 1.00 |
| **GRPO + Medusa** | 80.44 | 99.77 | 1,852 | **1.134** |

- **AR rows** give the mean over seeds 17, 18 and 19:
  - original model: 78.01 / 76.35 / 78.32
  - GRPO: 80.44 / 81.12 / 82.03
- **GRPO's gain** is +3.6 points, with a 95% paired bootstrap interval of [+2.4, +4.9].
- **The Medusa row** is seed 17. The AR run of seed 17 also scores 80.44%, and 5 of the 1,319 outputs differ from it
  because of float32 rounding.
- **What ρ measures.** ρ = ΣK_r / Σγ_r counts accepted tokens over the depth actually proposed in each round. The
  submitted policy is a chain over 3 heads behind a confidence gate of 0.9995. It proposes a token in only 11.9% of
  rounds, so ρ is high while the reduction in backbone calls is modest. S_calls is AR target calls divided by Medusa
  target calls: 13% fewer calls, a count rather than a wall-clock speedup. If γ_r were fixed at 3, ρ would be 4.5%.

Every checkpoint, threshold and policy was chosen on our own validation split of the official *train* split. The test
split was read only by the final runs. The full write-up is [docs/report/report.pdf](docs/report/report.pdf).
It is the submitted report, so the module and config paths in it refer to the layout before this refactor: `p2.*` is
now `grpo_medusa.*`, and the config names are listed in the table below.

## Method in brief

**Evaluation protocol first.** One prompt, one parser (`grpo_medusa.common.answer`) and one decoding rule
(`grpo_medusa.common.rule`) are used for every system. The protocol lines are in
[`configs/eval_protocol.yaml`](configs/eval_protocol.yaml) and were fixed before any test-split run. Under the sampled
line, token t of a problem is drawn with a uniform number fixed by (seed, prompt, t). A run therefore depends only on
the model, the seed and the problem. It does not depend on the batch or on the time-slicing.

**Data split** (`splits/split_v1.json`). The official train split is divided into train (5,153 problems), Medusa
(1,000) and validation (1,200). Another 120 problems are excluded because they are near-copies of official test
problems (TF-IDF or MiniLM cosine). Near-duplicate clusters are never split across subsets. MetaMathQA rewordings are
used only for problems in our train and Medusa subsets.

**GRPO (recipe B, [`configs/grpo.yaml`](configs/grpo.yaml)):**
- LoRA with r = 32 and α = 64 (20.2 M trainable parameters).
- 8 problems × 16 rollouts per iteration, with rollouts sampled the way the model is evaluated, at most 8,192 tokens.
- Dr. GRPO advantages (r − mean), token-level length normalisation, no KL term, lr 3e-6.
- A problem sampler that prefers groups likely to get mixed rewards.
- The submitted model is iteration 160, chosen by the 3-seed validation mean (`scripts/freeze_check.py`).

**Fast decoding on 8 GB** (`grpo_medusa.common.fastgen`). The hand-written generation loop:
- evicts finished rows and keeps the KV cache in a slab, updated in place;
- runs grouped-query attention without copies and pauses long answers in time slices;
- applies LoRA unmerged.

At batch 64 it is about 4× faster than `model.generate`, and its greedy float32 output is token-identical.

**Medusa (Stage 2):**
- Three Hydra-style heads ([`configs/medusa_heads.yaml`](configs/medusa_heads.yaml)): head k reads the hidden state and
  the embeddings of the k previous candidate tokens.
- The heads are trained on the frozen model's own sampled outputs.
- The backbone checks the whole candidate tree in one pass with a 4D tree-attention mask.
- An offline simulator (`grpo_medusa.medusa.simulate`) sweeps policies on a validation cache, and
  `scripts/select_policy.py` applies the selection rule that was agreed before the sweep.

## Layout

```
src/grpo_medusa/
  common/   prompt, answer parser, GSM8K access, protocol file, decoding rule, model loading, result files,
            fast batched generation loop (fastgen.py), tiny random model for tests
  data/     split builder, near-duplicate detection, leak check, MetaMathQA rewordings
  eval/     evaluation command (run_eval) and paired comparison with a bootstrap interval
  grpo/     Stage 1: LoRA, GRPO objective, problem sampler, trainer, SFT baseline, export of the merged model
  medusa/   Stage 2: heads, hidden-state cache, head training, candidate policy, speculative decoder,
            offline simulator, acceptance metrics
configs/    protocol and the submitted system; configs/ablations/ holds the compared variants
scripts/    selection rules (freeze_check, select_policy), seed table, sampler start values, fastgen GPU checks
splits/     split indices (split_v1.json)
tests/      CPU unit tests on a tiny random model
docs/report/  report source, figure script and PDF
```

| Config | Used for |
|---|---|
| `configs/eval_protocol.yaml` | the `main`, `sampled` and `fallback` protocol lines |
| `configs/grpo.yaml` | Stage 1, recipe B (submitted); run directory `runs/grpo_think_long` |
| `configs/sampler_init.json` | problem-sampler start values from recipe A's rollouts |
| `configs/medusa_heads.yaml` | Stage 2 heads (Hydra, 3 heads) |
| `configs/policy.yaml` | submitted decoding policy (gated chain over 3 heads) |
| `configs/policy_sweep.yaml` | validation sweep that `policy.yaml` was selected from |
| `configs/ablations/grpo_recipe_a.yaml` | recipe A (greedy line, 1,536-token rollouts) |
| `configs/ablations/grpo_nothink.yaml` | non-thinking GRPO (fallback line) |
| `configs/ablations/medusa1_heads.yaml` | Medusa-1 heads (independent MLPs) |
| `configs/ablations/policy_chain.yaml`, `policy_grid.yaml`, `pilot/` | plain chain, pilot sweeps |

## Setup

```bash
python -m venv .venv && . .venv/bin/activate        # Python 3.10
pip install -r requirements.txt                     # exact versions of the reported runs (CUDA 12.1 wheels)
pip install -e .
export ARTIFACTS_DIR=/path/for/checkpoints/and/logs # default: ./artifacts
```

Run every command from the repository root. Below, `A=$ARTIFACTS_DIR` and `R=$A/runs`.

## Reproducing the submitted system

```bash
S1=$A/exports/grpo_think_long_it160; M=$A/medusa/grpo_think_long_it160
RULE="--temperature 0.6 --top-k 20 --top-p 0.95 --seed 17"

# Data (the split and the sampler start values are shipped; these rebuild or check them)
python -m grpo_medusa.data.make_split          # splits/split_v1.json
python -m grpo_medusa.data.metamath            # $A/data/rephrased_v1.jsonl
python -m grpo_medusa.data.leakcheck           # fails if a training question is close to a validation or test question

# Stage 1: GRPO, export, validation under the sampled line
python -m grpo_medusa.grpo.trainer --config configs/grpo.yaml [--resume]
python -m grpo_medusa.grpo.export --checkpoint $R/grpo_think_long/checkpoints/iter_000160.pt --out $S1
for s in 17 18 19; do
  python -m grpo_medusa.eval.run_eval --model base --subset val --protocol sampled --seed $s --out $R/val/sampled/base_s$s.json
  python -m grpo_medusa.eval.run_eval --model $S1  --subset val --protocol sampled --seed $s --out $R/val/sampled/grpo_think_long_it160_s$s.json
done
python scripts/seed_table.py $R/val/sampled base grpo_think_long_it160

# Stage 2: training sequences, heads, policy sweep and selection
python -m grpo_medusa.medusa.data --model $S1 --subset medusa --subset train --thinking 1 --max-new 8192 --batch-size 20 \
       $RULE --quantum 256 --gen-token-budget 20000 --out $M/cache_train
python -m grpo_medusa.medusa.data --model $S1 --subset val --thinking 1 --max-new 8192 $RULE \
       --from-results $R/val/sampled/grpo_think_long_it160_s17.json --out $M/cache_val
python -m grpo_medusa.medusa.train --cache $M/cache_train --model $S1 --config configs/medusa_heads.yaml --out $M/heads
python -m grpo_medusa.medusa.simulate --cache $M/cache_val --heads $M/heads --model $S1 \
       --policies configs/policy_sweep.yaml --out $M/sweep.json --limit 600
python scripts/select_policy.py $M/sweep.json configs/policy.yaml

# Final test runs
for s in 17 18 19; do
  python -m grpo_medusa.eval.run_eval --model base --subset test --final --protocol sampled --seed $s --out $R/test/baseline_s$s.json
  python -m grpo_medusa.eval.run_eval --model $S1  --subset test --final --protocol sampled --seed $s --out $R/test/stage1_s$s.json
done
python -m grpo_medusa.medusa.decode --model $S1 --heads $M/heads --policy configs/policy.yaml --subset test --final \
       --protocol sampled --seed 17 --ar-results $R/test/stage1_s17.json --out $R/test/stage2_s17.json [--shard i/n]
```

Notes on the commands:
- **`run_eval`** writes one result file per run, with a meta block, a summary and one row per problem. Options that
  depart from the protocol line (`--max-new`, `--dtype`, `--quantum`, `--lora`, …) are recorded as `overrides`.
- **`grpo_medusa.eval.compare a.json b.json`** gives the paired difference between two runs with a 95% interval.
- **`decode`** also writes a per-round log (`<out>.rounds.jsonl.gz`) and reports ρ, ρ_j, target calls and S_calls.
  With `--ar-results` it also reports agreement with the AR run.
- **Memory.** At 8,192 tokens one float32 decoding process needs up to about 5.5 GB, so `--shard i/n` splits a test
  run across GPUs.
- **Other variants** use the same commands with the configs in `configs/ablations/`, for example
  `--config configs/ablations/grpo_recipe_a.yaml` or the greedy `--protocol main`.

## Tests

```bash
python -m pytest -q        # CPU only, a few minutes; needs the cached Qwen3 tokenizer and openai/gsm8k
```

The tests use a tiny random model. Among other things they check:
- the GRPO objective and gradients against direct computations;
- LoRA merge and export;
- the generation loop against `model.generate`;
- that the speculative decoder reproduces AR decoding under the greedy and sampled rules;
- the simulator against the real decoder;
- the evaluation and decoding command lines.

## Acknowledgements

The code was written with an AI coding assistant (Claude Code) under the author's direction. The report's
references cover GRPO, Dr. GRPO, LoRA, Medusa and Hydra.

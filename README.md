# Final project: math reasoning (GRPO) and speculative decoding (Medusa) on Qwen3-0.6B

Stage 1 fine-tunes `Qwen/Qwen3-0.6B` with GRPO on GSM8K; Stage 2 attaches Medusa future-token heads to the
Stage 1 checkpoint and decodes speculatively. Everything is written for one 8 GB GPU.

## Layout

```
p2/common/    shared by both stages: prompt, answer parser, data access, model loading, result files,
              fast batched generation loop (fastgen.py)
p2/data/      our train / medusa / validation split of the official GSM8K train split, leak check, extra data
p2/eval/      evaluation command (baseline, GRPO, validation and test runs), paired comparison
p2/grpo/      Stage 1: LoRA, GRPO objective, problem sampler, trainer, export of the merged model
p2/medusa/    Stage 2: heads, hidden-state cache, head training, candidate policy, speculative decoder,
              offline simulator, acceptance metrics
configs/      evaluation protocol and experiment settings
splits/       split indices (split_v1.json)
tests/        CPU unit tests on a tiny random model: python -m pytest -q
report/       report source and figure script
```

## Setup

```
conda create -p ./env python=3.10 pip && ./env/bin/python -m pip install -r requirements.txt
export P2_ARTIFACTS=/path/for/checkpoints/and/logs      # default: ./artifacts
```

Every command is run from the repository root. `R=$P2_ARTIFACTS/runs` below.

## Evaluation protocol (identical for every system; `configs/eval_protocol.yaml`)

* Prompt: one user turn, `question + PROMPT_SUFFIX` (`p2/common/constants.py`), Qwen3 chat template.
* Decoding: one response per problem, no voting, float32. `main` and `fallback` decode greedily (fixed batch size).
  `sampled` samples (temperature 0.6, top-k 20, top-p 0.95) once per seed (`--seed`; seeds 17, 18, 19): token t of a
  problem is drawn with a random number fixed by (seed, prompt, t), so a run is a function of the model, the seed and
  the problem. Accuracy is reported per seed and as the mean over the seeds.
* Parser: `p2/common/answer.py`; missing or unparsable answers count as incorrect.
* `--protocol main`: thinking mode, at most 4,096 generated tokens. `--protocol sampled`: thinking mode, at most
  8,192. `--protocol fallback`: non-thinking, 1,024. The original model and the trained model are always compared
  under the same line.
* Model selection uses our validation subset only; the official test split is read by final runs only (`--final`).

## Data

```
python -m p2.data.make_split      # splits/split_v1.json: train 5,153 / medusa 1,000 / val 1,200 / excluded 120
python -m p2.data.metamath        # $P2_ARTIFACTS/data/rephrased_v1.jsonl (MetaMathQA rewordings of train / medusa problems)
python -m p2.data.leakcheck       # fails if a training question is a near-duplicate of a validation or test question
```

## Baseline (original model)

```
python -m p2.eval.run_eval --model base --subset val --protocol main --out $R/val/base_main.json
python -m p2.eval.run_eval --model base --subset test --final --protocol main --out $R/test/baseline.json
```

## Stage 1: GRPO

```
python -m p2.grpo.trainer --config configs/grpo_think.yaml [--resume]        # run directory: $R/<name>/
python -m p2.grpo.export --checkpoint $R/<name>/checkpoints/iter_000100.pt --out $P2_ARTIFACTS/exports/<model>
python -m p2.eval.run_eval --model $P2_ARTIFACTS/exports/<model> --subset val --protocol main --out $R/val/<model>.json
python -m p2.eval.compare $R/val/base_main.json $R/val/<model>.json          # paired difference with a 95% interval
```

The trainer writes `train_log.jsonl`, `val_log.jsonl`, `rollouts/` and `checkpoints/`. The exported directory is a
plain float32 model (LoRA merged) that loads with `AutoModelForCausalLM.from_pretrained`.

## Stage 2: Medusa

```
M=$P2_ARTIFACTS/medusa/<name>; S1=$P2_ARTIFACTS/exports/<model>
python -m p2.medusa.data  --model $S1 --subset medusa --thinking 1 --max-new 2048 --out $M/cache_medusa    # training sequences
python -m p2.medusa.data  --model $S1 --subset val --from-results $R/val/<model>.json --out $M/cache_val   # policy selection only
python -m p2.medusa.train --cache $M/cache_medusa --model $S1 --config configs/medusa_hydra.yaml --out $M/heads
python -m p2.medusa.simulate --cache $M/cache_val --heads $M/heads --model $S1 --policies configs/policy_grid.yaml --out $M/sweep_val.json
python -m p2.medusa.decode --model $S1 --heads $M/heads --policy <policy.yaml> --subset val --protocol main \
       --out $R/val/<model>_medusa.json --ar-results $R/val/<model>.json [--shard i/n]
```

`decode` writes the result file (accuracy, rho, rho_j, tokens, target calls, S_calls, candidate counts) and the
per-round log `<out>.rounds.jsonl.gz`. It accepts a candidate token only if it is the token the protocol's decoding
rule (`p2/common/rule.py`) picks from the backbone's own logits: the most likely token under a greedy line, the token
drawn with the position's random number under `--protocol sampled --seed <s>`. Its output is therefore the AR output
of `p2.eval.run_eval` under the same line and seed. For a sampled line, `p2.medusa.data` takes the same rule
(`--temperature`, `--top-k`, `--top-p`, `--seed`, `--max-new`) when it generates the training sequences.

## The submitted system (sampled line; commands of the final runs)

Stage 1 = recipe B (`configs/grpo_think_long.yaml`), checkpoint of iteration 160, chosen on validation by
`scripts/freeze_check.py` (highest mean over the seeds 17/18/19 of the `sampled` line; within 0.5 points the earlier
checkpoint). Stage 2 = hydra heads trained on the frozen model's own sampled outputs (Medusa and GRPO subsets),
policy `configs/policy_final.yaml`, chosen on validation by `scripts/select_policy.py`.

```
A=$P2_ARTIFACTS; R=$A/runs; S1=$A/exports/grpo_think_long_it160; M=$A/medusa/grpo_think_long_it160
RULE="--temperature 0.6 --top-k 20 --top-p 0.95 --seed 17"
python scripts/sampler_init.py $R/grpo_think configs/sampler_init_think_a.json      # from recipe A's rollouts (shipped)
python -m p2.grpo.trainer --config configs/grpo_think_long.yaml
python -m p2.grpo.export --checkpoint $R/grpo_think_long/checkpoints/iter_000160.pt --out $S1
for s in 17 18 19; do
  python -m p2.eval.run_eval --model base --subset val --protocol sampled --seed $s --out $R/val/sampled/base_s$s.json
  python -m p2.eval.run_eval --model $S1  --subset val --protocol sampled --seed $s --out $R/val/sampled/grpo_think_long_it160_s$s.json
done
python scripts/seed_table.py $R/val/sampled base grpo_think_long_it160
python -m p2.medusa.data --model $S1 --subset medusa --subset train --thinking 1 --max-new 8192 --batch-size 20 $RULE \
       --quantum 256 --gen-token-budget 20000 --out $M/cache_train
python -m p2.medusa.data --model $S1 --subset val --thinking 1 --max-new 8192 $RULE \
       --from-results $R/val/sampled/grpo_think_long_it160_s17.json --out $M/cache_val
python -m p2.medusa.train --cache $M/cache_train --model $S1 --config configs/medusa_hydra.yaml --out $M/heads
python -m p2.medusa.simulate --cache $M/cache_val --heads $M/heads --model $S1 --policies configs/policy_grid_final.yaml \
       --out $M/sweep.json --limit 600
python scripts/select_policy.py $M/sweep.json configs/policy_final.yaml
for s in 17 18 19; do
  python -m p2.eval.run_eval --model base --subset test --final --protocol sampled --seed $s --out baseline_s$s.json
  python -m p2.eval.run_eval --model $S1  --subset test --final --protocol sampled --seed $s --out stage1_s$s.json
done
python -m p2.medusa.decode --model $S1 --heads $M/heads --policy configs/policy_final.yaml --subset test --final \
       --protocol sampled --seed 17 --ar-results stage1_s17.json --out stage2_s17.json [--shard i/n]
```

In our runs the training sequences were built in two caches (Medusa subset, GRPO subset; `p2.medusa.train` takes
`--cache` twice), and the test decoding ran as two shards on two GPUs (an RTX 3070 and an RTX 3080), from the
artifacts directory with relative `--model` / `--heads` paths so that both shards have the same run identity.
At 8,192 tokens one float32 decoding process needs up to about 5.5 GB, so two do not fit one 8 GB card.

## Tests

```
python -m pytest -q        # about two minutes on a CPU; needs the cached tokenizer and datasets
```

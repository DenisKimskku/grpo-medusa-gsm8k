# Final project: math reasoning (GRPO) and speculative decoding (Medusa) on Qwen3-0.6B

Stage 1 fine-tunes `Qwen/Qwen3-0.6B` with GRPO on GSM8K; Stage 2 attaches Medusa future-token heads to the
Stage 1 checkpoint and decodes speculatively. Everything is written for one 8 GB GPU.

## Layout

```
p2/common/    shared by both stages: prompt, answer parser, data access, model loading, result files,
              fast batched generation loop
p2/data/      our train / medusa / validation split of the official GSM8K train split, leak checks, extra data
p2/eval/      evaluation command (baseline, GRPO, validation and test runs)
p2/grpo/      Stage 1: LoRA, rollouts, rewards, GRPO objective, trainer
p2/medusa/    Stage 2: heads, head training, speculative decoder, acceptance metrics, offline simulator
configs/      experiment settings
splits/       split indices
tests/        CPU unit tests (run in seconds on a tiny random model): python -m pytest -q
```

## Setup

```
conda create -p ./env python=3.10 pip && ./env/bin/python -m pip install -r requirements.txt
export P2_ARTIFACTS=/path/for/checkpoints/and/logs      # default: ./artifacts
```

Commands are run from the repository root as `python -m p2.<package>.<module> ...`.

## Evaluation protocol (identical for every system)

* Prompt: one user turn, `question + PROMPT_SUFFIX` (`p2/common/constants.py`), Qwen3 chat template.
* Decoding: greedy, one response per problem; no sampling, no voting.
* Parser: `p2/common/answer.py`; missing or unparsable answers count as incorrect.
* Model selection uses our validation subset only; the official test split is read by the final runs only.

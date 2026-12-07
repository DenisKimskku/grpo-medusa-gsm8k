# Study guide: the code of the final project (GRPO + Medusa heads on Qwen3-0.6B)

This guide is for the oral defence in front of the TA. The course rule is: *"You may use open-source libraries,
implementations, and AI coding assistants. Cite sources and clearly identify reused and original components. You must
understand and be able to explain all submitted code."* The code was written by an AI coding assistant under your
direction; this guide is how you learn every module well enough to explain it. Read Part 1, then Part 2 (roughly in
dependency order), then drill Part 3.

* Every `file:line` reference is to commit `f17b9c4` (HEAD on 2026-12-07). If you edit code before the defence, the
  numbers move: re-check them. `$A` = `$P2_ARTIFACTS` (here `/data/huggingface/llm-proj-class-2`), `R=$A/runs`.
* Notation follows `report/report.tex`: question $q$, completions $o_1..o_G$, reward $r_i$, advantage $\hat A_i$,
  temperature $\tau$, policy $\pi_\theta$, hidden state $h_t$, LM head $W_U$, proposed depth $\gamma_r$, accepted depth
  $K_r$, rounds $R$, target calls $N$, generated tokens $T$.
* **ORIGINAL** = code written for this project. **REUSED** = a library call (PyTorch, Hugging Face transformers /
  datasets / hub, scikit-learn, NumPy, safetensors, PyYAML). No GRPO/PPO/LoRA/Medusa library or example code is used;
  `trl`, `peft` and Liger are not in `requirements.txt`.

## Contents

1. [The big picture](#1-the-big-picture)
2. [Module by module](#2-module-by-module)
   * 2.0 [p2/__init__.py](#20-p2__init__py) · 2.1 [p2/common](#21-p2common) · 2.2 [p2/data](#22-p2data) · 2.3
     [p2/eval](#23-p2eval) · 2.4 [p2/grpo](#24-p2grpo) · 2.5 [p2/medusa](#25-p2medusa) · 2.6 [scripts](#26-scripts) ·
     2.7 [tests](#27-tests-what-they-prove)
3. [Likely TA questions (45)](#3-likely-ta-questions)
4. [Glossary of symbols and terms](#4-glossary)
5. [How to re-run everything](#5-how-to-re-run-everything)

## 1. The big picture

### 1.1 What the project does, in six sentences
Stage 1 fine-tunes `Qwen/Qwen3-0.6B` with GRPO on GSM8K in thinking mode: for each training question the current
policy samples $G=8$ answers, each answer gets a reward from the final-answer parser, and the update raises the
log-probability of answers that were better than the group average while a KL penalty keeps the model close to the
original. Only LoRA adapters (20,185,088 parameters) are trained; the result is merged into a plain float32 model (the
"export") which is the Stage 1 system. Every system is evaluated under one fixed protocol: same prompt, thinking mode,
greedy decoding, at most 2,048 generated tokens, float32, batch size 20, same parser. Stage 2 freezes the export and
trains three small heads that guess the tokens 2, 3 and 4 positions ahead from the backbone's last hidden state. The
speculative decoder proposes these guesses (a chain or a tree), checks all of them in **one** backbone forward pass,
and keeps the longest prefix that equals the backbone's own greedy tokens, so the output is the Stage 1 greedy output
and only the number of backbone calls per token changes. The required metrics are accuracy, $\bar T$, the acceptance
rate $\rho$ (and $\rho_j$), and the call speedup $S_\text{calls}$.

### 1.2 Data flow from GSM8K to the three submitted result files
```
 openai/gsm8k "main" @740312a                         meta-math/MetaMathQA @aa4f34d
   train 7,473 ──┐        test 1,319 (as TEXT only) ──┐            │ 80,000 GSM_Rephrased rows
                 v                                    v            v
        p2.data.make_split ──> splits/split_v1.json     p2.data.metamath ──> $A/data/rephrased_v1.jsonl (47,748)
        train 5,153 | medusa 1,000 | val 1,200 | excluded 120
                                   └──────── p2.data.leakcheck ──> $A/data/leakcheck_v1.json (ok, 0 violations)

 Qwen/Qwen3-0.6B @c1899de (bf16 checkpoint)
   │
   ├─ STAGE 1   p2.grpo.trainer  (train subset + rewordings; bf16 base + float32 LoRA; rollouts with fastgen)
   │              └─> $R/<run>/checkpoints/iter_NNNNNN.pt  (LoRA A, B + optimizer + sampler state)
   │            p2.grpo.export   ──> $A/exports/<model>/  (float32, LoRA merged)  = "GRPO model"
   │            p2.eval.run_eval --subset val  (model selection, validation only)
   │
   ├─ p2.eval.run_eval --model base       --subset test --final ──────────────────────────> baseline.json
   ├─ p2.eval.run_eval --model <export>   --subset test --final ──────────────────────────> stage1.json
   │
   └─ STAGE 2   p2.medusa.data  --subset medusa            ──> cache_medusa (greedy tokens + float16 hidden states)
                p2.medusa.data  --subset val --from-results ──> cache_val   (policy selection only)
                p2.medusa.train  (cache_medusa)            ──> heads/ (heads.safetensors, config.json, train_metrics.json)
                p2.medusa.simulate (cache_val, policy grid) ──> sweep.json   ──> choose policy.yaml on validation
                p2.medusa.decode --subset test --final --ar-results stage1.json ───────────────> stage2.json

 scripts/package.py ──> ID-project2-{code.zip, outputs.zip (baseline/stage1/stage2.json), report.pdf, submit.zip, ckpt.zip}
 scripts/ta_check.py ──> independent audit of submit.zip + ckpt.zip
```

### 1.3 Which command produces what
| Step | Command (from the repository root) | Writes | Main code |
|---|---|---|---|
| Split | `python -m p2.data.make_split` | `splits/split_v1.json` | `p2/data/make_split.py:66-116` |
| Extra questions | `python -m p2.data.metamath` | `$A/data/rephrased_v1.jsonl`, `.summary.json` | `p2/data/metamath.py:32-86` |
| Leak check | `python -m p2.data.leakcheck` | `$A/data/leakcheck_v1.json`, exit code | `p2/data/leakcheck.py:26-90` |
| Baseline | `python -m p2.eval.run_eval --model base --subset val\|test [--final] --protocol main --out F` | result file F | `p2/eval/run_eval.py:65-135` |
| GRPO | `python -m p2.grpo.trainer --config configs/grpo_think.yaml [--resume]` | `$R/<name>/{train_log,val_log}.jsonl`, `rollouts/`, `checkpoints/`, `config.yaml` | `p2/grpo/trainer.py:249-311` |
| Export | `python -m p2.grpo.export --checkpoint <ckpt.pt> [more] --out <dir>` | float32 model dir | `p2/grpo/export.py:15-46` |
| Compare | `python -m p2.eval.compare A.json B.json` | printout: difference + 95% CI | `p2/eval/compare.py:14-45` |
| Head data | `python -m p2.medusa.data --model <dir> --subset medusa --out <dir>` | `hidden.f16`, `tokens.npy`, `offsets.npy`, `meta.json` | `p2/medusa/data.py:90-176` |
| Heads | `python -m p2.medusa.train --cache <dir> --model <dir> --config configs/medusa_hydra.yaml --out <dir>` | `heads.safetensors`, `config.json`, `train_log.jsonl`, `train_metrics.json` | `p2/medusa/train.py:148-224` |
| Policy sweep | `python -m p2.medusa.simulate --cache <val cache> --heads <dir> --model <dir> --grid <yaml> --out sweep.json` | table of policies | `p2/medusa/simulate.py:178-225` |
| Medusa decode | `python -m p2.medusa.decode --model <dir> --heads <dir> --policy <yaml> --subset test --final --ar-results stage1.json --out stage2.json` | result file + `.rounds.jsonl.gz` + part files | `p2/medusa/decode.py:200-289` |
| Package | `python scripts/package.py --id ... --out <dir>` | the five zip/pdf files | `scripts/package.py:288-339` |

(`simulate` accepts `--grid` and `--policies` as the same flag, `p2/medusa/simulate.py:183`; the README uses
`--policies`, the report `--grid`.)

### 1.4 Where every number of the final table comes from
The required table (slide 9) has rows Original / GRPO (AR) / GRPO + Medusa and columns Accuracy, $\rho$, $\bar T$,
$S_\text{calls}$, all on the complete test set.

| Cell | File | JSON field | Computed at |
|---|---|---|---|
| Accuracy (all rows) | baseline / stage1 / stage2 `.json` | `summary.accuracy` = $\frac1n\sum$ `correct` | `p2/common/results.py:32`; `correct` from `p2/common/results.py:25` via `p2/common/answer.py:60-86` |
| $\bar T$ (all rows) | same | `summary.mean_tokens` = mean of `n_tokens` | `p2/common/results.py:35`; `n_tokens = len(token_ids)` (thinking and stop token included) `p2/common/results.py:26` |
| $\rho$ | stage2.json | `summary.rho` = $\sum_r K_r/\sum_r\gamma_r$ | `p2/medusa/metrics.py:26-29`, called at `p2/medusa/metrics.py:51`, from round logs `p2/medusa/metrics.py:18-23` |
| $\rho_j$ (text) | stage2.json | `summary.rho_j` | `p2/medusa/metrics.py:32-35` |
| $S_\text{calls}$ (Medusa) | stage2.json | `summary.S_calls` | `p2/medusa/metrics.py:38-40`; $N_\text{AR}=T_\text{AR}$ = stage1 tokens of the same problems `p2/medusa/decode.py:187-197, 230-235`; $N_\text{Medusa}$ = sum of `target_calls` `p2/medusa/decode.py:131, 234`; $T_\text{Medusa}$ `p2/medusa/decode.py:231` |
| $S_\text{calls}$ = 1.00 (GRPO AR) | — | by definition (AR compared with itself) | — |
| Candidate counts | stage2.json | `mean_nodes_per_round`, `mean_nodes_per_depth`, `rounds_by_gamma` | `p2/medusa/metrics.py:57-60` |
| Trainable parameters | heads `train_metrics.json`, trainer log | `parameters_per_head`; LoRA 20,185,088 | `p2/medusa/heads.py:84-86`; `p2/grpo/lora.py:51-64` |

`scripts/package.py:114-152` re-checks the files (all 1,319 test ids, one protocol, same weights for stage1 and
stage2) and prints this table; `scripts/ta_check.py:147-210` recomputes every number from the per-problem rows.

### 1.5 Numbers you can cite today (validation only; the test set has not been run)
Validation = our 1,200-problem subset of the official train split; float32, greedy, thinking mode, cap 2,048,
batch 20 (`$R/val/*.json`).

| System | Accuracy | Strict | Finished | Unclosed `<think>` | $\bar T$ | GRPO − original, 95% paired CI |
|---|---|---|---|---|---|---|
| Original model | 73.3 % (880) | 47.2 % | 82.3 % | 16.4 % | 972 | — |
| GRPO, 100 iterations | 77.3 % (928) | 75.6 % | 91.3 % | 8.1 % | 716 | +4.00 [+1.83, +6.17] |
| GRPO, 200 iterations | 78.0 % (936) | 77.2 % | 91.4 % | 8.0 % | 718 | +4.67 [+2.42, +6.92] |
| GRPO, 300 iterations | 78.8 % (946) | 78.1 % | 91.8 % | 8.2 % | 728 | +5.50 [+3.50, +7.58] |

(CIs from `python -m p2.eval.compare`; at 300 iterations 115 problems are solved only by GRPO, 49 only by the
original.) Non-thinking original model: 63.5 %, $\bar T$ 193 (`base_fallback.json`).

Medusa pilot on the **original** model (`$A/medusa/pilot_base/`), hydra heads trained on the 1,000 medusa problems:

* held-out head accuracy top-1: hydra 73.7 / 58.7 / 50.3 % (heads 1/2/3), medusa-1 heads 67.9 / 44.8 / 31.8 %;
* real decoder, 40 validation problems, chain of 3 heads with gate 0.9: $\rho$ = 92.6 %, $\rho_j$ = 93.5 / 90.9 /
  89.1 %, $S_\text{calls}$ = 1.577, $N_\text{Medusa}$ = 28,289 for $T$ = 44,615 tokens, 0 of 40 problems differ from
  the AR run (`decode_val40.json`);
* simulator on the same 40: 28,246 of 28,249 rounds identical to the real decoder (`sim_vs_real_val40.json`); sweep on
  300 validation problems (`sweep_hydra_val300.json`): from $\rho$ = 44.8 % / $S_\text{calls}$ = 2.34 (chain, no gate)
  to $\rho$ = 99.7 % / $S_\text{calls}$ = 1.18 (chain, gate 0.999) — the trade-off of Q38–Q39.

### 1.6 Original versus reused, at a glance
| Component | ORIGINAL (written for the project) | REUSED (libraries) |
|---|---|---|
| Prompt, parser, result files | everything | Qwen3 chat template (tokenizer) |
| Data split, near-duplicate rule, leak check | rule, clustering, filtering, checks | scikit-learn TF-IDF, MiniLM encoder (transformers), `datasets`, `huggingface_hub` |
| Generation loop `fastgen` | slab cache, eviction, lean decode step, sampling, OOM split | HF forward for the prompt (prefill), `DynamicCache`, torch ops |
| GRPO | reward, advantages, loss, micro-batching, two-stage backward, sampler, trainer, export | autograd, `AdamW`, `clip_grad_norm_`, HF gradient checkpointing |
| LoRA | the layer, injection, switch, merge | `nn.Module`, `F.linear` |
| Medusa | heads, cache, training, tree policy, verification, acceptance, metrics, simulator, calibrator | HF forward with a custom 4-D mask, `DynamicCache`, `safetensors` |
| Packaging/audit | both scripts | `git archive`, `zipfile` |
| Ideas | — | GRPO and KL estimator (DeepSeekMath), mean-only advantage and length bias (Dr. GRPO), token-level loss (DAPO), LoRA (Hu et al.), Medusa heads/loss/tree attention (Cai et al.), sequential heads (Hydra, Ankner et al.), adaptive proposal length (SpecDec++), checkpoint averaging (Izmailov et al.) |

## 2. Module by module

### 2.0 `p2/__init__.py`
Sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before the first CUDA allocation (`p2/__init__.py:7`): the
generation loop re-packs its cache every 32 steps, and with the default allocator the same run reserved 7.4 instead of
5.7 GiB and was 20 % slower (`:4-6`). Repeated, redundantly, in `p2/eval/run_eval.py:22`, `scripts/check_fastgen.py:17`.

### 2.1 `p2/common`
#### `constants.py` (16 lines)
**Purpose.** The constants that define the protocol: "Changing anything here changes the evaluation protocol"
(`p2/common/constants.py:1`). `BASE_MODEL`, `BASE_REVISION` (`:5-6`): model and exact Hugging Face commit.
`GSM8K_REVISION` (`:7`): ids are row positions, so the dataset revision is pinned. `PROMPT_SUFFIX` (`:10-11`):
"Solve this math problem step by step. Finish your response with the final numeric answer on its own line in the
form: `#### <number>`" (`####` is GSM8K's own answer marker, slide 3). `ARTIFACTS` = env `P2_ARTIFACTS`, default
`./artifacts` (`:13-16`).

#### `prompt.py`
**Purpose.** One function builds the prompt for the baseline, for GRPO rollouts and for every evaluation, so "the only
difference between compared systems is the model parameters" (`p2/common/prompt.py:1-2`; slide 5 asks exactly this).

* `build_messages` (`:8-9`): one user turn, `question.strip() + PROMPT_SUFFIX`, no system message.
* `render_prompt` (`:12-16`): `apply_chat_template(..., add_generation_prompt=True, enable_thinking=thinking)`. With
  `thinking=False` the Qwen3 template appends an empty `<think></think>` block, which switches reasoning off (`:14`).
* `encode_prompt` (`:19-21`): tokenises with `add_special_tokens=False` because the template already contains every
  special token; adding them again would change the prompt.
* `SpecialIds` (`:24-37`): `<|im_end|>` (end of the assistant turn), `<|endoftext|>` (padding, also a stop token),
  `<think>`, `</think>`; `stop_ids = (im_end, endoftext)`, `pad_id = endoftext`. `special_ids` (`:40-43`) looks them up
  and asserts they exist.
* `decode_completion` (`:46-49`): ids → text; drops stop tokens but keeps `<think>`/`</think>` because the parser needs
  them.

**Pitfall: Qwen3 think tags.** In thinking mode the model itself writes `<think> ... </think>` and then the answer; the
tags must survive decoding, and the answer must be read only after `</think>` (next module).
**ORIGINAL** wrapper; **REUSED** HF tokenizer and the Qwen3 chat template.

#### `answer.py`
**Purpose.** The single final-answer parser used for the evaluation of every system and for the GRPO reward.

* `_NUM` (`p2/common/answer.py:15`): `-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?` — commas only as thousands separators,
  so "3,5" is two numbers.
* `find_numbers` (`:18-25`): a `-` directly after a letter or digit is a hyphen ("3-5"), not a minus sign.
* `Parsed` (`:28-36`): `value`, `rule` ∈ {`hash`, `boxed`, `last`, None}, `think_closed`; `strict` ⇔ `rule == "hash"`.
* `answer_region` (`:39-45`): the text after the **last** `</think>`; if there is a `<think>` but no `</think>`, the
  reasoning never finished → no answer (`:43-44`); if there are no tags (non-thinking mode) → the whole text.
* `_boxed_content` (`:48-57`): brace matching, so `\boxed{\frac{10}{2} = 5}` works.
* `extract_answer` (`:60-77`): rule 1 "hash" = first number after the last `####` (`:64-68`); rule 2 "boxed" = last
  number inside the last `\boxed{}` (`:69-73`); rule 3 "last" = last number of the region (`:74-76`).
* `gold_answer` (`:80-82`), `is_correct` (`:85-86`: $|\text{pred}-\text{gold}|<10^{-4}$, `None` is wrong),
  `format_number` (`:89-93`: `18.0 → "18"`).

**Design.** "Lenient" accuracy (any rule) is the headline, "strict" (rule 1 only) is reported next to it
(`:3-8`, `configs/eval_protocol.yaml:18`). Reason to give: the original model often answers in `\boxed{}` instead of
`####`; strict accuracy would mix format with math (original: strict 47.2 % vs lenient 73.3 %) and would make the GRPO
gain look larger than it is. **Pitfall handled:** an unclosed `<think>` gives no answer and counts as incorrect
(slide 5: "Missing or invalid answers count as incorrect"); this is 16.4 % of the original model's validation
answers. **ORIGINAL** (regex + Python).

#### `data.py`
**Purpose.** GSM8K access and the problem id scheme.

* `problem_id` (`p2/common/data.py:19-20`): `gsm8k-<split>-<row>`.
* `load_gsm8k` (`:23-29`): `datasets.load_dataset("openai/gsm8k", "main", split, revision=GSM8K_REVISION)`, cached;
  rows `id, index, question, reference, gold`.
* `load_split` (`:32-35`), `get_problems` (`:38-46`): `"test"` → official test split; otherwise our subsets `train`,
  `medusa`, `val` through the indices in `splits/split_v1.json`.

**Pitfall.** The official test split is reachable only through `get_problems("test")`, which the two decoding
commands refuse without `--final` (`p2/eval/run_eval.py:85-86`, `p2/medusa/decode.py:259-260`), and through `p2.data`,
which reads test questions as text for the near-duplicate rule. **REUSED** `datasets`; **ORIGINAL** ids and subsets.

#### `results.py`
**Purpose.** One layout for `baseline.json`, `stage1.json`, `stage2.json` and every validation run
(`p2/common/results.py:1-10`); slide 14 requires problem ids, extracted answers and token counts.

* `score_completion` (`:20-26`): one row: `id, gold, answer, correct, strict, rule, n_tokens, n_think_tokens, finished,
  response`. `n_tokens = len(token_ids)` counts every generated token including thinking and the stop token (`:9`,
  `:26`); `n_think_tokens` = position of the first `</think>` + 1 (`:23`).
* `summarize` (`:29-37`): `accuracy` (lenient), `accuracy_strict` (correct **and** strict), `n_correct`,
  `mean_tokens` (= $\bar T$), `finished_rate`, `no_answer_rate`.
* `code_version` (`:40-46`): `git rev-parse --short HEAD` + `+dirty` if the tree has changes; stored in every meta block.
* `write_results` (`:49-58`): writes to `path.tmp` and renames (an interrupted write never leaves a truncated file).

**ORIGINAL.**

#### `modelio.py`
* `load_tokenizer` (`p2/common/modelio.py:11-15`): pinned revision for the base model; `padding_side = "left"`
  (decoder-only generation pads on the left).
* `load_model` (`:18-23`): `AutoModelForCausalLM.from_pretrained(path, revision, dtype)` → device → `eval()`.
* `weights_fingerprint` (`:26-33`): SHA-256 over every tensor's name, shape and raw bytes, in sorted order. Equal
  fingerprints ⇔ bit-identical weights. Used to prove that stage1 and stage2 ran the same weights and that heads and
  caches belong to the backbone they are used with (`p2/medusa/decode.py:276-277`, `p2/medusa/train.py:221`,
  `scripts/package.py:317-323`).

**REUSED** `from_pretrained`; **ORIGINAL** fingerprint.

#### `tiny.py`
`make_tiny_model` (`p2/common/tiny.py:6-17`) takes the real Qwen3 config and shrinks it to 2 layers, hidden size 64,
4 query / 2 key-value heads, head dim 16, random weights. Same tokenizer, vocabulary (151,936) and module names, so
every code path (LoRA wrapping, fastgen, tree attention) runs on a CPU in seconds. Its outputs are gibberish; it only
exists for the tests.

#### `fastgen.py` — the fast batched generation loop
**Purpose.** GRPO rollouts and all evaluations use this loop instead of `model.generate`. Thinking answers are about
1,000 tokens long, so nearly all time goes into one-token decode steps on a long cache (`p2/common/fastgen.py:6-8`).
Measured on the RTX 3070: 640–715 tok/s against 200–212 tok/s for `model.generate` (bf16, 24 rows, same prompts), and
1,290–1,351 tok/s with 48 rows (`:28-34`).

**The five ideas** (`:10-26`):

1. *Cohorts with eviction.* A row that emits a stop token leaves the batch at once (`_run_cohort`, `:245-260`), so time
   and memory follow the rows still running. Rows never interact (each attends only to its own columns), so removing
   a row cannot change the others.
2. *Slab cache* (`SlabCache`, `:99-133`). One pre-allocated K and V tensor per layer, shape
   `[rows, kv_heads, capacity, head_dim]`; the new column is written in place (`write`, `:121-126`). HF's cache uses
   `torch.cat`, which copies the whole cache every step. `grow` (`:110-119`) adds `CHUNK = 32` spare columns (`:63`)
   and drops evicted rows; `move_rows` (`:128-133`) fills slots of finished rows with active rows from the tail.
3. *Copy-free grouped-query attention.* Qwen3-0.6B has 16 query and 8 KV heads. Instead of repeating K/V per query
   head, queries are reshaped to `[rows, kv_heads, group, head_dim]` and matmul broadcasts (`:183`).
4. *Lean decode step* (`LeanDecoder.step`, `:163-191`). The one-token forward written on the raw weight tensors, in
   HF's order: embedding (`:171`); RoPE angles in float32 (`:172-176`); input RMSNorm (`:178`); q and k projections
   and the per-head `q_norm`/`k_norm` (`:179-180`); RoPE (`:181`); cache write (`:182`);
   $\text{softmax}(qK^\top/\sqrt D + \text{mask})V$ with the score in float32 (`:186-187`); output projection +
   residual (`:188`); post-attention norm, SwiGLU MLP, residual (`:189-190`); final norm and LM head (`:191`). RoPE
   trick: HF computes $v\cos+\text{rotate\_half}(v)\sin$ with $\text{rotate\_half}(v)=[-v_2;v_1]$; since
   `v.roll(D/2)` $=[v_2;v_1]$, multiplying by $[-\sin;\sin]$ gives the same numbers (`:174-176`).
5. *Sampling on the GPU* with one host synchronisation per step (`:245`).

**Sampling** (`_sample`, `:194-213`): greedy = argmax; otherwise a draw from $\text{softmax}(z/\tau)$ over the **full**
vocabulary; top-k/top-p only if explicitly passed (`:205-212`). On the CPU the probabilities are made float64 because
`torch.multinomial` in float32 occasionally returns near-zero-probability tokens (`:200-204`).

**Left padding and positions** (`_run_cohort`, `:216-271`). Prompts are left-padded so the last column is a real
token in every row (`:221-223`); position ids count real tokens only, `col − start` (`:224`, `:232`, `:264`), so the
RoPE angle of a token is the same as without padding; padded columns get mask $-\infty$, i.e. attention weight
$e^{-\infty}=0$ (`:225-227`). The prompt is run once through the **stock HF model** (prefill, `:230-233`), so the
first token always comes from HF; the lean step takes over from there (`:264`). `lean=False` decodes through HF's own
modules and cache — the slow reference used by tests (`:265-268`).

**`generate`** (`:293-357`): cohorts of nearly equal size (`:328-331`, e.g. 8 prompts with batch 5 → 4 + 4, not 5 + 3);
on `torch.OutOfMemoryError` the cohort is split in two and **both halves restart from their prompts**, finished rows
included, "so sampled outputs are not biased towards short completions" (`:311-313`, `:340-348`); returns the tokens
(stop token included), `finished` flags and statistics.

**LoRA inside the lean step** (`_projection`, `:66-84`; `_project`, `:87-90`). A LoRA wrapper exposes
`lora_factors() → (A, B, scale)` and the step computes $xW^\top + s\,(xA^\top)B^\top$ itself, with A and B cast to the
model dtype; the update is **not merged**. Reason: bf16 weights sit on a coarse grid, $W + sBA$ would be rounded back
onto it, losing every entry of the update below half a grid step (measured: an update of relative size $10^{-3}$ keeps
only a cosine of 0.67 with the intended one, $10^{-4}$ only 0.23) (`:70-74`). A wrapper with no hook, or both hooks,
is refused by an assertion (`:76-78`), because it would silently decode with the base weight.

**Is it the same computation as HF?** (`:39-47`) Only the attention kernel rounds differently (HF uses
`scaled_dot_product_attention`, the step evaluates the formula). In float32 the logits differ from HF by at most
$1.1\times10^{-4}$, the same as two HF batchings of one row differ; greedy output was token-identical to
`model.generate` on 32 prompts / 15,189 tokens. A token can flip only at a near-tie, which also happens when the batch
size changes (batch 22 vs 24: one position in 95,000 tokens). In bf16 logits are accurate to ~0.5 and ~0.5 % of greedy
positions differ.

**Pitfalls handled here** (besides bf16 grid → unmerged LoRA and left padding → real-token positions, above):
`model.generation_config` is **never read** (`:303-304`) — Qwen3's `generation_config.json` sets `do_sample=True,
temperature=0.6, top_k=20, top_p=0.95`, which `model.generate` would apply silently, so rollouts would not come from the
policy the loss differentiates (Q11); float32 batch-size dependence → batch size fixed by the protocol (`:307-309`,
`configs/eval_protocol.yaml:9`); eval mode is required because HF's gradient checkpointing drops the cache (`p2/common/fastgen.py:305`).

**ORIGINAL**: everything except the prefill forward, `DynamicCache` (prefill only) and torch primitives
(**REUSED**). `suggest_batch_size` (`p2/common/fastgen.py:274-290`) is a memory heuristic (one cached token = 2 · 28 · 8 · 128 = 57,344
numbers = 229 kB in float32).

### 2.2 `p2/data`
#### `neardup.py` — the near-duplicate rule
**Purpose.** One definition of "these two questions are near-duplicates", shared by the split builder, the MetaMathQA
filter and the leak checker (`p2/data/neardup.py:1-6`).

**Rule.** Two questions $x, y$ are near-duplicates iff
$$\text{tfidf}(x,y)=\max\big(\cos(v(x),v(y)),\ \cos(v_0(x),v_0(y))\big)\ \ge 0.35
\quad\text{or}\quad \cos(e(x),e(y)) \ge 0.82,$$
where $v$ is a TF-IDF vector of word 1–2-grams, $v_0$ the same on the text with every number replaced by "0", and $e$
the mean-pooled `all-MiniLM-L6-v2` sentence embedding (`:24-25`, `:84-87`). `closeness` = $\max(\text{tfidf}/0.35,
\text{emb}/0.82)$, so closeness ≥ 1 ⇔ near-duplicate (`:90-92`).

* `clean` (`:34-38`): NFKC normalisation (full-width digits compare equal), lower case, digits optionally masked.
* `_tfidf` (`:41-53`): n-grams hashed into $2^{20}$ buckets (unseen n-grams keep the largest IDF), sublinear TF, IDF
  fitted on all GSM8K questions (train + test).
* `embed` (`:63-76`): MiniLM on the CPU, mean over real tokens, unit norm; pinned revision (`:30-31`).
* `featurize` (`:79-81`), `cosines` (`:84-87`).
* `BUILD_MIN = 0.999` (`:26-29`): the builders treat a pair as a duplicate from 99.9 % of a threshold, the leak
  checker from 100 %, so float noise in the 7th digit cannot turn a clean build into a failed check.

**Design reasons.** Digit masking catches the same template with other numbers; MiniLM catches rewordings that share
few words. The thresholds are loose on purpose: 10 % of the official train problems have another train problem within
the rule (`:7-8`). **Pitfall:** test questions are read as plain text only and pass only through the frozen MiniLM
encoder, never through a model we train or evaluate (`:10-11`). **REUSED** scikit-learn `HashingVectorizer`,
`TfidfTransformer`, MiniLM via transformers; **ORIGINAL** the rule.

#### `make_split.py` — `splits/split_v1.json`
**Purpose.** Partition the 7,473 official train problems into train 5,153 (GRPO), medusa 1,000 (head training),
val 1,200 (every selection), excluded 120 (near-duplicates of test problems) (`p2/data/make_split.py:1-13`).

`build` (`:66-108`):
1. Train problems within the rule of any test problem are excluded, each with its closest test problem as evidence
   (`:72-82`) — except the 300 "forced" problems, which stay in val and are listed in the meta block (6 of them).
2. Near-duplicate graph among the remaining train problems (`:85-87`) and its connected components by union-find
   (`connected_components`, `:33-48`): 432 pairs, 6,955 clusters, 282 with more than one problem, largest 9.
3. Whole clusters go to one subset (`assign_clusters`, `:51-63`): clusters with a forced problem → val; the others in
   the order of SHA-256(seed, smallest member) → val if it still fits, else medusa if it fits, else train.

**Design reasons.** Clusters are never split, so no problem in one subset has a near-duplicate in another (`:8-9`):
validation is not inflated by paraphrases of training problems. The 300 forced problems
(`np.random.RandomState(0).choice(7473, 300)`, `:27-30`) were used for exploratory measurements before the split
existed and may have influenced decisions, so they must be validation, never training. The hash order means one
changed cluster cannot reshuffle all others (`:55-56`). `SEED = 20261206` (`:24`) is the date, never tuned. Running it
again writes the identical file (`:11`). **ORIGINAL.**

#### `metamath.py` — rephrased training questions
**Purpose.** Use MetaMathQA's "GSM_Rephrased" rows (LLM rewordings of GSM8K train questions) as extra wordings of
our training problems; public math data is allowed (slide 4) (`p2/data/metamath.py:1-10`).

`build` (`:32-86`): every row quotes its seed question verbatim, so the seed index is an exact dictionary lookup
(`:41`). A row is dropped if its seed is in val or excluded (`:51-52`; slide 4: exclude held-out problems *and their
variants*), if MetaMathQA's own answer differs from the seed's gold (`:53-54`, parsed by `final_answer`, `:25-29`), if
it duplicates a question (`:55-56`), or if the rewording is within the rule of any val or test question (`:62-72`; a
rewording may drift towards a held-out question its seed was not close to). Only the reworded **question** and the
seed's gold **number** are kept (`:59-60`); MetaMathQA's solution text is not trained on. Result: 80,000 rows →
47,748 kept (train 40,151 over 4,919 seeds; medusa 7,597); dropped: 12,646 val seeds, 1,448 excluded seeds, 17,864
duplicates, 182 near val, 112 near test (`$A/data/rephrased_v1.summary.json`). `load_rephrased` (`:89-98`) is used by
the trainer. **REUSED** `hf_hub_download`; **ORIGINAL** filtering.

#### `leakcheck.py` — the independent leak check
**Purpose.** Starting from the finished files only, compare **every** training question with **every** held-out
question and fail (exit 1) if any pair is within the rule (`p2/data/leakcheck.py:1-9`).

* Split is a partition of the official train split (`:30-31`).
* Training = train + medusa + rewordings, and every rewording's seed must be in the subset it claims (`:34-44`).
* Held-out = val + official test (`:45-46`).
* **Positive control** (`:49-52`): every 25th held-out question, featurized again as if it were a training question,
  must reach cosine > 0.999 on both measures; otherwise a broken detector would report "no leak" forever.
* All pairs in blocks of 2,048 rows (`:58-63`); the rule with the exact thresholds (`:64`).
* Report with MD5 of the checked files (`:70-71`) and the 20 closest pairs (`:75-78`).

Result (`$A/data/leakcheck_v1.json`): ok, 0 violations among 53,901 training × 2,519 held-out questions; the closest
pairs reach tfidf 0.3495 (< 0.35) and embed 0.8192 (< 0.82); the MD5s match the current split and rephrased files.
**ORIGINAL.**

### 2.3 `p2/eval`
#### `run_eval.py` — one model, one problem set, one protocol → one result file
`configs/eval_protocol.yaml` fixes two protocols: `main` = thinking, greedy, 2,048 tokens, float32, batch 20; `fallback`
= non-thinking, 1,024 tokens, batch 32; parser lenient; cap-sensitivity list; and the submission rule (the thinking
GRPO model is submitted if it beats the original by ≥ 3.0 points on validation, `:24-27`). It was committed on
2026-12-06 before any training run (git history; batch sizes added on 12-07 before the validation baselines).

* `accuracy_by_cap` (`p2/eval/run_eval.py:36-40`): accuracy if every response were cut after $N$ tokens. Cutting a
  greedy run and parsing again equals a run with `max_new_tokens=N`, because the first $N$ greedy tokens do not depend
  on what follows (in a cohort all rows are still together before step $N$, so even the float32 rounding is the same).
* `evaluate` (`:43-62`): prompts → `fastgen.generate` (greedy unless `--temperature`) → rows (with the token ids,
  which Stage 2 reuses, `:55`) → extras: `by_cap`, `mean_think_tokens`, `unclosed_think_rate`, `strict_format_rate`.
* `main` (`:65-135`): `--subset test` without `--final` is an error (`:85-86`); protocol values, and any override is
  listed in `meta.overrides` (`:92-95`); always the base tokenizer (`:107`); a per-process GPU memory cap so a too-big
  cohort fails at the cap and is split (`:109-111`); batch size = the protocol's (`:112-118`); meta block with the
  weight fingerprint, versions, GPU, timing, argv (`:122-132`).

**Pitfall: float32 batch-size dependence** (`:10-12`): another batch size changes float32 logits by ~$10^{-4}$ and can
flip a near-tie, so the batch size is part of the protocol and recorded. **ORIGINAL** (uses the HF model, torch).

#### `compare.py` — paired bootstrap
`paired_bootstrap_ci` (`p2/eval/compare.py:14-25`): with $d_i = b_i - a_i \in\{-1,0,1\}$ (per problem: only B right,
agreement, only A right), resample the $n$ problems with replacement 10,000 times, compute $\bar d^*$ each time, and
report the 2.5–97.5 % percentiles. Pairing means both systems are scored on the same resample, so problem difficulty
cancels and only disagreements move the difference (`:17-20`). `main` (`:28-45`) aligns rows by id, prints both
accuracies, $\bar d$ with the interval, and the 2 × 2 agreement table. **ORIGINAL** (NumPy).

### 2.4 `p2/grpo`
#### `lora.py` — LoRA in plain PyTorch
**Math.** A frozen linear map $W\in\mathbb R^{d_\text{out}\times d_\text{in}}$ becomes
$$y = xW^\top + s\,(xA^\top)B^\top,\qquad A\in\mathbb R^{r\times d_\text{in}},\quad B\in\mathbb R^{d_\text{out}\times r},
\quad s=\alpha/r,$$
i.e. the effective weight is $W + sBA$ (Hu et al. 2022). Here $r = 32$, $\alpha = 64$, $s = 2$
(`configs/grpo_think.yaml:10-11`).

* `TARGETS` (`p2/grpo/lora.py:15`): all seven linear maps of every layer (q, k, v, o, gate, up, down); embedding, LM
  head and norms stay frozen. 28 layers × 7 = 196 modules; parameters per layer
  $r\sum(d_\text{in}+d_\text{out}) = 32\cdot(3072+2048+2048+3072+4096+4096+4096) = 720{,}896$, total 20,185,088
  (3.4 % of the backbone).
* `LoRALinear` (`:18-48`): keeps the frozen base weight under its old name, so state-dict keys do not change
  (`:23-24`); A drawn uniformly in $\pm1/\sqrt{d_\text{in}}$ from a seeded generator (`:29-31`); **B = 0** (`:32`);
  both float32 even when W is bf16, because an Adam step of ~$10^{-5}$ is below bf16 resolution (`:28`).
  `forward` (`:34-39`) never forms the $d_\text{out}\times d_\text{in}$ matrix. `lora_factors` (`:41-48`) is the hook
  through which fastgen applies the update unmerged; it returns None while the update is switched off.
* `inject_lora` (`:51-64`): freezes every parameter, wraps the targets, returns the list of A and B (the only trainable
  parameters).
* `lora_enabled` (`:67-78`): context manager that switches all updates off (and back on, even after an exception). Off
  = the original model = $\pi_\text{ref}$ of the KL term: no second model copy in GPU memory.
* `lora_state_dict` / `load_lora` (`:81-89`): checkpoints store only A and B.

**Why B = 0 at initialisation.** Then $BA = 0$: the initial policy is bit-identical to the original model (tested), the
KL term starts at exactly 0, and the reference policy is obtained by switching the update off. Gradients at
initialisation: with $g = \partial\mathcal L/\partial y$, $\ \partial\mathcal L/\partial B = s\,g^\top(xA^\top) \ne 0$
but $\partial\mathcal L/\partial A = s\,B^\top g^\top x = 0$. So B moves first and A follows from the second step on
(`tests/test_grpo_objective.py:291-308` checks exactly this). If both were zero, no gradient would reach either (a
saddle point) — that is why A is random.

**ORIGINAL** (PEFT is not used). Paper: Hu et al. 2022.

#### `objective.py` — the GRPO objective
Setting (`p2/grpo/objective.py:1-7`): problem $q$, group of $G$ completions $o_i$ sampled from the current policy,
rewards $r_i$. The policy is the temperature-$\tau$ distribution over the **whole** vocabulary,
$\pi_\theta(\cdot\mid s)=\mathrm{softmax}(z_\theta(s)/\tau)$; rollouts sample from it and every log-probability is taken
under the same $\tau$ (`:5-6`).

**1. Reward** — `answer_reward` (`:18-27`), with the evaluation parser:

* $r_i = 1$: finished (stop token within the cap), correct, answer given as `#### <number>` (parser rule 1);
* $r_i = 0.8$: finished and correct, but found by a fallback rule (`\boxed{}` or last number);
* $r_i = 0$: wrong, no answer, `<think>` never closed, or cut off by the token cap (`:25-26`).

Final-answer correctness dominates (slide 5 requires that it contributes); the 0.2 gap teaches the requested format
(Q12).

**2. Advantage** — `group_advantages` (`:30-46`):
$$\hat A_i = r_i - \bar r,\qquad \bar r = \tfrac1G\textstyle\sum_{j=1}^G r_j\quad(\texttt{adv\_norm: mean, Dr. GRPO});$$
`"std"` would divide by the group's population standard deviation (+$10^{-6}$) as in DeepSeekMath (`:43-44`). A
group whose rewards are all equal is "not mixed" (`:45`) and its advantages are set to exactly 0 (`:46`): the float32
mean of eight 0.8s is $6\times10^{-8}$ away from 0.8, which divided by a tiny std would give a spurious 0.06.

*Why the group mean is a valid baseline.* For REINFORCE, $\mathbb E[(r_i-b)\nabla\log\pi(o_i)]$ is unchanged by any
$b$ that does not depend on $o_i$, because $\mathbb E[\nabla\log\pi(o_i)]=0$. The group mean contains $r_i$ itself;
working it out gives $\mathbb E[(r_i-\bar r)\nabla\log\pi(o_i)] = \frac{G-1}{G}\,\mathbb E[r_i\nabla\log\pi(o_i)]$:
the true policy gradient scaled by $7/8$, with much lower variance than no baseline. No critic network is needed —
that is the point of GRPO (DeepSeekMath).

*Why no division by the std* (Dr. GRPO, Liu et al. 2025): dividing by $\sigma$ gives very easy and very hard problems
(small $\sigma$) the largest weight. With our reward levels it would also weight a pure format difference (a group with
rewards {1, 0.8, 1, ...}) exactly like a difference between right and wrong (report §2.1).

**3. Micro-batches** — `pack_microbatches` (`:49-59`) sorts sequences by length and fills micro-batches while
rows × longest row ≤ `max_tokens_per_microbatch` (12,000). `build_microbatches` (`:75-107`) right-pads prompt +
completion (causal attention: real tokens never see later padding, so no mask is needed, `:81`) and lists for every
**generated** token its row, the column whose hidden state predicts it (its position − 1, `:101`), the target id, the
advantage of its sequence and its loss weight (`:104`):
$$w^\text{token}_{i,t}=\frac{1}{n_\text{tok}},\qquad w^\text{sequence}_{i,t}=\frac{1}{n_\text{rollouts}\,|o_i|},$$
where $n_\text{tok}$ and $n_\text{rollouts}$ count **all** $QG$ rollouts of the iteration, kept or dropped
(`:79-80`, and `p2/grpo/trainer.py:214-215`).

**4. Log-probabilities** — `gather_hidden` (`p2/grpo/objective.py:110-116`) runs the transformer body once (bf16 autocast when the model
is bf16) and gathers the $N$ hidden states that predict generated tokens, never the logits of the whole micro-batch.
`chunk_logprobs` (`:119-123`) computes $\log\pi(o_{i,t}) = -\mathrm{CE}(z/\tau, o_{i,t})$ in float32 for a chunk.
`token_logprobs` (`:126-132`) does this without gradients, for $\pi_\text{ref}$ (LoRA off) and, with several updates
per rollout, for $\pi_{\theta_\text{old}}$.

**5. The per-token loss** — `grpo_token_loss` (`:135-158`). The report's Eq. (1),
$$\mathcal L(\theta)=\frac{1}{n_\text{tok}}\sum_{i\in\mathcal M}\sum_{t=1}^{|o_i|}
\Big[-\min\big(w_{i,t}\hat A_i,\ \mathrm{clip}(w_{i,t},1-\varepsilon,1+\varepsilon)\hat A_i\big)
+\beta\,\big(u_{i,t}-\log u_{i,t}-1\big)\Big],$$
maps to the code term by term:

| Term | Meaning | Code |
|---|---|---|
| $w_{i,t}=\pi_\theta(o_{i,t})/\pi_{\theta_\text{old}}(o_{i,t})$ | importance ratio | `ratio = exp(logp_new - logp_old)` `:150` |
| $w\hat A$, $\mathrm{clip}(w)\hat A$ | the two surrogate branches | `unclipped, clipped` `:151` |
| $-\min(\cdot,\cdot)$ | clipped surrogate, sign flipped to minimise | `pg` `:152` |
| $\log u = \log\pi_\text{ref}-\log\pi_\theta$ | log ratio to the reference | `d = logp_ref - logp_new` `:156` |
| $u-\log u-1$ | KL estimator | `kl = expm1(d) - d` `:157` (`expm1` is accurate for small d) |
| $\beta$, sum of both | penalty weight 0.02 | `pg + beta * kl` `:158` |
| $\frac1{n_\text{tok}}\sum_{i\in\mathcal M}\sum_t$ | token-level mean over the iteration | `(loss * mb.weight[part]).sum()` `:183` with weights `:104` |
| $\mathcal M$ | completions of mixed groups | `kept` in `p2/grpo/trainer.py:208` |

Clipping (only active with several updates per rollout): once the ratio has left $[1-\varepsilon, 1+\varepsilon]$ *in the
direction the advantage asks for*, the minimum picks the constant clipped branch and the gradient is 0; ratios that
moved the wrong way are never clipped (`p2/grpo/objective.py:141-143`). $\varepsilon = 0.2$.

**6. The KL estimator: unbiased and non-negative.** With $u = \pi_\text{ref}(o_t)/\pi_\theta(o_t)$ for a token sampled
from $\pi_\theta$ (full-vocabulary softmax, so $\pi_\theta>0$ everywhere):
$$\mathbb E_{o\sim\pi_\theta}[u] = \sum_o \pi_\theta(o)\frac{\pi_\text{ref}(o)}{\pi_\theta(o)} = \sum_o\pi_\text{ref}(o) = 1,
\qquad \mathbb E[-\log u] = \sum_o\pi_\theta(o)\log\frac{\pi_\theta(o)}{\pi_\text{ref}(o)} = \mathrm{KL}(\pi_\theta\|\pi_\text{ref}),$$
so $\mathbb E[u-\log u-1] = 1 + \mathrm{KL} - 1 = \mathrm{KL}(\pi_\theta\|\pi_\text{ref})$: **unbiased** (`:144-146`).
**Non-negative** because $f(u)=u-\log u-1$ is convex with $f(1)=0$ and $f'(1)=0$, so $f(u)\ge0$ for every $u>0$ (the
naive estimator $-\log u$ is also unbiased but negative whenever $\pi_\text{ref}>\pi_\theta$ for the sampled token, so
it is noisier). This is DeepSeekMath's Eq. 4 (which
cites Schulman's "Approximating KL divergence"). Two details if pressed: (a) the identity $\mathbb E[u]=1$ needs samples
from the *untruncated* $\pi_\theta$ — one reason for no top-k/top-p (Q11); (b) autograd differentiates the estimator
only through $\log\pi_\theta(o_t)$: $\nabla f = (1-u)\nabla\log\pi_\theta(o_t)$ (`tests/test_grpo_objective.py:99-108`
checks $\partial/\partial\log\pi = 1-e^d$), whose expectation is $-\sum_o\pi_\text{ref}(o)\nabla\log\pi_\theta(o) =
\nabla_\theta\mathrm{KL}(\pi_\text{ref}\|\pi_\theta)$. Both directions are 0 exactly when $\pi_\theta=\pi_\text{ref}$ and
pull the policy back towards it; this is how DeepSeekMath-style GRPO is usually implemented.

**7. Why the ratio is exactly 1 with one update per rollout.** With `updates_per_rollout: 1` (the config) no
$\log\pi_{\theta_\text{old}}$ is stored: the gradient pass uses its own detached log-probs, `old = logp.detach()`
(`p2/grpo/objective.py:179-180`). Then, with sg = stop-gradient (`detach`), $w = \exp(\log\pi - \mathrm{sg}(\log\pi)) = 1$
in value while $\nabla w = w\,\nabla\log\pi = \nabla\log\pi$. Both branches of the minimum are equal to $\hat A$; `clamp` passes the gradient because $1$ lies inside
$(0.8, 1.2)$, and `torch.minimum` splits the gradient half-half between equal inputs, so the total is unchanged. Hence
$$\nabla_\theta\mathcal L = -\frac1{n_\text{tok}}\sum_{i\in\mathcal M}\hat A_i\sum_t\nabla_\theta\log\pi_\theta(o_{i,t})
\;+\;\beta\,\nabla_\theta(\text{KL term}),$$
the plain policy gradient with the group mean as baseline. The sampling policy *is* the current policy, so
$\pi_{\theta_\text{old}}=\pi_\theta$ (DeepSeekMath also updates once per sampling stage, `p2/grpo/trainer.py:150-152`).
Tested: `tests/test_grpo_objective.py:267-288` (gradient equals a naive REINFORCE graph; a separate no-grad
$\pi_\text{old}$ pass gives the same gradient bit for bit).

**8. Token-level normalisation** (DAPO, Yu et al. 2025). Every generated token of the iteration has the same weight
$1/n_\text{tok}$. Under the original per-sequence mean, token $t$ of completion $i$ weighs $1/(QG\,|o_i|)$: for a correct
answer ($\hat A>0$) a short completion gets a larger per-token push, for a wrong one ($\hat A<0$) a long completion
gets a smaller per-token penalty — a bias towards short right and long wrong answers (Dr. GRPO) (`p2/grpo/objective.py:88-90`). Because
$n_\text{tok}$ also counts the dropped groups (`:85-86`), an iteration with only one mixed group gives a
proportionally smaller gradient instead of amplifying that group (`tests/test_grpo_trainer.py:95-108`).

**9. The two-stage chunked backward** — `accumulate_gradients` (`p2/grpo/objective.py:161-186`). One position has 151,936 logits and an
iteration ~55,000 generated tokens, so logits for all tokens at once are impossible (`:164`). The steps:
1. run the body once with gradient checkpointing (`model.train()` so HF checkpoints, then back to `eval()` because
   generation needs the cache, `:171-173`) → hidden states $H$ (`[N, d]`);
2. cut the graph: `leaf = hidden.detach().requires_grad_(True)` (`:174`); for each chunk of 1,024 positions compute
   logits, log-probs, loss and `backward()` down to `leaf` only (`:176-184`); `leaf.grad` accumulates
   $g = \sum_c \partial\mathcal L_c/\partial H$ and each chunk's logits are freed before the next;
3. `hidden.backward(leaf.grad)` (`:185`): one backward through the body with the accumulated vector.

*Why the gradient equals the plain one.* $\mathcal L = \sum_c\mathcal L_c(H(\theta))$, so by the chain rule
$$\nabla_\theta\mathcal L = \Big(\frac{\partial H}{\partial\theta}\Big)^{\!\top}\sum_c\frac{\partial\mathcal L_c}{\partial H}
= \Big(\frac{\partial H}{\partial\theta}\Big)^{\!\top} g,$$
and step 3 computes exactly this vector–Jacobian product. Only the order of floating-point additions differs
(`tests/test_grpo_objective.py:233-264`: equal to one naive autograd graph, with and without checkpointing, both
normalisations, clip active on some tokens, $\beta > 0$). The LM head is frozen (tied to the embedding), so step 2
computes no weight gradient, only $\partial\mathcal L/\partial H$. Peak extra memory: one chunk of
$1024\times151{,}936$ float32 logits (~0.6 GB) plus its softmax gradient.

**ORIGINAL**; **REUSED** `F.cross_entropy`, autocast, autograd. Papers: DeepSeekMath (objective, KL estimator, one
update), Dr. GRPO (no std, length bias), DAPO (token-level loss).

#### `sampler.py` — which problems to roll out
**Math** (`p2/grpo/sampler.py:1-7`). If one completion solves a problem with probability $p$, a group of $G$ is mixed
with probability
$$P_\text{mixed}(p) = 1 - p^G - (1-p)^G\qquad(G=8:\ p=0.5\to0.992,\ 0.75\to0.900,\ 0.9\to0.570,\ 0.95\to0.337)$$
(`mixed_group_probability`, `:14-16`). Only mixed groups produce gradient, so problems are drawn with weight
$P_\text{mixed}(\hat p) + 0.05$ (`weights`, `:47-52`; the floor keeps every problem in play because an estimate can be
wrong or outdated), where
$$\hat p = \frac{\text{solved} + a}{\text{seen} + a + b}$$
is the posterior mean under a Beta(0.25, 0.25) prior (`p_hat`, `:41-45`). Counts are multiplied by 0.9 at each new
visit, because older rollouts came from an older policy (`update`, `:70-74`). `sample` (`:54-68`) draws $Q$ distinct
problems (without replacement) and, with probability 0.5, shows one of the problem's MetaMathQA wordings (`:62-66`);
the statistics stay with the original problem. "Solved" means reward > 0 (`p2/grpo/trainer.py:206-207`).
`state_dict`/`load_state_dict` (`p2/grpo/sampler.py:76-81`) go into checkpoints. Related idea: DAPO's dynamic sampling (filtering groups
with all-0 or all-1 rewards after sampling); here the filtering is predictive, before sampling. **ORIGINAL.**

#### `trainer.py` — the GRPO loop
**One iteration** (`p2/grpo/trainer.py:187-230`):
1. one seed per iteration, `seed = cfg_seed · 1,000,003 + it`, also re-seeding PyTorch's global generators (`:191-194`);
2. the sampler picks $Q = 8$ problems (`:195`), prompts are encoded with the shared prompt function (`:196`);
3. $Q\times G = 64$ rollouts by sampling at $\tau=0.8$, cap 1,536 tokens (`:197-198`, through `generate`, `:133-142`,
   which passes no top-k/top-p);
4. rewards in float64, shape `[Q, G]` (`:203-204`); rollout $k$ belongs to group $k\,//\,G$; token ids are reused, never
   decoded and re-tokenised (`:202`);
5. advantages and mixed flags (`:205`); sampler statistics (`:206-207`); kept sequences of mixed groups (`:208`);
6. learning rate: linear warm-up over 20 iterations, then constant (`:211-213`);
7. `update(kept, n_rollouts = 64, n_rollout_tokens = all generated tokens)` (`:214-215`);
8. rollouts written to `rollouts/iter_NNNNNN.jsonl.gz` (`:218-222`) and a log row (`:223-230`).

**`update`** (`:144-185`): micro-batches (`:160-161`); a no-grad $\pi_\text{old}$ pass only if
`updates_per_rollout > 1` (`:163-164`); the reference log-probs with LoRA switched off if $\beta>0$ (`:165-167`); then
each pass accumulates all micro-batches into **one** optimizer step (`:170-172`), clips the gradient norm at 1.0
(`:175`), skips the step if the norm is not finite (`:176-178`), and logs loss, KL mean/max, clip fraction, ratio
deviation, grad norm (`:179-184`).

**`__init__`** (`:104-131`): base model bf16 on the GPU (`:109-111`), LoRA (`:115`), gradient checkpointing (`:116`),
AdamW **without weight decay** — the KL term already limits the drift (`:117-118`); validation problems = first
`eval_n` (300) of val (`:119`). **`validate`** (`:232-239`): greedy accuracy on those 300 with the evaluation's scoring —
but in bf16 with the unmerged update and batch `gen_batch_size` (64), not the float32 protocol (Q13).
**`fit`** (`:249-303`): `--resume` loads the newest checkpoint (LoRA, optimizer, sampler, best value) and truncates the
logs to that iteration (`:256-267`); otherwise an existing run is never overwritten (`:268-269`); `config.yaml` is
written (`:270-271`); optional validation at iteration 0 (`:281-284`); checkpoints every 10 iterations, `best.pt` when
the bf16 validation improves, older checkpoints pruned except the last two and every 100th (`:293-302`).
`load_config` (`:56-66`) rejects unknown keys and numbers that YAML read as strings (`3e-6` is a string in YAML,
`3.0e-6` a float).

**Config** (`configs/grpo_think.yaml`): Q = 8, G = 8, τ = 0.8, training cap 1,536 (below the evaluation cap, so
finishing is rewarded with margin), ε = 0.2, β = 0.02, one update per rollout, lr 3e-6, rank 32, α 64.

**Measured in run `grpo_think_a`** (`$R/grpo_think_a/train_log.jsonl`, medians over blocks of iterations): rollouts
41–58 s and update 13–18 s per iteration; 50–61 k tokens generated per iteration; 5–6.5 of 8 groups mixed; KL
estimate 0.001–0.004; gradient norm ~0.07 (never clipped); peak GPU memory 4.9–5.5 GiB during rollouts and 3.9 GiB
during the update; 5 out-of-memory retries in 306 iterations; 100 iterations including three 300-problem validations
took 2 h 15 min. Rollout statistics: mean reward 0.60 → 0.75, finished 73 % → 85 %, mean length 961 → 799 tokens
(iterations 1–20 vs 201–300).

**ORIGINAL**; **REUSED** `torch.optim.AdamW`, `clip_grad_norm_`, `gradient_checkpointing_enable`, `torch.save`.

#### `prepass.py` — optional head start for the sampler
`prepass` (`p2/grpo/prepass.py:30-73`) rolls out every training problem `samples` times (base model or a LoRA
checkpoint) through the trainer's own generation and reward code, and writes `outcomes.json`
`{index: [n_seen, n_solved]}` for the config key `sampler_init`. One seed per chunk of 256 problems, so an interrupted
run redoes a chunk identically (`:44`); a chunk file appears only when complete (`:49-54`). The shipped configs do not
use it (`sampler_init: null`). **ORIGINAL.**

#### `export.py` — the float32 merge
`export_merged` (`p2/grpo/export.py:15-38`) loads the float32 base model on the CPU and adds the update to every
wrapped weight:
$$W \leftarrow W + \frac{1}{n}\sum_{k=1}^{n} s\,B_kA_k \quad\text{(float32, } n \text{ = number of checkpoints)}\quad(\texttt{:35})$$
then saves model + base tokenizer (`:36-37`); the directory loads with plain `from_pretrained`. Several checkpoints
are averaged as products $BA$, not as factors, because the mean of products is the mean of the models' weights
(checkpoint averaging, Izmailov et al. 2018) (`:20-23`).

**Why float32** (report §2.2 "Precision"). The released checkpoint is bf16, so every base weight lies exactly on the
bf16 grid and loading it in float32 is exact. A small update merged and stored in bf16 would be rounded away
(`tests/test_grpo_lora.py:130-150`); in float32 it survives. The export reproduces the logits of the unmerged model to
$6\times10^{-5}$ (report). Measured: ~12 s. **ORIGINAL.**

### 2.5 `p2/medusa`
Notation (`p2/medusa/heads.py:4-6`): $h_t$ = final hidden state at position $t$ (after the last norm, the input of the
LM head); $W_U$ = the frozen LM head (tied with the input embedding $E$ in Qwen3). The base head $W_Uh_t$ predicts
$y_{t+1}$; additional head $k\in\{1,\dots,K\}$ predicts $y_{t+1+k}$ from the same $h_t$, so one call can propose up to
$K+1$ tokens. The assignment's "at least $y_{t+2}$ and $y_{t+3}$" = our heads 1 and 2.

#### `heads.py` — the future-token heads
Two architectures, selected by `config["arch"]` (`p2/medusa/heads.py:8-20`):

* **medusa** (Medusa-1, Cai et al. 2024): $\ \text{logits}_k = W_U\big(h + W^{(2)}_k\,\mathrm{SiLU}(W^{(1)}_k h)\big)$,
  width 4,096, one hidden layer: $1024\cdot4096+4096+4096\cdot1024+1024 = 8{,}393{,}728$ parameters per head
  (`configs/medusa_medusa.yaml`).
* **hydra** (Ankner et al. 2024): $\ \text{logits}_k = W_U\big(h + \mathrm{MLP}_k([\bar h;\ \bar e(y_{t+1});\dots;
  \bar e(y_{t+k})])\big)$, where $\bar x$ = $x$ rescaled to unit root-mean-square (`_unit_rms`, `p2/medusa/heads.py:36-39`) and
  $e(\cdot)$ the input embedding: head $k$ also reads the embeddings of the $k$ tokens before its target — the base
  token and the candidates above it on the proposed path (`:79-81`). Two hidden layers of width 2,048: 10,490,880 /
  12,588,032 / 14,685,184 parameters for $k$ = 1, 2, 3 (`configs/medusa_hydra.yaml`).

Design decisions:
* **Shared frozen $W_U$** (`p2/medusa/heads.py:11-14`, `:51-53`): Medusa gives every head its own vocabulary projection; ours would be
  $151{,}936\times1024 \approx 156$ M weights per head. `lm_head` and `emb` are stored as plain tensors (`detach()`),
  not parameters: invisible to the optimizer, absent from `state_dict()`, so the saved file holds only the MLPs.
* **Zero-initialised last layer** (`:69-71`): an untrained head adds 0 to $h$ and returns exactly the base head's
  logits, so training starts from the original model's own prediction (Cai et al.'s initialisation idea; tested in
  `tests/test_medusa_heads.py:36-41`).
* **Unit-RMS inputs for hydra** (`p2/medusa/heads.py:36-39`): $h$ has RMS ~4, an embedding row ~0.03; unscaled, the first layer would
  hardly see the token embeddings.
* **He (Kaiming) initialisation for hydra** (`:61-66`): keeps the activation scale with unit-scale inputs; PyTorch's
  default made a 2-layer head start several times slower.

Functions: `head_logits` (`p2/medusa/heads.py:74-81`); `count_parameters` (`:84-86`); `save_heads` (`:89-94`: `heads.safetensors` +
`config.json`); `load_heads` (`:97-105`: rebuilds the heads on the given model's $W_U$ and $E$ — call it after the model
is on its final device). **ORIGINAL**; **REUSED** `nn.Linear`, `safetensors`.

#### `data.py` — the hidden-state cache (training data of the heads)
**Purpose.** Run the frozen backbone once, store its own greedy outputs and the hidden states that produced them;
train the heads from disk without the backbone (`p2/medusa/data.py:1-3`).

**Layout** (`:5-16`). For a sequence with generated tokens $c_0,\dots,c_{n-1}$ the cache holds $n$ rows: row $j$ is the
final hidden state at the position just before $c_j$, i.e. the state from which the base head predicts $c_j$ (row 0 =
the last prompt position). Additional head $k$ at row $j$ therefore has target $c_{j+k}$ and previous tokens
$c_j,\dots,c_{j+k-1}$. Files: `hidden.f16` (float16 memmap `[N_total, 1024]`), `tokens.npy`, `offsets.npy`, `meta.json`.

* `HiddenCache` (`:37-51`), `length_batches` (`:58-66`).
* `write_hidden` (`:69-87`): one teacher-forced forward per sequence on `prompt + tokens[:-1]` (the last token is never
  an input, `:73`), **right-padded** (causal attention: no real position sees a later pad, `:79`); rows
  `len(prompt)-1 .. len(input)-1` (`:83`); counts how many rows' base-head argmax reproduces the stored token
  (`:84-85`); stores float16 (`:86`).
* `build_cache` (`:90-139`): either generates greedily with fastgen in float32, or reuses the token ids of a
  `run_eval` result file — after checking that file states greedy decoding, the same thinking mode and cap, float32 and
  this model's fingerprint (`:101-107`). `meta.json` (backbone path + fingerprint, subsets, problem ids, generation
  settings, `argmax_match`) is written **last** and only if `argmax_match ≥ 0.99` (`:134-138`): a directory without it
  is visibly incomplete; the directory must not exist before (`:111`).
* `main` (`:150-176`): `--subset` accepts only `train`, `medusa`, `val` (`:153`), never `test`.

**Why the backbone's own outputs (self-distillation).** Acceptance is an exact match with the backbone's greedy token,
so the heads should predict *those* tokens (thinking style included), not GSM8K reference solutions; the Medusa paper
uses self-distillation for the same reason. The training sequences come from the 1,000 medusa problems, which GRPO
never trained on, so they look like test-time outputs (the code enforces "train or medusa only"; this rationale is
yours to state). Pilot: 1,000 sequences, 983,734 rows, `argmax_match` 0.999997. **ORIGINAL.**

#### `train.py` — training the heads
**Loss** (Medusa-1; `p2/medusa/train.py:10-12`):
$$\mathcal L_\text{heads}=\sum_{k=1}^{K}0.8^{k}\ \frac{1}{|V_k|}\sum_{j\in V_k}-\log p_k\big(c_{j+k}\ \big|\ h_j,\ c_j,\dots,c_{j+k-1}\big),$$
$V_k$ = rows with at least $k$ tokens after them in their sequence (`Rows.left`, `:48-49`). Hydra heads get the
**true** previous tokens (teacher forcing): a proposed path is accepted only up to its first wrong token, so a head's
prediction matters only when the tokens before its target are right (`:11-12`).

* `Rows` (`:39-62`): several caches as one table; `batch` builds `window[:, k]` = token $k$ places ahead (`:56-62`):
  head $k$ uses `window[:, :k]` as previous tokens and `window[:, k]` as target.
* `split_rows` (`:65-73`): 2 % of the **problem ids** are held out, whole problems (so a rephrased version of a monitored
  question is never trained on).
* `epoch_pools` (`:76-81`): an epoch visits chunks of 4,096 consecutive rows in random order, reads 256 batches' worth
  in one disk sweep and shuffles inside that pool (the cache can be larger than RAM, and fully random rows would cost a
  disk seek each, `:4-8`).
* `train_step` (`:89-107`): logits only for 512 rows of one head at a time (`[512, 151936]`), backward after each piece
  (gradients add up, `:98-104`). The factor $0.8^k$ acts only through Adam's $\epsilon$, because the heads share no
  parameter and Adam normalises each parameter's step; it is kept because it is part of the Medusa-1 objective
  (`:90-93`).
* `accuracy` (`:110-133`): per head, cross-entropy and top-1/4/16 accuracy on held-out rows.
* `learning_rate` (`:141-145`): linear warm-up (200 steps) to $10^{-3}$, then half a cosine to 0.
* `train_heads` (`:148-203`): refuses caches of held-out problems (`:153-154`, "course rule") and caches of different
  backbones (`:155`); bf16 frozen weights on the GPU (`:158-162`); AdamW (`:163`); writes `train_log.jsonl`, the heads
  and `train_metrics.json` with the backbone fingerprint of every cache (`:196-202`), which decode/simulate check.
* `main` (`:206-224`): re-checks every cached problem id against today's split (`:216-218`) and the backbone
  fingerprint (`:221`).

Pilot: 4 epochs = 1,880 steps of 2,048 rows, ~500 s per architecture. **ORIGINAL**; **REUSED** AdamW, autocast,
`F.cross_entropy`.

#### `policy.py` — which candidates one round proposes
**Purpose.** `build_tree` is a pure function of the heads' top candidates and a `PolicyConfig`, so the real decoder
and the offline simulator take the same decisions (`p2/medusa/policy.py:8-10`).

* `PolicyConfig` (`:30-51`): `max_depth` (heads used), `c_max[j]` (children per node at depth $j$; all 1 = a chain),
  `mass[j]` (stop adding children once they cover this much head probability), `min_accept[j]` = gate threshold
  $\lambda_j$, `node_budget` (default 64, base token not counted), optional `calibrator`.
* `Tree` (`:60-66`): flattened; node 0 is the base token $b$; a parent always precedes its children; `q[j-1]` = $a_j$.
* `build_tree` (`:77-116`): depth by depth: nodes that are a stop token get no children (`:94-95`); each node at depth
  $j-1$ gets the top `c_max[j-1]` candidates of head $j$ for its own path (`:96-100`); path probability = parent's
  path probability × head probability (`:100`); the node budget keeps the most probable paths that still fit
  (`:101-104`); $a_j$ (`:105`); the gate (`:106-107`); otherwise the level is appended (`:108-115`). The depth is also
  capped by the tokens still allowed before the cap (`depth_cap`, `:90`).
* `accepted_path` (`:119-130`): the verification walk (see `decode.py`).
* `accept_estimate` (`:69-74`) and `fit_calibrator` (`:133-153`): optional calibration of $a_j$.

**Math of the gate.** For a node $i$ the path probability is $P(i)=\prod_{v\in\text{path}(i)}p_{\text{head}(v)}(v)$; for
depth $j$,
$$a_j=\sum_{i:\ \text{depth}(i)=j}P(i)\ \approx\ \Pr(K_r\ge j),$$
because at most one node per depth can be on the accepted path (siblings carry different tokens), so the events "node
$i$ is accepted" are disjoint across a depth. Since every child's probability is ≤ 1 and a node's children sum to ≤ 1,
$a_{j+1}\le a_j$. The gate proposes depth $j$ only if $\hat a_j\ge\lambda_j$ ($\hat a_j$ = $a_j$ or its calibrated
value) and otherwise ends the tree at depth $j-1$ (`:106-107`); with equal thresholds this means "go as deep as the
acceptance estimate stays above $\lambda$" (`configs/policy_grid.yaml:7-10`).

**Why once per round and depth** (`p2/medusa/policy.py:12-21`). In $\rho=\sum_rK_r/\sum_r\gamma_r$ the denominator counts the deepest
proposed depth $\gamma_r$, so proposing depth $j$ costs exactly 1 per round however many nodes it has, and by the
tail-sum formula $\mathbb E[K_r] = \sum_{j=1}^{\gamma_r}\Pr(K_r\ge j)$ it adds $\Pr(K_r \ge j)\approx a_j$ to the
expected numerator. Each depth is thus a (cost 1, gain $a_j$) item, and admitting only depths with $a_j\ge\lambda$
keeps the expected acceptance of what is proposed at least $\lambda$ (if $a_j$ is calibrated). A per-node rule would
not match the metric: dropping one node of a depth that stays proposed saves nothing in the denominator and loses its
acceptance chance. Idea: adaptive candidate length (SpecDec++, Huang et al.), but thresholding the heads' own
probabilities instead of training an acceptance predictor. The node budget is applied **before** the gate, so the gate
(and a calibrator fitted on logged $a_j$) sees exactly the candidates that will be verified (`:84-85`).

**Calibrator** (`fit_calibrator`, `:133-153`): sort the logged $(a_j, \mathbb 1[K_r\ge j])$ pairs of an ungated
policy, cut into bins of ~1,000 samples, pool adjacent bins until both coordinates increase (pool-adjacent-violators,
i.e. isotonic regression on bins); `accept_estimate` interpolates linearly (`:69-74`). It may only be fitted on
training-pool sequences (`p2/medusa/simulate.py:117-124`). **ORIGINAL.**

#### `decode.py` — tree verification and lossless speculative decoding
**One round = one backbone call** (`p2/medusa/decode.py:3-14`). Before a round the base head has fixed the next token
$b$ at hidden state $h$ (for the first round, from the prompt forward).

1. *Propose.* `head_candidates` (`:44-66`) evaluates head $k$ once per candidate path of $k-1$ tokens (a hydra head
   depends on the path; `prev` holds base token + path, `:54`, `:65`), keeps the top $c$ tokens and probabilities of a
   float32 softmax (`:60`); candidate $r$ of path $s$ continues as path $s\cdot c+r$ of head $k+1$. `build_tree` turns
   this table into the tree (`:120`).
2. *Verify.* `tree_forward` (`:74-94`) feeds $b$ and all candidates in **one** forward pass on top of the cached
   prefix.
3. *Accept.* `greedy[i]` = the backbone's argmax after node $i$ (`:123`); `accepted_path` walks from the root
   (`p2/medusa/policy.py:119-130`).
4. *Commit and bonus.* `commit` (`p2/medusa/decode.py:97-102`) keeps prefix + accepted path in the cache; the greedy token after the last
   accepted node is appended as the bonus token and becomes the next round's $b$, with $h$ = that node's hidden state
   (`:127-130`).

**Tree attention mask and position ids** (`tree_forward`, `:83-93`). With $p$ = cached prefix length and $n$ nodes:
$$\text{see}[i, c] = 1 \ \text{for}\ c<p;\qquad \text{see}[i, p+m] = 1\ \Leftrightarrow\ m \text{ is an ancestor of } i
\text{ or } m=i.$$
Built row by row: copy the parent's row (complete because parents precede children), then set the diagonal
(`:84-89`). The mask is **additive**: 0 where allowed, the most negative float where blocked (`:90`), and as a 4-D
tensor `[1, 1, n, p+n]` it replaces the model's causal mask (`:79-80`). Position ids are $p + \text{depth}(i)$
(`:93`): siblings share a position, exactly as if each path were the only continuation of the prefix (and RoPE gives
the keys the right angles). Hence the hidden state of node $i$ is what the backbone computes for prefix ⊕ path($i$),
and `greedy[i]` is the backbone's own next token there (tested to $10^{-4}$:
`tests/test_medusa_decode.py:72-87`).

**Cache commit** (`p2/medusa/decode.py:97-102`). After the pass the cache holds the keys/values of all $n$ nodes. `commit` index-selects
columns $0..p-1$ and $p+i$ for $i$ on the accepted path. The accepted nodes have depths 0, 1, …, $K$, positions
$p..p+K$, so the result is exactly the cache of the plain sequence (tested against a fresh forward after every round,
`tests/test_medusa_decode.py:90-131`). Without it, rejected branches would stay in the cache and later tokens would
attend to them.

**The acceptance walk and why decoding is lossless.** `accepted_path` (`p2/medusa/policy.py:119-130`): start at
$b$; among the children of the current node take the one whose token equals `greedy[current]`; stop when there is
none. Claim: every emitted token equals the AR greedy token at that position. Induction: before a round the committed
sequence $s$ equals the AR greedy output so far and $b=\arg\max p(\cdot\mid s)$ is the AR greedy token. For an
accepted node at depth $d$ with path $b, c_1, \dots, c_d$, `greedy` of that node is $\arg\max p(\cdot\mid s,b,c_1..c_d)$
— exactly the next AR greedy token — and a child is accepted only if it equals it. The bonus token is that same
argmax. So the heads decide only *how many* tokens one call yields, never *which* tokens (`p2/medusa/decode.py:9-11`). The only
exception is floating-point: the tree pass computes the logits in another batching than an AR run, so two logits tied
within ~$10^{-4}$ can resolve differently; the result file counts such problems (`compare_with_ar`, `:187-197`;
pilot: 0 of 40). Consequently accuracy equals the Stage 1 accuracy up to such near-ties, and the "≤ 3 points" rule
cannot be violated by design.

**Counting calls; why $N_\text{AR}=T_\text{AR}$** (`:12-14`). `speculative_decode` (`:105-131`) returns
`1 + len(rounds)` calls (`:131`): the prompt forward produces the first token, then one call per round — rounds without
proposals included — and no call after the final token. AR greedy decoding under the same convention: the prompt
forward gives token 1 and each further token needs one forward of the previous token, so $T$ tokens cost
$1+(T-1)=T$ calls. Therefore the code does not measure AR calls separately: $N_\text{AR}$ := $T_\text{AR}$, the
number of tokens of the AR result file on the same problems (`:187-197`, `:230-235`; without an AR file the Medusa
tokens are used, which is the same by losslessness). For both methods calls are counted per sequence (the decoder
runs one problem at a time, `:280`).

**Cap and stop handling** (`:114-129`): the loop ends when the last token is a stop token or `max_new` is reached; the
tree depth is capped at `max_new - len(tokens)` so nothing is proposed beyond the cap; no bonus token is added if the
accepted path already finished the output (`:128`). Tests: `tests/test_medusa_decode.py:146-184`.

**The command** (`run`, `p2/medusa/decode.py:200-240`; `main`, `:243-289`): loads the float32 model (`:275`), its fingerprint
(`:276`), refuses heads trained on another backbone (`check_heads_backbone`, `:162-172`), checks before decoding that
the AR file holds every problem with the same fingerprint, thinking mode, cap, dtype and decoding
(`check_ar_results`, `:175-184`); decodes `problems[i::n]` for `--shard i/n`, appending one JSON line per problem to a
part file so a killed run resumes (`:213-220`, `read_parts` `:146-159`); part files carry a run id = hash of the
settings and problem list, so files of another run are refused (`:207-209`, `:156-157`); when all shards are done it
writes the result file (rows + metrics) and the per-round log `<out>.rounds.jsonl.gz` (`:221-237`), and prints a
warning if a required head never participated (`:238-239`). **ORIGINAL**; **REUSED** HF forward with a custom 4-D mask,
`DynamicCache`.

#### `simulate.py` — the offline simulator
**Why it can exist** (`p2/medusa/simulate.py:3-9`). Verification is an exact match with greedy tokens, so the cached
greedy tokens $c_0..c_{n-1}$ and hidden rows of a problem determine every round: with base token $c_j$ the heads read
row $j$, the policy builds the same tree as the decoder, and the backbone's greedy token after an accepted node at
depth $d$ is $c_{j+d+1}$ (`:56`). After $K$ accepted tokens the bonus is $c_{j+K+1}$. So policies can be compared in
seconds without running the backbone.

* `simulate` (`:44-61`): the decoder's loop on a cached sequence, same stop/cap tests (`:47-51`).
* `load_sequences` (`:64-72`), `sweep` (`:75-87`: one row per policy with $N_\text{AR}=T_\text{AR}$ = cached tokens),
  `mark_frontier` (`:90-95`: a policy is on the frontier if no other has both $\rho$ and $S_\text{calls}$ at least as
  high), `sweep_cache` (`:98-114`: one candidate table per tree shape — one table as wide as the widest policy would
  cost $16\cdot16$ head-3 evaluations per row instead of 6).
* `require_training_pool` (`:117-124`) and `fit_calibrators` (`:127-134`): calibrators only from train/medusa caches.
* `compare_logs` (`:137-150`): matches simulated and real rounds by the position of their base token.
* `grid_configs` (`:153-160`): a list of policies, or one mapping whose lists are crossed.

**Caveat** (`:11-14`): the cache is float16 and the decoder float32, so a probability within rounding distance of a
threshold, or a near-tie, can differ. Pilot: 28,246 of 28,249 rounds identical on 40 problems. Selection rule: the
policy is chosen on the validation cache only. **ORIGINAL.**

#### `metrics.py` — $\rho$, $\rho_j$, $S_\text{calls}$
**Round record** (`round_record`, `p2/medusa/metrics.py:18-23`): `gamma` = deepest proposed depth (0 if nothing was
proposed), `K` = number of accepted proposed tokens on the committed branch (`len(path) - 1`), `nodes` (tree without
the base token), `leaves` (root-to-leaf branches; 1 for a chain and for an empty tree), `per_depth`, `q` (the $a_j$),
`ended_early` (the accepted branch stopped at a leaf although the tree is deeper elsewhere). The base token — which is
the previous round's bonus/correction token — counts in neither $K$ nor $\gamma$; rejection rounds stay with $K=0$
(`:13-14`), as slide 7 requires.

**Definitions** (slide 7–8):
$$\rho=\frac{\sum_{r=1}^RK_r}{\sum_{r=1}^R\gamma_r}\ (\texttt{:26-29}),\qquad
\rho_j=\frac{|\{r:\gamma_r\ge j,\ K_r\ge j\}|}{|\{r:\gamma_r\ge j\}|}\ (\texttt{:32-35}),\qquad
S_\text{calls}=\frac{N_\text{AR}/T_\text{AR}}{N_\text{Medusa}/T_\text{Medusa}}\ (\texttt{:38-40}).$$
For trees $K_r$ is the depth of the committed branch and $\gamma_r$ the maximum depth, not node counts (slide 7).

**Useful identities** (say them at the board):
* With $n_j = |\{r:\gamma_r\ge j\}|$: $\ \sum_rK_r=\sum_j n_j\rho_j$ and $\sum_r\gamma_r=\sum_jn_j$, so
  $\rho=\sum_jn_j\rho_j/\sum_jn_j$ — $\rho$ is a weighted average of the $\rho_j$ (`scripts/ta_check.py:182-184`
  checks this).
* Since $N_\text{AR}=T_\text{AR}$: $S_\text{calls}=T_\text{Medusa}/N_\text{Medusa}$ = tokens per target call.
* Per problem $T = 1+\sum_r(K_r+1) - b$ and $N = 1+R$, with $b\in\{0,1\}$ = 1 if the last round ended without a bonus
  token. So $S_\text{calls} = 1 + (\sum K_r - \sum b)/N$: **speedup − 1 = accepted tokens per call** (pilot:
  44,615 = 28,289 + 16,357 − 31 exactly).

**Extra readings** in `summarize_rounds` (`p2/medusa/metrics.py:43-64`): `rho_fixed_depth` $=\sum K_r/(D\cdot R)$ with $\gamma_r$ fixed at
the policy's maximum depth $D$ (`:52`); `S_calls_per_branch` with every root-to-leaf branch counted as a call
(`:48-49`, `:56`; the pessimistic reading of "count all target calls, including branches"); candidate counts
`mean_nodes_per_round`, `mean_nodes_per_depth` (averaged over all rounds), `rounds_by_gamma`; head participation
`rounds_using_depth` / `fraction_using_depth` (`:62-64`). `participation_warnings` (`:67-74`) names a head that never
took part (heads 1 and 2 are required by slide 6, "Both required heads must participate"). **ORIGINAL.**

### 2.6 `scripts`
#### `package.py` — building the submission
**Purpose.** Build the files of slides 14–15 from finished artifacts; **all checks run before anything is written**
(`scripts/package.py:1-26`, `:307-326`).

* `clean_commit` (`:261-266`): refuses while tracked files have uncommitted changes; the code zip is `git archive` of
  HEAD (`build_code_zip`, `:269-285`) plus the MetaMathQA rewordings (training data) and optional log files; it must
  contain README, requirements, split indices, configs, `p2/`, `tests/` (`:46`, `:284`). `.gitattributes`
  (`docs/ export-ignore`) keeps this guide out of the archive once it is committed (`git archive` reads the archived tree).
* `check_outputs` (`:114-152`): every row has id/answer/correct/n_tokens; the 1,319 test ids exactly once; stage2 has
  the metric fields; **one protocol** across the three files (thinking, cap, dtype, decoding, prompt suffix,
  `:128-131`); no run overrode the protocol (`:134`); baseline = the original model at the pinned revision
  (`:135-136`); stage1 and stage2 have the same weight fingerprint and differ from the baseline's (`:137-139`); then it
  prints the final table and the gates: Stage 1 gain > 0, Stage 2 accuracy change ≥ −3, $S_\text{calls}$ > 1
  (`:145-151`).
* `main` (`:288-339`): report 4–8 pages (`:309-310`) and `\documentclass[11pt]` (`:311-312`); the policy file equals
  stage2's recorded policy (`:313-315`); `--grpo-model` is stage1's model (fingerprint, `:316-318`); the heads were
  trained on it and are stage2's heads (`:319-323`); the adapter rebuilds the merged weights (`:324-325`).
* `extract_adapter` (`:184-198`): LoRA factors and settings without optimizer state. For $n$ averaged checkpoints it
  concatenates the factors: $[B_1\cdots B_n]\,[A_1;\dots;A_n]/n = \frac1n\sum_kB_kA_k$, i.e. one LoRA pair of rank $nr$
  with scale $\alpha/(rn)$ (`:189-191`). `verify_adapter` (`:201-211`): base + scale·BA = merged weight within
  $10^{-6}$ on a few modules.
* `write_ckpt_zip` (`:233-255`) and the README template (`:48-103`): `grpo/model/`, `grpo/adapter/`, `medusa/` (heads,
  config, train metrics, `policy.yaml`, optional calibrator), loading instructions, base revision, fingerprints,
  SHA-256 of every file. **ORIGINAL**; **REUSED** `git archive`, `zipfile`, `safetensors`.

#### `ta_check.py` — an independent audit
**Purpose.** Check the two zips "as a TA who has only the two zips would" (`scripts/ta_check.py:1-23`): unzip into a
fresh directory, put **only the unzipped code** on the path and point `P2_ARTIFACTS` into it (`:307-308`), then one
PASS / WARN / FAIL line per check, exit 1 on a FAIL.

* `layout` (`:81-107`), `tests` (`:139-144`, pytest inside the unzipped code), `report` (`:213-222`: pages, 11pt,
  font size, leftover `\todo` markers); `commands` (`:118-136`): every `python -m p2.<module>` of both READMEs runs
  `--help` and knows every flag used.
* `outputs` (`:147-210`): recomputes gold from GSM8K, `correct`, the parsed answer from `response`, accuracy and mean
  tokens; $\rho$ from the per-problem `accepted`/`proposed`; the identity $\sum_j\rho_jn_j=\sum K$; $N$, $T$,
  $S_\text{calls}$ with $N_\text{AR}=T_\text{AR}$ from stage1; lossless tokens (WARN only, `:191-192`); one protocol;
  same weights; the gates (Stage 1 gain, $S_\text{calls}>1$ and drop ≤ 3 points, heads 1 and 2 used, `:205-210`).
* `checkpoint` (`:225-288`): README revision and SHA-256s; model fingerprint = stage1/stage2; heads bound to it;
  policy = stage2's; a smoke test where HF `generate` and `speculative_decode` must give the same 24 tokens on two
  validation problems (`:263-271`); base fingerprint = baseline's; base + adapter = merged model for every tensor.
  **ORIGINAL.**

#### `check_fastgen.py` — GPU checks of the generation loop
Uses official **train** problems only (`scripts/check_fastgen.py:1-10`). `identity` (`:87-104`): float32 greedy
fastgen (one cohort, cohorts of 7, and `lean=False`) against `model.generate`, token by token; for a differing row it
prints the first differing position and the logits of the two candidate tokens (`logit_gap`, `:47-51`), which is how
the "near-tie only" claim was verified. `bench` (`:77-85`): throughput and peak memory. The numbers in the fastgen
docstring come from here. **ORIGINAL.**

### 2.7 `tests`: what they prove
`python -m pytest -q` runs 166 test functions (320 test cases with parametrisation, per the report) on the CPU in about
two minutes (README). Model-based tests use the tiny random Qwen3 (`p2/common/tiny.py`); several "chaotic" variants
scale some weights so that the next token depends on the whole context and off-by-one errors cannot hide
(`tests/test_fastgen.py:22-32`, `tests/decoding_helpers.py:24-32`). The principle throughout: compare the optimised
code with an **independent naive reference** (one unpadded sequence at a time, full logits, plain autograd, plain AR
loop without cache). Tests do not read the test split's questions except as text for the TF-IDF statistics.

| File | What it proves (def line of the key tests) |
|---|---|
| `test_answer.py` | parser rules on 17 cases: `####`, commas, `$`, boxed with nested braces, hyphens, thinking tags, unclosed `<think>` (`:28`, cases `:5-24`) |
| `test_data.py` | stored split is a partition with the right sizes (`:25`, `:32`); forced problems in val (`:41`); excluded entries carry evidence (`:47`); clusters never split, deterministic (`:68`); the rule catches copies and rewordings, not unrelated questions (`:98`); the leak checker passes clean files and **fails on planted leaks** (number-changed val question, rewording of a val problem, val problem in train) (`:115`) |
| `test_eval.py` | `accuracy_by_cap` = cut and re-parse (`:25`); `evaluate` rows and extras (`:43`); paired bootstrap (`:68`); compare CLI (`:78`) |
| `test_fastgen.py` | greedy output token-identical to HF `generate` on a ragged batch with stop tokens (`:97`); HF reference path and other cohort sizes (`:106`); frequent re-packing (`:114`); eviction keeps outputs aligned with prompts (`:121`); sampling reproducible per seed (`:129`); **default sampling follows softmax(z/T) over the full vocabulary even when the model carries Qwen's generation_config** (`:145`); top-k/top-p truncate correctly (`:166`); LoRA hooks give HF's tokens (`:209`); a wrapper without hook is refused (`:236`); OOM split gives the same tokens (`:246`) |
| `test_grpo_fastgen.py` | the trainer's default sampler samples from the **trained** policy in the prompt pass and in the lean step (frequencies within 4 s.e. of the exact probability) (`:39`); in bf16 a small update is applied unmerged and sampling follows the LoRA policy, not the merged or original model (`:92`) |
| `test_grpo_lora.py` | 7 projections per layer wrapped, rest frozen (`:47`); fresh LoRA leaves logits bit-identical (`:66`); init depends on the seed only (`:73`); factors reproduce the forward pass (`:84`); switching off restores the base model exactly, also after an exception (`:96`); a bf16 merge is not the forward pass (`:130`); export round trip and averaging (`:168`, `:190`) |
| `test_grpo_objective.py` | reward table (`:33`); advantages by hand, all-equal groups exactly 0 (`:46`, `:57`, `:64`); clip and sign conventions with gradients (`:80`); KL term value/gradient and unbiasedness (`:99`, `:111`); micro-batch layout and weights (`:129`); chunked log-probs = full logits (`:213`); **two-stage gradient = naive autograd** (`:235`); **single update = plain policy gradient** (`:267`); KL and A-gradient vanish while B = 0 (`:291`); bf16 agrees with float32 up to rounding (`:311`) |
| `test_grpo_sampler.py` | $P_\text{mixed}$, weights, Beta posterior, decay, sampling without replacement, frequencies follow weights, rewordings, state round trip (`:16`–`:122`) |
| `test_grpo_trainer.py` | **learning sanity**: a reward for one token raises its probability, a sign error would drive it to 0 (`:36`); two updates per rollout use the clipped surrogate, statistics recomputed by hand (`:55`); loss is a mean over all rollouts (`:95`); resume = uninterrupted run (same rollouts, logs, weights) (`:123`); run directory, checkpoints, warm-up (`:157`); real reward path with a dropped group (`:191`); validation and `best.pt` (`:246`); shipped configs valid (`:270`) |
| `test_grpo_prepass.py` | output files, resume, sampler hand-over (`:38`); rollouts from a LoRA checkpoint (`:82`) |
| `test_medusa_heads.py` | untrained head = base head (`:37`); shapes (`:45`); parameter counts, no frozen weight in the state (`:62`); save/load (`:74`) |
| `test_medusa_train.py` | cache rows predict their tokens, row 0 = last prompt position (`:105`); cache from a result file is identical (`:130`); a result file of another model is refused (`:146`); targets/previous tokens (`:182`); problem holdout (`:196`); training lowers every head's loss and raises top-1, hydra uses its previous tokens and medusa does not (`:230`); deterministic (`:266`); refuses held-out problems (`:277`) |
| `test_medusa_policy.py` | chain and tree layouts (`:27`, `:33`, `:47`); mass rule (`:60`); **gate once per round and depth** (`:73`); calibrated gate (`:92`); node budget before the gate (`:105`, `:117`); nothing below a stop token (`:125`); depth cap (`:136`); acceptance walk (`:141`); calibrator (`:153`, `:164`, `:197`) |
| `test_medusa_decode.py` | **tree pass = plain forward on every path** (`:73`); **cache after commit = plain cache** (`:91`, `:112`); **output = AR greedy** for 8 kinds of heads × 6 policies (`:137`); caps and stop tokens like AR and HF `generate` (`:148`, `:167`); oracle heads give the predicted number of calls (`:196`); gated rounds are calls with $\gamma=0$ (`:219`); a wide tree finds what a chain misses (`:234`) |
| `test_medusa_simulate.py` | the simulator returns the decoder's round log exactly (18 head/policy pairs) (`:84`); caps and stops (`:96`); sweep metrics = decoder metrics, frontier (`:106`); calibrators only from training-pool caches (`:157`); CLI refuses to fit on held-out sequences (`:318`) |
| `test_medusa_metrics.py` | $\rho$ with rejection and gate-closed rounds (`:19`); $\rho_j$ (`:26`); $S_\text{calls}$ (`:32`); full summary incl. per-branch calls (`:38`); participation warnings (`:65`) |
| `test_medusa_cli.py` | shards, resume, result files (`:50`); agreement with the AR run (`:105`); unusable AR file stops before decoding (`:116`); another problem list cannot touch a finished run (`:135`); heads of another backbone refused (`:157`) |
| `test_package.py` | averaged adapter rebuilds the export (`:29`); calibrator inlined (`:60`); README command parsing (`:72`); PDF page count (`:81`) |

## 3. Likely TA questions

Short answers (2–5 sentences) with the line to point at. Answer in your own words; the numbers are the validation
numbers of section 1.5 unless stated.

### A. Rules, authorship, data
**Q1. Did you write this code yourself? What is reused?**
Honestly: the code was written by an AI coding assistant (Claude Code) under my direction; I decided or approved the
design, ran the experiments, checked the results and studied every module — the rules allow this with disclosure,
which the report makes (`report/report.tex:503-518`). Reused are libraries only (PyTorch, transformers, datasets/hub,
scikit-learn, MiniLM, safetensors, NumPy, PyYAML); everything in `p2/` was written for the project, with ideas from the
cited papers (section 1.6). No code comes from TRL, PEFT, the Liger GRPO example or the Medusa repository — those
packages are not even installed (`requirements.txt`). Be ready to say concretely which choices were yours.

**Q2. How do you know nothing from the test set leaked into training?**
(1) The test split is decoded only in final runs: `--subset test` needs `--final` (`p2/eval/run_eval.py:85-86`,
`p2/medusa/decode.py:259-260`) and caches cannot be built from test (`p2/medusa/data.py:153`). (2) Before that, test
questions were read only as text: 120 train problems that are near-duplicates of test problems were excluded
(`p2/data/make_split.py:72-82`) and rewordings near val/test dropped (`p2/data/metamath.py:62-72`). (3) An independent
check compares all 53,901 training questions with all 2,519 held-out questions, with a positive control: 0 violations
(`p2/data/leakcheck.py:49-64`). (4) Head training and calibrator fitting refuse held-out problems
(`p2/medusa/train.py:153-154`, `p2/medusa/simulate.py:117-124`). Admit the limits: the rule is a similarity heuristic,
and what Qwen3 saw in pre-training is outside anyone's control.

**Q3. Your closest training question has TF-IDF 0.3495, just under 0.35. Isn't the threshold arbitrary?**
The thresholds are deliberately loose: 10 % of official train problems have a neighbour within the rule
(`p2/data/neardup.py:7-8`), so pairs near 0.35 typically share a topic or template, not a problem. The builders already
remove everything from 99.9 % of a threshold (`:26-29`) and the checker confirms nothing reaches 100 %. The rule was
fixed before training; another threshold would move a handful of problems, not the conclusions.

**Q4. Why exclude 120 train problems, force 300 into validation, and keep clusters together?**
Slide 4: held-out problems and their variants must not be trained on; a near-copy of a test problem is such a variant.
The 300 forced problems had been used for exploratory measurements before the split existed, so they may have
influenced decisions and must be validation (`p2/data/make_split.py:27-30`); six of them resemble test problems and
stay in val (listed in the meta block, `:103`). Whole near-duplicate clusters go to one subset (`:51-63`), so no val
problem has a paraphrase in train or medusa that would inflate validation accuracy.

**Q5. Are the MetaMathQA rewordings allowed, and can they leak?**
Slide 4 allows public math data such as MetaMathQA. Only GSM_Rephrased rows whose seed (quoted verbatim, an exact
lookup) is in train or medusa are kept (`p2/data/metamath.py:41`, `:51-52`), with the seed's gold number only
(`:59-60`), and rewordings close to any val/test question are dropped (`:62-72`). They are part of the leak check
(47,748 rows, 0 violations).

### B. Stage 1 design
**Q6. Where is the clipping? Is this still GRPO?**
With one update per rollout (`updates_per_rollout: 1`) the sampling policy is the current policy, the ratio is exactly
1 and the clip never activates (`p2/grpo/objective.py:179-180`); the step is the policy gradient with the group-mean
baseline plus the KL penalty — the on-policy case of GRPO, and DeepSeekMath also takes one update per sampling stage
(`p2/grpo/trainer.py:150-152`). Several passes with the active clip are implemented and tested
(`tests/test_grpo_trainer.py:55`) but not used. Rollouts take about three quarters of an iteration, so extra passes
would be cheap, but they reuse stale samples; one pass is the simple, strictly on-policy choice.

**Q7. Why subtract the group mean but not divide by the std?**
The mean is a baseline: it removes "how easy is this problem" and reduces variance (the expected gradient is the true
one times $(G-1)/G$). Dividing by the group std up-weights groups with small spread — very easy or very hard problems —
a bias identified by Dr. GRPO; with the 0.8 level it would also turn a pure format difference into a full-size
advantage (`p2/grpo/objective.py:33-40`).

**Q8. Why token-level normalisation?**
The loss is one mean over all generated tokens of the iteration (`p2/grpo/objective.py:104`), as in DAPO. A
per-sequence mean weights each token by $1/|o_i|$, which pushes short correct answers harder and penalises long wrong
answers less per token (Dr. GRPO's length bias, `:88-90`). Dropped groups count in the denominator, so an iteration
with few mixed groups takes a smaller step.

**Q9. Why this KL estimator, and is it unbiased?**
For tokens sampled from the full-vocabulary $\pi_\theta$, $\mathbb E[u]=\sum\pi_\text{ref}=1$, so
$\mathbb E[u-\log u-1]=\mathrm{KL}(\pi_\theta\|\pi_\text{ref})$; and $u-\log u-1\ge0$ because it is convex with minimum
0 at $u=1$ (`p2/grpo/objective.py:144-146`, `:156-157`; `tests/test_grpo_objective.py:111`). It needs only the two
log-probs of the sampled token. If pressed: its autograd gradient $(1-u)\nabla\log\pi_\theta$ has expectation
$\nabla\mathrm{KL}(\pi_\text{ref}\|\pi_\theta)$ (the reverse direction); both vanish at $\pi_\theta=\pi_\text{ref}$ and
pull towards the reference, and this is the usual GRPO implementation.

**Q10. Why β = 0.02, and why no weight decay?**
The KL term keeps the policy near the original model, a guard against reward hacking and degenerate thinking traces;
weight decay would add a second, less interpretable pull, so it is off (`p2/grpo/trainer.py:117-118`). The measured
KL estimate stays 0.001–0.004 per token over 300 iterations. β is a starting value of the config; say whether you
tested others (there is no β ablation in the logs so far).

**Q11. Why not top-p (or top-k) sampling in rollouts?**
The loss differentiates $\log\pi_\theta$ with $\pi_\theta=\mathrm{softmax}(z/\tau)$ over the full vocabulary
(`p2/grpo/objective.py:119-123`). Truncated sampling would draw from another distribution: the gradient would be
off-policy without correction, the ratio-1 shortcut wrong, and the KL estimator's $\mathbb E[u]=1$ would fail.
Qwen3's `generation_config.json` silently sets top-k 20, top-p 0.95, T 0.6, so the loop never reads it
(`p2/common/fastgen.py:303-304`) and a test checks the full-softmax distribution with that config loaded
(`tests/test_fastgen.py:145`).

**Q12. What does the 0.8 reward do?**
A correct answer found only by a fallback rule earns 0.8 instead of 1.0 (`p2/grpo/objective.py:18-27`). Correctness
still dominates, but in an all-correct group a format difference now makes the group mixed and nudges the model
towards `#### n` with small advantages. Validation: strict-format rate 52.9 % → 90.9 %, strict accuracy 47.2 % → 78.1 %;
the lenient headline does not depend on format. A consistent format also means the parser's fallback rules (which can
grab a wrong "last number") are rarely needed.

**Q13. Why does the in-training validation disagree with the float32 evaluation?**
They are different computations: the trainer validates the bf16 base with the update unmerged, batch 64, first 300 val
problems (`p2/grpo/trainer.py:232-239`, `:109-111`); the protocol evaluates the float32 merged export, batch 20, all
1,200. bf16 logits are accurate to ~0.5 so ~0.5 % of greedy tokens flip and trajectories diverge
(`p2/common/fastgen.py:46-47`), and a small update added in bf16 is partly rounded away. On the same 300 problems:
iteration 100 bf16 81.0 % vs float32 80.3 %, iteration 300 78.3 % vs 80.3 % (strict 75.3 % vs 78.7 %); the report's
non-thinking run had strict 56.0 % vs 65.3 %. Hence checkpoints are chosen only by float32 evaluations of exports.

**Q14. Why LoRA and not full fine-tuning?**
An 8 GB GPU: full fine-tuning with AdamW needs float32 master weights, two moments and gradients for 0.6 B parameters
(~10 GB) before activations, plus a reference copy for the KL term and the KV caches of 64 rollouts. LoRA trains
20.2 M float32 parameters, and the reference policy is the same network with the update switched off
(`p2/grpo/lora.py:67-78`). B = 0 starts training exactly at the original model. PEFT is explicitly allowed (slide 2).

**Q15. Why is your learning rate so small (3e-6)?**
Adam moves every LoRA entry by up to about one learning rate per step whatever the gradient scale, and the change of
$sBA$ adds up over rank 32 and 196 modules, so the policy moves a lot per step (report: a rank-64 test reached a KL
estimate of 0.003 after one step at 2e-5). At 3e-6 the per-token KL is 0.001–0.004 after hundreds of steps and the
gradient norm (~0.07) never reaches the clip. The 20-iteration warm-up softens Adam's first steps, which are
full-size sign steps.

**Q16. Why τ = 0.8, G = 8, Q = 8 and a training cap of 1,536? Why does a cut-off rollout get reward 0?**
$G=8$ makes a group mixed with high probability for medium problems ($P_\text{mixed}$ = 0.99 at $p=0.5$, 0.90 at
0.75; `p2/grpo/sampler.py:14-16`). τ = 0.8 trades off: below 1 to keep 1,000-token traces from derailing on tail
tokens, above Qwen's 0.6 to keep the diversity a group needs; the loss uses the same τ. 8 × 8 = 64 rollouts = one
generation cohort (`gen_batch_size: 64`). The cap below the evaluation cap rewards finishing with margin. These are
starting values; say which ones you varied. *Why does a truncated rollout get 0?* The evaluation counts an answer that
never closes `<think>` as wrong (16.4 % of the original model's validation answers); 0 for cut-off completions teaches
the model to finish (`p2/grpo/objective.py:25`): unclosed 16.4 % → 8.2 %, mean length 972 → 728, finished 82.3 % →
91.8 %.

**Q17. What is the problem sampler and does it bias the result?**
Problems are drawn with weight $P_\text{mixed}(\hat p)+0.05$, $\hat p$ a Beta(0.25, 0.25) posterior with decayed
counts (`p2/grpo/sampler.py:41-52`, `:70-74`), because all-equal groups give no gradient. It changes how often
training problems are seen (a curriculum), not the per-problem gradient, and never touches validation or test, so it
cannot bias the evaluation. Related to DAPO's dynamic sampling, but predictive instead of filtering after sampling.

**Q18. How did you pick the checkpoint, and is the improvement significant?**
Only validation is used: float32 exports are evaluated on the 1,200 val problems under the protocol and compared with
a paired bootstrap (`p2/eval/compare.py:14-25`); the test split is read once at the end, and the submission rule
(thinking line if ≥ 3 points better than the original on validation) was committed before training
(`configs/eval_protocol.yaml:24-27`). Iteration 300 vs the original: +5.50 points, 95 % interval [+3.50, +7.58]
(115 problems solved only by GRPO, 49 only by the original). With three candidates (77.3 / 78.0 / 78.8 %) the
selection effect is small against a 4–5.5 point gain.

**Q19. Why thinking mode?**
The original model is much stronger with thinking (73.3 % vs 63.5 % on val), so that is the relevant baseline under
matched settings; the price is ~1,000 tokens per answer, which the custom generation loop makes affordable. The
protocol also fixed a non-thinking fallback line in advance (`configs/eval_protocol.yaml:11-16`, `:24-27`).

**Q20. Why greedy, float32 and a fixed batch size in the evaluation?**
Single-response accuracy without voting (slide 5); greedy makes it deterministic, so no seeds or means are needed.
Float32 because bf16 flips ~0.5 % of greedy tokens and would round away the merged update, while loading the bf16
checkpoint in float32 is exact. Even float32 logits move by ~$10^{-4}$ with the batch composition, so the batch size
is part of the protocol (`configs/eval_protocol.yaml:9`, `p2/eval/run_eval.py:10-12`).

**Q21. Why is lenient accuracy the headline? What about an unclosed `<think>`? Is thinking counted in $\bar T$?**
The original model often answers with `\boxed{}` instead of `####`; strict accuracy would measure format as much as
math (original: strict 47.2 % vs lenient 73.3 %) and would exaggerate the GRPO gain; the same parser serves every
system (`p2/common/answer.py:60-77`) and strict accuracy is reported next to it. An unclosed `<think>` gives no answer,
hence incorrect (`:43-44`). $\bar T$ counts every generated token, thinking and stop token included
(`p2/common/results.py:9`, `:26`), as slide 7 asks.

### C. Implementation
**Q22. Why your own generation loop? Is it the same computation as HF `generate`?**
640–715 tok/s against 200 for `model.generate` (bf16, 24 rows), 1,290–1,351 with 48 rows (`p2/common/fastgen.py:28-34`),
from evicting finished rows, an in-place cache and no K/V copies. It applies HF's operations in HF's order to the same
weights and uses the stock HF model for the prompt; float32 greedy output was token-identical to `generate` on 32
prompts / 15,189 tokens, and only near-ties (gap < ~$10^{-4}$) can differ (`:39-47`; `tests/test_fastgen.py:97`).

**Q23. How do you know rollouts come from the policy the loss differentiates?**
Same distribution and temperature (`p2/common/fastgen.py:199`, `p2/grpo/objective.py:122`); the LoRA update is
applied in the decode step through the `lora_factors` hook, unmerged, like the training forward
(`p2/common/fastgen.py:66-90`); tests compare sampled frequencies with exact policy probabilities in float32 and bf16
(`tests/test_grpo_fastgen.py:39`, `:92`). Honest caveat: on the GPU the sampler and the training forward are
different bf16 kernels, so log-probs agree only up to bf16 rounding, and no importance correction is applied.

**Q24. Why is the LoRA update never merged during training (the "bf16 grid")?**
The base weights are bf16 (8-bit mantissa); adding a tiny update and rounding back loses every entry below half a
grid step — an update of relative size $10^{-4}$ keeps only cosine 0.23 with what was intended
(`p2/common/fastgen.py:72-74`; `tests/test_grpo_lora.py:130`). So the update is added as a separate low-rank output
$s(xA^\top)B^\top$. The final export merges in float32, where it survives (`p2/grpo/export.py:35`).

**Q25. How do you fit log-probs and gradients for ~55,000 tokens × 151,936 logits into 8 GB?**
Micro-batches of ≤ 12,000 padded tokens with gradient checkpointing; the hidden states are detached at a leaf, the
loss is computed and back-propagated to the leaf in chunks of 1,024 positions, then one backward through the body
with the accumulated gradient (`p2/grpo/objective.py:161-186`). By the chain rule this is exactly the gradient of the
total loss — a vector–Jacobian product with the summed vector — and a test compares it with plain autograd
(`tests/test_grpo_objective.py:235`).

**Q26. Why left padding in generation but right padding in training?**
In generation every row must end with a real token so the last position gives that row's next token; positions count
from the first real token (RoPE unaffected) and pads get mask $-\infty$ (`p2/common/fastgen.py:221-232`). In training
and the teacher-forced cache pass, attention is causal, so real tokens never see later padding: right padding needs
no mask and no position shift (`p2/grpo/objective.py:81`, `p2/medusa/data.py:79`).

**Q27. Can training be resumed exactly? What happens on out-of-memory?**
Every random choice is a function of (seed, iteration) (`p2/grpo/trainer.py:191-194`); checkpoints hold LoRA,
optimizer and sampler state and logs are truncated to the checkpoint (`:256-267`); a test shows 3 + 1 resumed
iterations = 4 uninterrupted ones (`tests/test_grpo_trainer.py:123`). On OOM a cohort is split in two and both halves
restart from their prompts (`p2/common/fastgen.py:340-348`). Caveat: with sampling a split changes the random draws,
so exact equality assumes the same OOM events (5 retries in 306 iterations of the run).

**Q28. What does `weights_fingerprint` buy you?**
A SHA-256 over all parameters (`p2/common/modelio.py:26-33`) proves bit-identity of weights across files: stage1 and
stage2 must match (`scripts/package.py:137-138`); heads are refused on a backbone they were not trained on
(`p2/medusa/decode.py:162-172`); caches must come from the model in use (`p2/medusa/train.py:221`). Heads of another
backbone would decode without error, only with near-zero acceptance.

### D. Stage 2
**Q29. What exactly do the heads predict, from what, and why teacher forcing?**
Head $k$ reads the final hidden state $h_t$ that the base head uses for $y_{t+1}$ and predicts $y_{t+1+k}$
(`p2/medusa/heads.py:4-6`); heads 1 and 2 are the required $y_{t+2}$, $y_{t+3}$. Medusa heads add a residual MLP to $h$
and reuse the frozen LM head; hydra heads also read the embeddings of the tokens before their target on the proposed
path (`:74-81`). They are trained with the true previous tokens because a deeper candidate matters only if everything
above it was accepted, i.e. equal to the true greedy tokens (`p2/medusa/train.py:11-12`).

**Q30. Why share the frozen LM head instead of one projection per head? Why hydra over medusa heads?**
A vocabulary projection is 151,936 × 1,024 ≈ 156 M parameters, a quarter of the backbone, per head
(`p2/medusa/heads.py:11-14`). Sharing keeps heads at 8–15 M parameters and makes an untrained head exactly the base
head. In the pilot hydra heads were more accurate at every depth (held-out top-1 73.7/58.7/50.3 % vs 67.9/44.8/31.8 %)
and gave a better $\rho$–$S_\text{calls}$ frontier, at 37.8 M vs 25.2 M parameters: reading the path's token
embeddings tells a deeper head which tokens it continues (Hydra, Ankner et al.).

**Q31. Trainable parameters and candidate counts?**
Hydra: 10,490,880 + 12,588,032 + 14,685,184 = 37,764,096; medusa: 8,393,728 per head (`p2/medusa/heads.py:84-86`,
`train_metrics.json`); the backbone is frozen. Candidate counts are in stage2.json: mean nodes per round and per
depth, rounds by $\gamma$ (`p2/medusa/metrics.py:57-60`).

**Q32. Why train the heads on the model's own greedy outputs?**
Acceptance is an exact match with the backbone's greedy token, so the target is what the backbone itself generates
(thinking style included), not the GSM8K reference text — self-distillation as in the Medusa paper. The cache stores
those tokens and the hidden states that produced them, verified by `argmax_match ≥ 0.99`
(`p2/medusa/data.py:84-85`, `:134-136`), on the 1,000 medusa problems that GRPO never trained on (~1 M rows in the
pilot; rewordings can be added with `--rephrased 1`, `:154`; val/test sequences are refused,
`p2/medusa/train.py:153-154`, `:216-218`).

**Q33. Is decoding really lossless? Then why report problems that differ from AR?**
Each accepted token and the bonus token equal the backbone's greedy argmax given the true prefix (induction,
section 2.5; `p2/medusa/decode.py:9-11`), so heads change only speed and the 3-point accuracy rule cannot be broken by
design. But the tree pass computes logits in another batching than the AR run (Medusa batch 1, AR batch 20), so a
float32 near-tie can resolve differently and the rest of that answer then differs; such problems are counted
(`:187-197`; pilot: 0 of 40).

**Q34. How is a whole tree verified in one call, and why the commit step?**
All nodes go through one forward pass with an additive 4-D mask that lets a node see the prefix, its ancestors and
itself, and with position ids prefix + depth (`p2/medusa/decode.py:83-93`); each node's hidden state is then what the
backbone computes for prefix + that path (`tests/test_medusa_decode.py:73`). Afterwards the cache holds all nodes,
including rejected branches at overlapping positions, which later tokens would attend to; `commit` keeps prefix +
accepted nodes (consecutive depths), so the cache is exactly the plain sequence's (`p2/medusa/decode.py:97-102`;
`tests/test_medusa_decode.py:91`, `:112`).

**Q35. How do you count calls, and why is $N_\text{AR}=T_\text{AR}$? Did you measure it?**
Convention: the prompt forward produces the first token, then AR needs one forward per further token, and no call
follows the final token, so $T$ tokens cost $T$ calls (`p2/medusa/decode.py:12-14`). Speculative decoding: prompt
forward + one call per round, including rounds without proposal (`:131`). $N_\text{AR}$ is derived from the AR
tokens, not measured (`:230-235`), and `ta_check` recomputes it the same way (`scripts/ta_check.py:185-190`).

**Q36. A tree of 272 nodes counts as one call — isn't $S_\text{calls}$ then misleading?**
The assignment counts target calls, and a tree is one forward pass; but compute per call grows with the nodes. So we
also report $S_\text{calls}$ with every root-to-leaf branch as a call and the nodes per round
(`p2/medusa/metrics.py:48-49`, `:56-57`). For a chain both readings coincide; for the pilot's trees the per-branch
value fell to 0.01–0.43. Argue the final policy with both numbers; no wall-clock claim.

**Q37. How are $K_r$ and $\gamma_r$ defined for trees? What about a round without proposal?**
$\gamma_r$ = deepest proposed depth, $K_r$ = accepted proposed tokens on the committed branch; base/bonus tokens are in
neither (`p2/medusa/metrics.py:18-23`), as slide 7 says. A rejection round keeps its $\gamma_r$ with $K_r=0$; a round
where the gate proposes nothing has $\gamma_r=K_r=0$ — nothing in $\rho$, but one call
(`tests/test_medusa_decode.py:219`).

**Q38. Isn't a gated proposal policy gaming $\rho$?**
The gate does raise $\rho$: it proposes depth $j$ only when the estimated acceptance $a_j$ reaches a threshold
(`p2/medusa/policy.py:105-107`). It is legitimate — slide 6 allows "adaptive proposal policies", $\rho$ is defined with
the proposed depth, and adaptive lengths are a published idea (SpecDec++) — but not free: every gated round is still a
call, so $S_\text{calls}$ falls (pilot: gate 0.999 → $\rho$ 99.7 %, $S$ 1.18; no gate → $\rho$ 44.8 %, $S$ 2.34). We
report what exposes the trade-off ($\rho$ with fixed $\gamma$, per-branch $S$, fraction of rounds using each depth,
frontier), choose the threshold on validation, and require heads 1 and 2 to participate
(`p2/medusa/metrics.py:67-74`).

**Q39. Why is your $\rho$ so high when $S_\text{calls}$ is only ~1.2?**
They measure different things: $\rho$ = accepted/proposed, while $S_\text{calls}-1$ = accepted tokens per call
(exactly $S = 1+(\sum K-\sum b)/N$, section 2.5). A strict gate proposes rarely — in the pilot's 0.999 policy only
16 % of rounds proposed anything — and what it proposes is almost always right: high $\rho$, few tokens per call.
Show the frontier of the sweep (`p2/medusa/simulate.py:90-95`).

**Q40. Why is the gate decided once per round and depth, not per node?**
Because of how $\rho$ counts: depth $j$ costs exactly 1 in the denominator per round ($\gamma_r$ is a max depth) and
gains $\Pr(K_r\ge j)\approx a_j$ in expectation ($\mathbb E[K_r]=\sum_j\Pr(K_r\ge j)$). So "propose depth $j$ iff
$a_j\ge\lambda$" is the right unit, and since $a_j$ cannot grow with $j$ the proposed depths form a prefix
(`p2/medusa/policy.py:12-21`; `tests/test_medusa_policy.py:73`).

**Q41. Why does $\rho_j$ fall with $j$?**
$\rho_j$ is the fraction of rounds proposing depth $j$ that accept all of $1..j$, so it compounds every level above,
and deeper heads predict further ahead from the same $h$. A gate flattens the decrease because deep levels are
proposed only when confident (pilot, gate 0.9: 93.5/90.9/89.1 %). $\rho$ is the $n_j$-weighted average of the
$\rho_j$ (`scripts/ta_check.py:182-184`).

**Q42. What is the simulator and why trust it?**
Acceptance is an exact match with greedy tokens, so the cached greedy tokens and hidden states of a validation run
determine every round; the simulator replays the decoder's loop with the same `build_tree` and `accepted_path`
(`p2/medusa/simulate.py:44-61`) and evaluates dozens of policies in minutes. Tests require identical round logs
(`tests/test_medusa_simulate.py:84`); on real data 28,246 of 28,249 rounds matched (float16 cache vs float32 decoder).

**Q43. What is the calibrator, and why only on training-pool data?**
It maps a raw $a_j$ to the observed acceptance frequency by isotonic regression on bins (`p2/medusa/policy.py:133-153`),
so that thresholds mean what they say. Fitting it on validation and then choosing thresholds on validation would use
the same data twice, so fitting refuses held-out caches (`p2/medusa/simulate.py:117-124`). State in the report whether
the final policy uses one.

**Q44. Did you train the heads on your Stage 1 model? Did backbone weights change?**
They must be trained on a cache of the Stage 1 export; `train_metrics.json` records each cache's backbone fingerprint
(`p2/medusa/train.py:196-202`) and decode/package/ta_check refuse heads of another backbone
(`p2/medusa/decode.py:162-172`, `scripts/package.py:319-321`). The pilot numbers used the original model only to shake
down the pipeline. The backbone is frozen, so stage1 and stage2 have the same fingerprint and the GRPO (AR) row is the
AR baseline of the same weights.

**Q45. Do you have a wall-clock speedup?**
No claim — timing is optional (slide 8). The decoder runs one problem at a time through HF's forward plus Python tree
logic (pilot ~44 tok/s), while AR evaluation uses batched fastgen (420–525 tok/s, 20 rows), so a wall-clock comparison
would measure batching, not the method; `decode_seconds` is recorded for transparency (`p2/medusa/decode.py:236`).

## 4. Glossary

**Symbols (Stage 1).**

| Symbol | Meaning (value) | Code |
|---|---|---|
| $q$, $o_i$, $o_{i,t}$, $\lvert o_i\rvert$ | question; $i$-th completion; its $t$-th token; its length | `p2/grpo/trainer.py:196-198` |
| $Q$, $G$ | problems per iteration (8), completions per problem (8) | `problems_per_iter`, `group_size` |
| $r_i$, $\bar r$, $\hat A_i$ | reward (1 / 0.8 / 0), group mean, advantage $r_i-\bar r$ | `p2/grpo/objective.py:18-46` |
| $z$, $\tau$ | logits, sampling temperature (0.8) | `p2/grpo/objective.py:122` |
| $\pi_\theta$, $\pi_{\theta_\text{old}}$, $\pi_\text{ref}$ | current policy; the policy that sampled (= current with one update); original model (LoRA off) | `p2/grpo/trainer.py:163-167` |
| $w_{i,t}$, $\varepsilon$ | ratio $\pi_\theta/\pi_{\theta_\text{old}}$ (= 1 here), clip range (0.2) | `p2/grpo/objective.py:150-151` |
| $u_{i,t}$, $\beta$ | $\pi_\text{ref}/\pi_\theta$ of the sampled token, KL weight (0.02) | `p2/grpo/objective.py:156-158` |
| $n_\text{tok}$, $\mathcal M$ | generated tokens of all $QG$ rollouts; completions of mixed groups | `p2/grpo/trainer.py:208`, `:214` |
| $W$, $A$, $B$, $r$, $\alpha$, $s$ | frozen weight, LoRA factors, rank (32), alpha (64), scale $\alpha/r$ (2) | `p2/grpo/lora.py:18-39` |
| $\hat p$, $P_\text{mixed}$ | estimated solve rate, probability that a group is mixed | `p2/grpo/sampler.py:14-52` |

**Symbols (Stage 2).**

| Symbol | Meaning | Code |
|---|---|---|
| $h_t$, $W_U$, $e(\cdot)$ | final hidden state, frozen LM head, input embedding (tied) | `p2/medusa/heads.py:4-6` |
| $K$, $k$ | number of additional heads (3), head index; head $k$ predicts $y_{t+1+k}$ | `p2/medusa/heads.py:42-81` |
| $c_j$ | $j$-th cached greedy token; cache row $j$ predicts it | `p2/medusa/data.py:5-8` |
| $b$ | base token of a round (previous round's bonus token) | `p2/medusa/decode.py:112` |
| $c_\text{max}$, $\lambda_j$ | children per node at depth $j$; gate threshold (`min_accept`) | `p2/medusa/policy.py:30-42` |
| $P(i)$, $a_j$ | path probability of node $i$; $\sum$ of $P$ over depth $j$ ≈ $\Pr(K_r\ge j)$ | `p2/medusa/policy.py:100-105` |
| $\gamma_r$, $K_r$, $R$ | proposed (max) depth, accepted depth on the committed branch, number of rounds | `p2/medusa/metrics.py:18-23` |
| $\rho$, $\rho_j$, $n_j$ | acceptance rate, position-wise acceptance, rounds with $\gamma_r\ge j$ | `p2/medusa/metrics.py:26-35` |
| $N$, $T$, $\bar T$ | target calls, generated tokens, mean tokens per problem | `p2/medusa/decode.py:131`, `p2/common/results.py:35` |
| $S_\text{calls}$ | $(N_\text{AR}/T_\text{AR})/(N_\text{Medusa}/T_\text{Medusa})$ = tokens per call here | `p2/medusa/metrics.py:38-40` |

**Terms.**

* **Rollout / group / mixed group / iteration** — one sampled completion / the $G$ completions of one problem / a group
  whose rewards are not all equal (only these give gradient) / $Q$ problems, $QG$ rollouts, one optimizer step.
* **Micro-batch / chunk** — sequences through the body together (≤ 12,000 padded tokens) / 1,024 positions whose
  logits exist at once. **Cohort / eviction / slab / prefill / lean step** — rows generated together / removing a
  finished row / one pre-allocated K or V tensor per layer / the prompt forward through stock HF / the hand-written
  one-token forward.
* **Export** — float32 model with the LoRA update merged (the Stage 1 system). **Fingerprint** — SHA-256 of all weights.
  **Protocol** (`main`, `fallback`) — the fixed settings of `configs/eval_protocol.yaml`.
* **Cap** — maximum generated tokens (2,048 evaluation, 1,536 training). **Finished** — stop token within the cap.
  **Unclosed think** — `<think>` without `</think>`: no answer. **Lenient / strict** — any parser rule / only `#### n`.
* **train / medusa / val / excluded** — our subsets of the official train split; **forced val** — the 300 problems
  measured before the split; **cluster** — component of the near-duplicate graph; **closeness** — max of
  cosine/threshold (≥ 1: near-duplicate); **positive control** — the leak checker's self-test.
* **Head / base head** — additional future-token head / the backbone's LM head. **Chain / tree / node budget / mass** —
  one candidate per depth / several / most nodes per round / stop adding children once they cover this probability.
* **Round** — one verification pass (one call). **Bonus token** — greedy token after the last accepted node, free from
  the same pass, next round's base token. **Commit** — keep prefix + accepted path in the cache.
* **Gate** — propose depth $j$ only if $a_j\ge\lambda_j$, once per round and depth. **Calibrator** — monotone map from
  $a_j$ to observed acceptance. **Lossless** — output = AR greedy output of the same weights (up to float near-ties).
* **Simulator / sweep / frontier** — offline replay from a cache / table over policies / policies not beaten in both
  $\rho$ and $S_\text{calls}$. **Participation** — head $k$ used in at least one round ($\gamma_r\ge k$).
* **Part file / shard / run id** — per-process JSONL of decoded problems / `--shard i/n` / hash of the settings that
  guards resumption.

## 5. How to re-run everything

From the repository root (`README.md`). Durations are **measured on this machine** (RTX 3070 8 GB) unless marked
**(estimate)**. Here `P2_ARTIFACTS=/data/huggingface/llm-proj-class-2`, `HF_HOME=/data/huggingface`;
`R=$P2_ARTIFACTS/runs`, `A=$P2_ARTIFACTS`, `S1=$A/exports/<model>`, `M=$A/medusa/<name>` (as in the README).

1. **Environment.** `conda create -p ./env python=3.10 pip && ./env/bin/python -m pip install -r requirements.txt`.
   Every model/data revision is pinned in the code. **Unit tests:** `python -m pytest -q` → expected: all pass in
   ~2 min on a CPU (README; not re-run for this guide).
2. **Data** (only to rebuild; the split is committed):
   * `python -m p2.data.make_split` → prints the meta block; counts train 5,153 / medusa 1,000 / val 1,200 /
     excluded 120; the file must come out byte-identical (deterministic). (~1–3 min, estimate)
   * `python -m p2.data.metamath` → `rephrased_v1.jsonl` with 47,748 rows. (~5–15 min incl. download, estimate)
   * `python -m p2.data.leakcheck` → must end with `LEAK CHECK PASSED`, exit code 0. (~5–15 min, estimate)
3. **Baselines on validation.**
   `python -m p2.eval.run_eval --model base --subset val --protocol main --out $R/val/base_main.json` → accuracy
   0.7333, mean tokens 972; **37 min**. Fallback protocol: accuracy 0.635; **7.4 min**.
4. **Stage 1 training.** `python -m p2.grpo.trainer --config configs/grpo_think.yaml [--resume]` → per iteration a
   JSON line (reward, KL, grad norm, timings); **~55–75 s per iteration** (rollout 41–58 s + update 13–18 s), each
   300-problem validation **4.5–6 min**; the first 100 iterations with three validations took **2 h 15 min**.
   (The run `grpo_think_a` used its own `config.yaml` in its run directory: name `grpo_think_a`, 400 iterations,
   validation interval changed during the run — cite that file, not only the shipped config.)
5. **Export and select.** `python -m p2.grpo.export --checkpoint $R/<run>/checkpoints/iter_000300.pt --out
   $A/exports/<model>` (**~12 s**), then `run_eval --model $A/exports/<model> --subset val --protocol main`
   (**32–35 min**), then `python -m p2.eval.compare $R/val/base_main.json $R/val/<model>.json` (seconds; prints the
   difference, its 95 % interval and the 2 × 2 table).
6. **Stage 2 data.** `python -m p2.medusa.data --model $S1 --subset medusa --thinking 1 --max-new 2048 --out
   $M/cache_medusa` (**35 min** for the original model; GRPO answers are shorter) and `python -m p2.medusa.data
   --model $S1 --subset val --from-results $R/val/<model>.json --out $M/cache_val` (**~5 min**). Each prints
   `n_seqs`, `N_total`, `argmax_match` (≈ 0.99999).
7. **Heads.** `python -m p2.medusa.train --cache $M/cache_medusa --model $S1 --config configs/medusa_hydra.yaml --out
   $M/heads` → held-out top-1/4/16 per head; **~8.5 min**.
8. **Policy sweep on validation.** `python -m p2.medusa.simulate --cache $M/cache_val --heads $M/heads --model $S1
   --grid configs/policy_grid.yaml --out $M/sweep_val.json [--limit 300]` → one table line per policy (ρ, ρ_j,
   S_calls, frontier mark) and participation warnings; **~16 min** for 300 sequences × 36 policies (the
   pilot used its own grid file, not the one in `configs/`). Optionally decode
   a few validation problems with the chosen policy and run `--compare-with <out>.rounds.jsonl.gz` (pilot: 40
   problems in **17 min**; 0.9999 of rounds identical).
9. **Final test runs (once).**
    * `python -m p2.eval.run_eval --model base --subset test --final --protocol main --out baseline.json`
      (**~40 min, estimate**).
    * `python -m p2.eval.run_eval --model $S1 --subset test --final --protocol main --out stage1.json`
      (**~35 min, estimate**).
    * `python -m p2.medusa.decode --model $S1 --heads $M/heads --policy <policy.yaml> --subset test --final
      --protocol main --ar-results stage1.json --out stage2.json [--shard i/n]` → prints n, accuracy, rho, rho_j,
      S_calls, N/T; resumable. At the pilot's ~25 s per problem: **~7–9 h for 1,319 problems (estimate)**.
10. **Package and audit.** `python scripts/package.py --id <ID> --baseline baseline.json --stage1 stage1.json --stage2
    stage2.json --grpo-model $S1 --grpo-checkpoint <ckpt.pt> --heads $M/heads --policy <policy.yaml> --report
    report/report.pdf --out <dir>` (needs a clean commit; prints the final table and the gates), then
    `python scripts/ta_check.py --submit <dir>/<ID>-project2-submit.zip --ckpt <dir>/<ID>-project2-ckpt.zip` → one
    line per check and `RESULT: n PASS, n WARN, 0 FAIL`.

Before the defence: run the unit tests (step 1), open the three result files and check that you can find every number
of the final table in them (section 1.4), and re-check the line numbers of this guide if the code changed.

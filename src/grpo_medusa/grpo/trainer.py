"""GRPO trainer for Stage 1 (Group Relative Policy Optimization: Shao et al. 2024, "DeepSeekMath", sec. 4.1).

One iteration:
  1. sample     the problem sampler picks B training problems                              (grpo_medusa/grpo/sampler.py)
  2. rollout    every prompt is completed G times by sampling from the current policy at temperature tau
  3. reward     1 / reward_correct_other_format / 0 for each completion                    (objective.answer_reward)
  4. advantage  reward relative to the other completions of the same problem; all-equal groups are dropped
  5. update     clipped policy-gradient loss + KL penalty towards the original model       (grpo_medusa/grpo/objective.py)
  6. log        train_log.jsonl, rollouts/, checkpoints/; every eval_every iterations the greedy accuracy on
                validation problems goes to val_log.jsonl and the best checkpoint is kept as checkpoints/best.pt

    python -m grpo_medusa.grpo.trainer --config configs/ablations/grpo_recipe_a.yaml [--resume]

Every random choice is a function of (seed, iteration number), so a resumed run continues exactly like an
uninterrupted one, unless a generation cohort had to be split after running out of GPU memory (the split changes
the cohorts and with them the random draws; train_log.jsonl records oom_retries). The run directory is
$ARTIFACTS_DIR/runs/<name>/. checkpoints/best.pt follows the in-training validation, which runs in bfloat16 on the
first eval_n validation problems; the submitted checkpoint is chosen by float32 evaluations of exported checkpoints
under configs/eval_protocol.yaml (grpo_medusa.grpo.export + grpo_medusa.eval.run_eval).
"""
import argparse
import gzip
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from grpo_medusa.common.constants import ARTIFACTS, BASE_MODEL
from grpo_medusa.common.data import get_problems
from grpo_medusa.common.modelio import load_model, load_tokenizer
from grpo_medusa.common.prompt import decode_completion, encode_prompt, special_ids
from grpo_medusa.common.results import score_completion, summarize
from grpo_medusa.grpo.lora import inject_lora, load_lora, load_lora_checkpoint, lora_enabled, lora_state_dict
from grpo_medusa.grpo.objective import accumulate_gradients, answer_reward, build_microbatches, group_advantages, token_logprobs
from grpo_medusa.grpo.sampler import ProblemSampler

# Every config key with its default. A YAML config overrides a subset; unknown keys are rejected.
DEFAULTS = dict(
    name=None, seed=0, thinking=True, iterations=1000,
    lora_r=32, lora_alpha=64,                                                           # policy = base model + LoRA
    init_lora=None,                                     # optional checkpoint whose LoRA is the start (Trainer docs)
    temperature=0.8, problems_per_iter=8, group_size=8, max_new_tokens=1536, gen_batch_size=64,           # rollouts
    top_k=0, top_p=1.0,                                 # truncated sampling for rollouts (Trainer.generate), off
    gen_quantum=None, gen_token_budget=None,            # rollouts in time slices (Trainer.generate), None = off
    reward_correct_other_format=0.8,
    adv_norm="mean", length_norm="token", clip_eps=0.2, kl_beta=0.02, updates_per_rollout=1,              # objective
    max_tokens_per_microbatch=12000, logprob_chunk=1024,                                # memory use of the update
    lr=3e-6, warmup_iters=20, grad_clip=1.0,                                            # optimizer
    sampler="mixed", sampler_prior=[0.25, 0.25], sampler_decay=0.9, sampler_floor=0.05, sampler_init=None,
    p_rephrased=0.5,                                                                    # problem sampler
    p_backward=0.0,                                     # probability of a backward question (grpo_medusa.data.metamath)
    eval_every=50, eval_n=300, eval_max_new_tokens=2048, eval_at_start=False,           # validation
    save_every=10, keep_every=100,                                                      # checkpoints
)
STAT_KEYS = ("loss", "pg_loss", "kl", "kl_max", "clip_frac", "ratio_dev_mean", "ratio_dev_max", "grad_norm",
             "grad_clipped")


def load_config(path: str) -> dict:
    """YAML file -> full config (DEFAULTS overridden by the file). Typos and non-numeric numbers stop the run here."""
    with open(path) as f:
        given = yaml.safe_load(f)
    unknown = set(given) - set(DEFAULTS)
    assert not unknown, f"unknown config keys: {sorted(unknown)}"
    for key, value in given.items():
        if isinstance(DEFAULTS[key], (int, float)):
            assert isinstance(value, (int, float)), f"{key}: {value!r} is not a number (YAML wants 2.0e-5, not 2e-5)"
    assert given.get("name"), "the config needs a run name"
    return {**DEFAULTS, **given}


def load_rephrasings() -> dict:
    """{problem index: [{"question", "gold"}, ...]} built by grpo_medusa.data.metamath. Optional: without it every problem
    is shown in its original wording."""
    try:
        from grpo_medusa.data.metamath import load_rephrased
        return load_rephrased("train")
    except (ImportError, FileNotFoundError) as error:
        print(f"no rephrased questions ({error}): original wording only", flush=True)
        return {}


def atomic_save(state: dict, path: Path) -> None:
    """Write to a temporary file, then rename: a crash while writing cannot leave a truncated checkpoint behind."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def drop_rows_after(path: Path, iteration: int) -> None:
    """Resuming repeats the iterations after the last checkpoint: remove their old rows from a log file."""
    if path.exists():
        rows = [line for line in path.read_text().splitlines() if json.loads(line)["iteration"] <= iteration]
        path.write_text("".join(row + "\n" for row in rows))


class Trainer:
    """Policy (frozen base model + LoRA), optimizer, problem sampler and run directory.
    The keyword arguments let tests inject a tiny model, toy problems, a naive sampling loop and a synthetic reward;
    the command line uses the defaults.
    init_lora (warm start, e.g. from grpo_medusa.grpo.sft): the LoRA matrices of that checkpoint replace the fresh ones before
    iteration 1 (same lora_r and lora_alpha required); a resumed run then loads its own checkpoint over them. The KL
    reference stays the ORIGINAL model (LoRA switched off), not the warm start: the penalty also measures how far
    the warm start itself moved the policy."""

    def __init__(self, cfg: dict, *, run_dir=None, model=None, tok=None, train_problems=None, val_problems=None,
                 rephrased=None, backward=None, generate_fn=None, reward_fn=None):
        self.cfg = cfg
        self.run_dir = Path(run_dir or ARTIFACTS / "runs" / cfg["name"])
        self.ckpt_dir = self.run_dir / "checkpoints"
        if model is None:       # frozen base model: bfloat16 on the GPU (memory and speed), float32 on the CPU
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = load_model(BASE_MODEL, "bfloat16" if device == "cuda" else "float32", device)
        self.model = model
        self.tok = tok or load_tokenizer()
        self.ids = special_ids(self.tok)
        self.params = inject_lora(model, cfg["lora_r"], cfg["lora_alpha"], cfg["seed"])
        if cfg.get("init_lora"):
            load_lora_checkpoint(model, cfg["init_lora"], scale=cfg["lora_alpha"] / cfg["lora_r"])
        model.gradient_checkpointing_enable()   # used by the gradient pass, see objective.accumulate_gradients
        # No weight decay: the KL term already controls how far the policy moves from the original model.
        self.optimizer = torch.optim.AdamW(self.params, lr=cfg["lr"], weight_decay=0.0)
        self.val_problems = val_problems if val_problems is not None else get_problems("val", cfg["eval_n"])
        if rephrased is None and cfg["p_rephrased"] > 0:
            rephrased = load_rephrasings()
        if backward is None and cfg["p_backward"] > 0:
            from grpo_medusa.data.metamath import load_backward
            backward = load_backward("train")
        self.sampler = ProblemSampler(train_problems if train_problems is not None else get_problems("train"),
                                      cfg["group_size"], cfg["sampler"], cfg["sampler_prior"], cfg["sampler_decay"],
                                      cfg["sampler_floor"], rephrased, cfg["p_rephrased"], backward,
                                      cfg["p_backward"])
        if cfg["sampler_init"]:
            self.sampler.load_outcomes(cfg["sampler_init"])
        if generate_fn is None:
            from grpo_medusa.common.fastgen import generate as generate_fn      # imported late: tests bring their own loop
        self.generate_fn = generate_fn
        self.reward_fn = reward_fn or (lambda tokens, finished, gold: answer_reward(
            decode_completion(self.tok, tokens), gold, finished, cfg["reward_correct_other_format"]))

    def generate(self, prompts: list, max_new: int, greedy: bool, seed: int) -> tuple:
        """Complete each prompt (list of token ids) -> (generated ids including the stop token, finished flags).
        By default sampling uses the plain temperature-tau distribution, the policy that the loss differentiates.
        top_k / top_p (sampled calls only) truncate it to the k most likely tokens / the nucleus, as the evaluation
        with sampling does; the loss still uses log softmax(logits / tau) of the sampled token. That differs from
        the log-probability under the truncated distribution by log(kept probability mass), which is treated as
        a constant: an approximation (the mass is >= top_p), in exchange for rollouts drawn the way the model is
        evaluated and without the long derailed completions that the untruncated tail produces at 8,192 tokens.
        The generation statistics of the call are kept in self.gen_stats (e.g. out-of-memory retries).
        gen_quantum = N: rows are generated N tokens at a time and rows still running are resumed together
        (grpo_medusa.common.fastgen, time slices), with at most gen_token_budget cached token columns per cohort. With a
        large max_new_tokens a few very long completions otherwise fill the GPU memory, and the whole cohort is
        split and generated again (measured at 8,192 tokens: 717 s for such an iteration against 123 s)."""
        cfg = self.cfg
        extra = {} if cfg["gen_quantum"] is None else dict(quantum=cfg["gen_quantum"],
                                                           token_budget=cfg["gen_token_budget"])
        if not greedy and (cfg["top_k"] > 0 or cfg["top_p"] < 1.0):
            extra.update(top_k=cfg["top_k"], top_p=cfg["top_p"])
        with torch.no_grad():
            tokens, finished, self.gen_stats = self.generate_fn(
                self.model, prompts, max_new, greedy=greedy, temperature=cfg["temperature"],
                batch_size=cfg["gen_batch_size"], seed=seed, stop_ids=self.ids.stop_ids, pad_id=self.ids.pad_id,
                **extra)
        return tokens, finished

    def update(self, sequences: list, n_rollouts: int, n_rollout_tokens: int) -> list:
        """One GRPO update from the kept sequences [(prompt ids, generated ids, advantage)]; statistics of each pass.
        n_rollouts / n_rollout_tokens count all rollouts of the iteration: the loss is a mean over all of them.

        Reference log-probs (original model = LoRA switched off; skipped if beta = 0) come first, without gradients.
        Then `updates_per_rollout` passes follow, each accumulating all micro-batches into ONE optimizer step.
        With a single pass (the default; DeepSeekMath also updates once per sampling stage) the old policy is the
        current one: the gradient pass uses its own detached log-probs as logp_old, so the ratio pi_theta / pi_old is
        exactly 1, the clip is inactive and the step is the policy gradient with the group mean as baseline, plus
        the KL term. With several passes, logp_old comes from a no-grad pass before the first step, over the same
        micro-batches (bfloat16 results depend on batch composition), and later passes use the clipped surrogate.
        Statistics describe the policy just before the pass's optimizer step. loss and pg_loss are the optimised
        weighted sums; kl and kl_max are the mean and the maximum of the KL estimate over the kept tokens.
        """
        cfg, model = self.cfg, self.model
        tau, beta, chunk = cfg["temperature"], cfg["kl_beta"], cfg["logprob_chunk"]
        batches = build_microbatches(sequences, n_rollouts, n_rollout_tokens, cfg["max_tokens_per_microbatch"],
                                     cfg["length_norm"], self.ids.pad_id, model.device)
        for mb in batches:
            if cfg["updates_per_rollout"] > 1:
                mb.logp_old = token_logprobs(model, mb, tau, chunk)
            if beta > 0:
                with lora_enabled(model, False):
                    mb.logp_ref = token_logprobs(model, mb, tau, chunk)
        weight = torch.cat([mb.weight for mb in batches])
        passes = []
        for _ in range(cfg["updates_per_rollout"]):
            pg, kl, ratio, clipped = torch.cat(
                [accumulate_gradients(model, mb, tau, cfg["clip_eps"], beta, chunk) for mb in batches], dim=1)
            # Returns the norm before clipping. A NaN / inf gradient (it would corrupt the weights) skips this step:
            # the run goes on and the log row shows the non-finite grad_norm.
            grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params, cfg["grad_clip"]))
            if math.isfinite(grad_norm):
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            deviation = (ratio - 1).abs()
            passes.append(dict(
                loss=float(((pg + beta * kl) * weight).sum()), pg_loss=float((pg * weight).sum()),
                kl=float(kl.mean()), kl_max=float(kl.max()), clip_frac=float(clipped.mean()),
                ratio_dev_mean=float(deviation.mean()), ratio_dev_max=float(deviation.max()),
                grad_norm=grad_norm, grad_clipped=grad_norm > cfg["grad_clip"]))
        return passes

    def iteration(self, it: int) -> dict:
        """Iteration number `it` (1-based): rollout, reward, advantage, update. Returns the row for train_log.jsonl."""
        cfg, G = self.cfg, self.cfg["group_size"]
        t0 = time.time()
        # One seed per (config seed, iteration) drives every random choice of the iteration, so no generator state
        # has to be checkpointed. manual_seed covers code that draws from PyTorch's global generators (CPU and GPU).
        seed = cfg["seed"] * 1_000_003 + it
        torch.manual_seed(seed)
        picks = self.sampler.sample(cfg["problems_per_iter"], np.random.default_rng(seed))
        prompts = [encode_prompt(self.tok, pick["question"], cfg["thinking"]) for pick in picks]
        tokens, finished = self.generate([prompt for prompt in prompts for _ in range(G)], cfg["max_new_tokens"],
                                         greedy=False, seed=seed)
        sec_rollout, peak_rollout = time.time() - t0, self.peak_gib()
        oom_retries = (self.gen_stats or {}).get("oom_retries", 0)     # a cohort that did not fit was split and redone

        # Rollout k belongs to group k // G. Token ids are reused as they are: nothing is decoded and re-tokenized.
        scored = [self.reward_fn(tokens[k], finished[k], picks[k // G]["gold"]) for k in range(len(tokens))]
        rewards = torch.tensor([reward for reward, _ in scored], dtype=torch.float64).view(len(picks), G)
        adv, mixed = group_advantages(rewards, cfg["adv_norm"])
        backward = torch.tensor([pick.get("pool") == "backward" for pick in picks])
        for g, pick in enumerate(picks):
            if not backward[g]:                 # the statistics of a problem describe its forward question
                self.sampler.update(pick["pos"], G, int((rewards[g] > 0).sum()))
        kept = [(prompts[k // G], tokens[k], float(adv[k // G, k % G])) for k in range(len(tokens)) if mixed[k // G]]

        t1 = time.time()
        lr = cfg["lr"] * min(1.0, it / max(1, cfg["warmup_iters"]))     # linear warm-up, then constant
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        n_generated = sum(len(t) for t in tokens)
        stats = self.update(kept, len(tokens), n_generated)[-1] if kept else dict.fromkeys(STAT_KEYS)  # the last pass
        sec_update = time.time() - t1

        with gzip.open(self.run_dir / "rollouts" / f"iter_{it:06d}.jsonl.gz", "wt") as f:
            for k, (reward, _) in enumerate(scored):
                pick = picks[k // G]
                f.write(json.dumps(dict(problem=pick["index"], variant=pick["variant"],
                                        pool=pick.get("pool", "original"), tokens=tokens[k],
                                        finished=bool(finished[k]), reward=reward)) + "\n")
        solved = (rewards > 0).float().mean(dim=1)          # per group
        return dict(
            iteration=it, n_groups=len(picks), n_mixed_groups=int(mixed.sum()), mean_reward=float(rewards.mean()),
            frac_correct=float((rewards > 0).float().mean()),
            n_backward_groups=int(backward.sum()),          # groups that asked a backward question, and the solve
            frac_correct_forward=float(solved[~backward].mean()) if (~backward).any() else None,       # rates of
            frac_correct_backward=float(solved[backward].mean()) if backward.any() else None,   # the two kinds
            frac_strict_format=sum(bool(strict) for _, strict in scored) / len(scored),
            frac_finished=sum(bool(f) for f in finished) / len(finished), mean_len=n_generated / len(tokens),
            **stats, lr=lr, tokens_generated=n_generated, tokens_trained=sum(len(gen) for _, gen, _ in kept),
            sec_rollout=round(sec_rollout, 2), sec_update=round(sec_update, 2), oom_retries=oom_retries,
            gpu_peak_rollout_gib=peak_rollout, gpu_peak_update_gib=self.peak_gib())

    def validate(self) -> dict:
        """Greedy accuracy of the current policy on the validation problems, with the prompt, generation function
        and scoring of the final evaluation (grpo_medusa.common.results)."""
        cfg = self.cfg
        prompts = [encode_prompt(self.tok, problem["question"], cfg["thinking"]) for problem in self.val_problems]
        tokens, finished = self.generate(prompts, cfg["eval_max_new_tokens"], greedy=True, seed=0)
        return summarize([score_completion(problem, t, f, decode_completion(self.tok, t), self.ids.think_close)
                          for problem, t, f in zip(self.val_problems, tokens, finished)])

    def peak_gib(self) -> float:
        """Peak GPU memory since the previous call, in GiB (0 on the CPU)."""
        if self.model.device.type != "cuda":
            return 0.0
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        torch.cuda.reset_peak_memory_stats()
        return round(peak, 2)

    def fit(self, resume: bool = False) -> Path:
        """Run the iterations up to cfg["iterations"]; with resume=True continue after the latest checkpoint."""
        cfg = self.cfg
        (self.run_dir / "rollouts").mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(exist_ok=True)
        logs = [self.run_dir / "train_log.jsonl", self.run_dir / "val_log.jsonl"]
        start, best_val = 0, -1.0
        if resume:
            checkpoints = sorted(self.ckpt_dir.glob("iter_*.pt"))
            if checkpoints:
                ckpt = torch.load(checkpoints[-1], map_location=self.model.device, weights_only=True)
                load_lora(self.model, ckpt["lora"])
                self.optimizer.load_state_dict(ckpt["optimizer"])
                self.sampler.load_state_dict(ckpt["sampler"])
                start, best_val = ckpt["iteration"], ckpt["best_val"]
                changed = {k: (ckpt["config"].get(k), v) for k, v in cfg.items() if ckpt["config"].get(k) != v}
                print(f"resuming after iteration {start}; config changes (old, new): {changed}", flush=True)
            for path in logs:
                drop_rows_after(path, start)
        else:
            assert not logs[0].exists(), f"{self.run_dir} already holds a run: use --resume or another name"
        with open(self.run_dir / "config.yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        def validate_and_log(it: int) -> float:
            t0 = time.time()
            summary = self.validate()
            append_jsonl(logs[1], dict(iteration=it, **summary, seconds=round(time.time() - t0, 1),
                                       gpu_peak_gib=self.peak_gib()))
            print(f"validation at iteration {it}: {summary}", flush=True)
            return summary["accuracy"]

        if start == 0 and cfg["eval_at_start"]:
            # The unchanged model through the same path (iteration 0): the reference point of the validation curve.
            # best.pt is then only written by a checkpoint that beats it.
            best_val = validate_and_log(0)
        for it in range(start + 1, cfg["iterations"] + 1):
            row = self.iteration(it)
            append_jsonl(logs[0], row)
            print(json.dumps(row), flush=True)
            evaluated, improved = it % cfg["eval_every"] == 0, False
            if evaluated:
                accuracy = validate_and_log(it)
                improved, best_val = accuracy > best_val, max(best_val, accuracy)
            if evaluated or it % cfg["save_every"] == 0 or it == cfg["iterations"]:
                state = dict(iteration=it, config=cfg, lora=lora_state_dict(self.model),
                             optimizer=self.optimizer.state_dict(), sampler=self.sampler.state_dict(),
                             best_val=best_val)
                atomic_save(state, self.ckpt_dir / f"iter_{it:06d}.pt")
                if improved:
                    atomic_save(state, self.ckpt_dir / "best.pt")
                for old in sorted(self.ckpt_dir.glob("iter_*.pt"))[:-2]:    # keep the last two and every keep_every-th
                    if int(old.stem[5:]) % cfg["keep_every"] != 0:
                        old.unlink()
        return self.run_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    Trainer(load_config(args.config)).fit(resume=args.resume)

"""Shared by the GRPO trainer tests: toy problems, a naive sampling loop, a scripted "generator", a tiny config."""
import copy
import gzip
import json

import torch

from grpo_medusa.common.prompt import encode_prompt
from grpo_medusa.grpo.trainer import DEFAULTS, Trainer

QUESTIONS = ["What is 2 + 3?", "Tom has 4 apples and eats one. How many are left?",
             "A train travels 60 km in 2 hours. What is its speed?", "How many legs do 3 cats have?"]
PROBLEMS = [dict(id=f"toy-{i}", index=10 + i, question=q, gold=g)
            for i, (q, g) in enumerate(zip(QUESTIONS, [5.0, 3.0, 30.0, 12.0]))]
TAU = 0.09      # sharpens the almost uniform tiny model, so that one first token has a moderate probability


def naive_generate(model, prompts, max_new, *, greedy, temperature, batch_size, seed, stop_ids, pad_id):
    """Reference sampling loop with the interface of grpo_medusa.common.fastgen.generate. No KV cache: the whole model is
    re-run for every new token. Prompts of equal length (the G copies of a prompt) share a batch: nothing is padded."""
    generator = torch.Generator().manual_seed(seed)
    tokens, finished = [[] for _ in prompts], [False] * len(prompts)
    by_length = {}
    for k, prompt in enumerate(prompts):
        by_length.setdefault(len(prompt), []).append(k)
    for rows in by_length.values():
        ids = torch.tensor([prompts[k] for k in rows])
        for _ in range(max_new):
            logits = model.lm_head(model.model(input_ids=ids).last_hidden_state[:, -1]).float()
            if greedy:
                new = logits.argmax(dim=-1)
            else:
                new = torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1, generator=generator).squeeze(1)
            ids = torch.cat([ids, new[:, None]], dim=1)
            for row, k in enumerate(rows):
                if not finished[k]:                         # a row that has stopped ignores what comes after
                    tokens[k].append(int(new[row]))
                    finished[k] = int(new[row]) in stop_ids
    return tokens, finished, {}


def scripted_generate(tok, answer):
    """A generation function that "completes" prompt number k with the text answer(k, greedy) and the stop token,
    and records how it was called."""
    def generate(model, prompts, max_new, **kwargs):
        generate.calls.append(dict(prompts=prompts, max_new=max_new, **kwargs))
        texts = [answer(k, kwargs["greedy"]) for k in range(len(prompts))]
        tokens = [tok(t, add_special_tokens=False).input_ids + [kwargs["stop_ids"][0]] for t in texts]
        return tokens, [True] * len(texts), {}
    generate.calls = []
    return generate


def first_token_probs(model, tok):
    """[problem, vocabulary]: the exact temperature-TAU distribution of the first generated token of each toy prompt."""
    prompts = [torch.tensor([encode_prompt(tok, q, False)]) for q in QUESTIONS]
    with torch.no_grad():
        return torch.stack([torch.softmax(model(input_ids=p).logits[0, -1] / TAU, dim=-1) for p in prompts])


def first_token_reward(target):
    """Synthetic reward: 1 if the completion starts with the token `target`, else 0."""
    return lambda tokens, finished, gold: (float(tokens[0] == target), False)


def tiny_cfg(**overrides):
    cfg = dict(DEFAULTS, name="tiny", thinking=False, iterations=4, lora_r=4, lora_alpha=8, temperature=TAU,
               problems_per_iter=2, group_size=8, max_new_tokens=2, gen_batch_size=8, lr=3e-3, warmup_iters=1,
               max_tokens_per_microbatch=300, logprob_chunk=16, p_rephrased=0.0, eval_every=2, eval_n=3,
               eval_max_new_tokens=3, save_every=1, keep_every=2)
    cfg.update(overrides)
    return cfg


def make_trainer(base, tok, run_dir, reward_fn=None, generate_fn=naive_generate, train_problems=PROBLEMS,
                 rephrased=None, **overrides):
    """Trainer on a fresh copy of the tiny model `base` (what a new process would load)."""
    return Trainer(tiny_cfg(**overrides), run_dir=run_dir, model=copy.deepcopy(base), tok=tok,
                   train_problems=train_problems, val_problems=PROBLEMS[:3], rephrased=rephrased,
                   generate_fn=generate_fn, reward_fn=reward_fn)


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


def rollouts(run_dir, it):
    return read_jsonl(run_dir / "rollouts" / f"iter_{it:06d}.jsonl.gz")


def toy_sequences(tok):
    """Four kept sequences (real prompts, random completions of 5, 2, 7 and 4 tokens) with hand-set advantages."""
    generator = torch.Generator().manual_seed(0)
    return [(encode_prompt(tok, q, False), torch.randint(0, 150000, (n,), generator=generator).tolist(), a)
            for q, n, a in zip(QUESTIONS, [5, 2, 7, 4], [1.0, -1.0, 0.5, -0.5])]


def naive_logprobs(model, prompt, gen):
    """Reference: full logits of one unpadded sequence, log_softmax(logits / tau), pick the generated tokens."""
    with torch.no_grad():
        logp = torch.log_softmax(model(input_ids=torch.tensor([prompt + gen])).logits[0] / TAU, dim=-1)
    return logp[torch.arange(len(prompt) - 1, len(prompt) + len(gen) - 1), torch.tensor(gen)]

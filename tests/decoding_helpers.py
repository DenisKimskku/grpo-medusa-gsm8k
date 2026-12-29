"""Shared pieces of the speculative-decoding tests: a tiny backbone whose greedy output varies from token to token,
the plain AR reference (greedy, or under a sampled decoding rule), and heads with scripted behaviour."""
import torch

from grpo_medusa.common.modelio import load_tokenizer
from grpo_medusa.common.prompt import encode_prompt
from grpo_medusa.common.rule import GREEDY, DecodingRule
from grpo_medusa.common.tiny import make_tiny_model
from grpo_medusa.medusa.heads import MedusaHeads
from grpo_medusa.medusa.policy import PolicyConfig

POLICIES = {
    "chain2": PolicyConfig(2, [1, 1]),
    "chain3": PolicyConfig(3, [1, 1, 1]),
    "wide": PolicyConfig(2, [3, 3]),
    "budget": PolicyConfig(3, [3, 2, 2], node_budget=6),
    "adaptive": PolicyConfig(3, [3, 2, 2], mass=[0.8, 0.8, 0.8], min_accept=[0.3, 0.2, 0.1]),
    "gated_tree": PolicyConfig(3, [3, 3, 2], min_accept=[0.5, 0.3, 0.2], node_budget=14),
}
# A sampled rule for the tiny backbone: its logits are small, so only a low temperature gives a distribution in which
# the most likely token is drawn at some positions and another one at others (top probability about 0.8).
SAMPLED = DecodingRule(temperature=0.02, top_k=20, top_p=0.95, seed=7)
QUESTIONS = ["Tom has 3 apples and buys 4 more. How many apples does he have?",
             "A train travels 60 km per hour for 2 hours. How far does it go?",
             "Ann reads 12 pages a day. How many pages does she read in a week?"]


def tiny_backbone():
    """make_tiny_model() repeats a single token under greedy decoding (tied embeddings, very small layer weights);
    such an output would hide off-by-one errors. Scaling the layer matrices makes consecutive tokens differ."""
    model = make_tiny_model()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "layers" in name and p.dim() == 2:
                p.mul_(5.0)
    return model


def prompts(n: int = 1) -> list:
    tok = load_tokenizer()
    return [encode_prompt(tok, q, True) for q in QUESTIONS[:n]]


@torch.no_grad()
def ar_decode(model, prompt_ids: list, max_new: int, stop_ids=(), rule: DecodingRule = GREEDY):
    """Reference: AR decoding under a decoding rule, one full forward per token, no cache, no custom mask.
    Returns (tokens, hidden [n, d]); hidden[j] is the final hidden state from which tokens[j] was predicted."""
    ids, tokens, hidden = list(prompt_ids), [], []
    uniform = rule.uniforms(prompt_ids, max_new)             # sampled rule: the number that decides each position
    while not tokens or (tokens[-1] not in stop_ids and len(tokens) < max_new):
        h = model.model(input_ids=torch.tensor([ids])).last_hidden_state[0, -1]
        u = None if uniform is None else uniform[len(tokens):len(tokens) + 1]
        tokens.append(int(rule.pick(model.lm_head(h)[None], u)))
        hidden.append(h)
        ids.append(tokens[-1])
    return tokens, torch.stack(hidden)


def greedy_ar(model, prompt_ids: list, max_new: int, stop_ids=()):
    """ar_decode under the greedy rule."""
    return ar_decode(model, prompt_ids, max_new, stop_ids)


def random_heads(model, arch: str):
    """The real head module with random weights (its output layer is zero after construction, which would make every
    head repeat the base head; a large random output layer gives peaked, varied distributions instead)."""
    torch.manual_seed(1)
    heads = MedusaHeads(dict(arch=arch, n_heads=3, width=32, depth=1), model.lm_head.weight,
                        model.get_input_embeddings().weight)
    for mlp in heads.mlps:
        torch.nn.init.normal_(mlp[-1].weight, std=30.0)
    return heads.eval()


def sometimes(p: float = 0.7):
    """A fixed pseudo-random rule for ScriptedHeads: head k is right at position j with probability p."""
    table = torch.rand(8, 4096, generator=torch.Generator().manual_seed(1)) < p
    return lambda k, j: bool(table[k, j])


class ScriptedHeads:
    """Heads that know the AR continuation. tokens / hidden: output of ar_decode (possibly of several problems,
    concatenated). A query hidden state is recognised by its nearest row of `hidden`, which gives its position j.

    Head k puts `rank` tokens on top of random background logits. If right(k, j) is true and the path so far is the
    true one, the last of them (rank `rank`) is the true token tokens[j + k]; otherwise the true token gets the lowest
    logit of all, so that it is never proposed. The height of the peak changes with j: the heads are confident at some
    positions and unsure at others, which is what an adaptive policy reacts to.
    """

    def __init__(self, tokens: list, hidden: torch.Tensor, n_heads: int = 2, rank: int = 1, right=lambda k, j: True):
        self.tokens, self.hidden, self.n_heads, self.rank, self.right = tokens, hidden, n_heads, rank, right
        self.noise = torch.randn(11, 151936, generator=torch.Generator().manual_seed(0))
        self.noise_top = self.noise.topk(rank + 1).indices.tolist()      # most likely background tokens of every row

    def head_logits(self, k: int, h: torch.Tensor, prev_tokens: torch.Tensor) -> torch.Tensor:
        assert prev_tokens.shape == h.shape[:-1] + (k,)          # base token + the k - 1 tokens of the candidate path
        rows, prevs = torch.cdist(h.float(), self.hidden).argmin(-1).tolist(), prev_tokens.tolist()
        background = [(7 * j + 3 * k + sum(prev)) % len(self.noise) for j, prev in zip(rows, prevs)]
        logits = self.noise[background]                          # [B, V], a copy
        for b, (j, prev) in enumerate(zip(rows, prevs)):
            truth = self.tokens[j + k] if prev == self.tokens[j:j + k] and j + k < len(self.tokens) else None
            top = [t for t in self.noise_top[background[b]] if t != truth][:self.rank]
            if truth is not None:
                logits[b, truth] = -1e9
                if self.right(k, j):
                    top[-1] = truth
            # background: 151,936 logits ~ N(0, 1) sum to about e^12.4, so peaks of 9..15 give confidences 0.03..0.9
            logits[b, top] = 9.0 + (5 * j + k) % 7 - 0.5 * torch.arange(self.rank)
        return logits

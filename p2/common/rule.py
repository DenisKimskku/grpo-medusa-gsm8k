"""The decoding rule: how the next token follows from the backbone's logits at one position.

Greedy: the most likely token. Sampled: temperature, then top-k, then nucleus (top-p), and the token is drawn by
inverting the cumulative distribution at a uniform number that depends only on (seed, prompt, position) - the
per-prompt random streams of p2.common.fastgen (row_streams). Under either rule the generated tokens are a function
of the model and the prompt. Two decoders that apply the same rule to the same logits therefore produce the same
tokens: autoregressive (AR) evaluation (p2.eval.run_eval) and speculative decoding (p2.medusa) both take the rule
from here, which keeps speculative decoding lossless when the evaluation protocol samples.
"""
from dataclasses import dataclass

import torch

from .fastgen import _row_uniforms, _sample_inverse


@dataclass(frozen=True)
class DecodingRule:
    temperature: float = None       # None: greedy
    top_k: int = 0                  # 0: no top-k truncation
    top_p: float = 1.0              # 1.0: no nucleus truncation
    seed: int = 0                   # sampled rules only

    def __post_init__(self):
        assert self.temperature is None or self.temperature > 0, "temperature must be positive (None = greedy)"

    @property
    def greedy(self) -> bool:
        return self.temperature is None

    def describe(self) -> str:
        """The `decoding` entry of result files and caches; files are compared by this text."""
        if self.greedy:
            return "greedy"
        return f"sample T={float(self.temperature)} top_k={int(self.top_k)} top_p={float(self.top_p)} seed={int(self.seed)}"

    def uniforms(self, prompt_ids: list, max_new: int):
        """float64 [max_new]: entry t decides generated token t of this prompt (None under the greedy rule).
        max_new must be the token limit of the run: the numbers are those of fastgen.generate with this limit."""
        return None if self.greedy else _row_uniforms([list(prompt_ids)], self.seed, max_new)[0]

    def pick(self, logits: torch.Tensor, u: torch.Tensor = None) -> torch.Tensor:
        """Next token for every row of logits [n, V]. u [n]: the uniform number of each row's position (sampled
        rules only)."""
        if self.greedy:
            return logits.argmax(-1)
        return _sample_inverse(logits, self.temperature, self.top_k, self.top_p, u.to(logits.device))

    def generate_args(self) -> dict:
        """Keyword arguments that make p2.common.fastgen.generate apply this rule."""
        if self.greedy:
            return dict(greedy=True)
        return dict(greedy=False, temperature=self.temperature, top_k=self.top_k, top_p=self.top_p, seed=self.seed,
                    row_streams=True)


GREEDY = DecodingRule()


def add_rule_arguments(ap):
    """Command-line options that select a sampled rule (the same names as in p2.eval.run_eval)."""
    ap.add_argument("--temperature", type=float, default=None, help="sample at this temperature instead of greedy")
    ap.add_argument("--top-k", type=int, default=0, help="sampling: keep the k most likely tokens (0 = all)")
    ap.add_argument("--top-p", type=float, default=1.0, help="sampling: nucleus mass (1.0 = all)")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed")


def rule_from_args(args) -> DecodingRule:
    if args.temperature is None:
        return GREEDY
    return DecodingRule(args.temperature, args.top_k, args.top_p, args.seed)

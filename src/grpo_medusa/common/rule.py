"""The decoding rule: how the next token follows from the backbone's logits at one position.

Greedy: the most likely token. Sampled: temperature, then top-k, then nucleus (top-p), and the token is drawn by
inverting the cumulative distribution at a uniform number that depends only on (seed, prompt, position) - the
per-prompt random streams of grpo_medusa.common.fastgen (row_streams). Under either rule the generated tokens are a function
of the model and the prompt. Two decoders that apply the same rule to the same logits therefore produce the same
tokens: autoregressive (AR) evaluation (grpo_medusa.eval.run_eval) and speculative decoding (grpo_medusa.medusa) both take the rule
from here, which keeps speculative decoding lossless when the evaluation protocol samples.
"""
import re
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

    @classmethod
    def parse(cls, text: str) -> "DecodingRule":
        """The rule a `decoding` entry describes (inverse of describe)."""
        if text == "greedy":
            return cls()
        m = re.fullmatch(r"sample T=(\S+) top_k=(\d+) top_p=(\S+) seed=(\d+)", text)
        assert m, f"not a decoding rule: {text!r}"
        return cls(float(m.group(1)), int(m.group(2)), float(m.group(3)), int(m.group(4)))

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
        """Keyword arguments that make grpo_medusa.common.fastgen.generate apply this rule."""
        if self.greedy:
            return dict(greedy=True)
        return dict(greedy=False, temperature=self.temperature, top_k=self.top_k, top_p=self.top_p, seed=self.seed,
                    row_streams=True)


GREEDY = DecodingRule()


def protocol_rule(protocol: dict, seed: int = None) -> DecodingRule:
    """The rule of one entry of configs/eval_protocol.yaml: `decoding: greedy`, or `decoding: sample` with
    temperature / top_k / top_p. A sampled entry lists its reported seeds; without `seed` the first one is used."""
    if protocol.get("decoding", "greedy") == "greedy":
        return GREEDY
    assert protocol["decoding"] == "sample", f"decoding must be greedy or sample, not {protocol['decoding']!r}"
    seed = protocol["seeds"][0] if seed is None else seed
    return DecodingRule(protocol["temperature"], protocol.get("top_k", 0), protocol.get("top_p", 1.0), seed)


def add_rule_arguments(ap):
    """Command-line options of the decoding rule (the same names as in grpo_medusa.eval.run_eval)."""
    ap.add_argument("--temperature", type=float, default=None,
                    help="sample at this temperature (with --top-k / --top-p) instead of the protocol's rule")
    ap.add_argument("--top-k", type=int, default=0, help="with --temperature: keep the k most likely tokens (0 = all)")
    ap.add_argument("--top-p", type=float, default=1.0, help="with --temperature: nucleus mass (1.0 = all)")
    ap.add_argument("--seed", type=int, default=None,
                    help="sampling seed (default: the first seed of a sampled protocol, else 0)")


def rule_from_args(args, protocol: dict = None) -> DecodingRule:
    """--temperature (with --top-k / --top-p) replaces the protocol's rule; --seed is the seed of either. Without a
    protocol and without --temperature: greedy."""
    if args.temperature is not None:
        return DecodingRule(args.temperature, args.top_k, args.top_p, args.seed or 0)
    return protocol_rule(protocol, args.seed) if protocol else GREEDY

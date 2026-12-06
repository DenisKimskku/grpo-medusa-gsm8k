"""Prompt construction. The same function builds the prompt for the baseline, for GRPO rollouts and for every
evaluation, so the only difference between compared systems is the model parameters."""
from dataclasses import dataclass

from .constants import PROMPT_SUFFIX


def build_messages(question: str) -> list:
    return [{"role": "user", "content": question.strip() + PROMPT_SUFFIX}]


def render_prompt(tok, question: str, thinking: bool) -> str:
    """Chat-templated prompt text ending with the assistant header.
    thinking=False makes the Qwen3 template append an empty <think></think> block, which switches reasoning off."""
    return tok.apply_chat_template(build_messages(question), tokenize=False, add_generation_prompt=True,
                                   enable_thinking=thinking)


def encode_prompt(tok, question: str, thinking: bool) -> list:
    """Token ids of the prompt (the template already contains every special token)."""
    return tok(render_prompt(tok, question, thinking), add_special_tokens=False).input_ids


@dataclass(frozen=True)
class SpecialIds:
    im_end: int        # <|im_end|>: end of the assistant turn (the EOS the model emits)
    endoftext: int     # <|endoftext|>: used as padding, also treated as a stop token
    think_open: int    # <think>
    think_close: int   # </think>

    @property
    def stop_ids(self) -> tuple:
        return (self.im_end, self.endoftext)

    @property
    def pad_id(self) -> int:
        return self.endoftext


def special_ids(tok) -> SpecialIds:
    ids = SpecialIds(*(tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>", "<think>", "</think>")))
    assert all(isinstance(i, int) and i >= 0 for i in (ids.im_end, ids.endoftext, ids.think_open, ids.think_close))
    return ids


def decode_completion(tok, token_ids: list) -> str:
    """Generated ids -> text. Stop tokens are dropped; <think>/</think> are kept because the parser needs them."""
    stop = set(special_ids(tok).stop_ids)
    return tok.decode([t for t in token_ids if t not in stop], skip_special_tokens=False)

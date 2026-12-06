"""Final-answer extraction and scoring. One parser for every system and for the GRPO reward.

Rules, applied to the text after the reasoning block:
  1. "hash"  : the first number after the last "####"            (the format the prompt asks for)
  2. "boxed" : the last number inside the last \\boxed{...}
  3. "last"  : the last number in the text
A response whose <think> block is never closed has no answer. Missing or unparsable answers count as incorrect.
"Strict" accuracy accepts rule 1 only; the headline ("lenient") accuracy accepts all three.
"""
import re
from dataclasses import dataclass
from typing import Optional

# 1,234,567.89 | 1234.5 | -7   (commas only as thousands separators, so "3,5" is two numbers)
_NUM = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def find_numbers(text: str) -> list:
    out = []
    for m in _NUM.finditer(text):
        s = m.group(0)
        if s[0] == "-" and m.start() > 0 and text[m.start() - 1].isalnum():
            s = s[1:]                      # "3-5", "x-5": a hyphen, not a minus sign
        out.append(float(s.replace(",", "")))
    return out


@dataclass(frozen=True)
class Parsed:
    value: Optional[float]         # extracted answer, None if there is none
    rule: Optional[str]            # "hash" | "boxed" | "last" | None
    think_closed: Optional[bool]   # None when the text contains no <think> tag at all

    @property
    def strict(self) -> bool:
        return self.rule == "hash"


def answer_region(text: str):
    """Text in which the final answer is searched: everything after the last </think>."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1], True
    if "<think>" in text:
        return None, False                 # reasoning never finished -> no answer
    return text, None


def _boxed_content(region: str) -> Optional[str]:
    start = region.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth, j = 1, i
    while j < len(region) and depth > 0:
        depth += {"{": 1, "}": -1}.get(region[j], 0)
        j += 1
    return region[i:j - 1] if depth == 0 else region[i:]


def extract_answer(text: str) -> Parsed:
    region, closed = answer_region(text)
    if region is None:
        return Parsed(None, None, closed)
    k = region.rfind("####")
    if k >= 0:
        nums = find_numbers(region[k + 4:])
        if nums:
            return Parsed(nums[0], "hash", closed)
    boxed = _boxed_content(region)
    if boxed is not None:
        nums = find_numbers(boxed)
        if nums:
            return Parsed(nums[-1], "boxed", closed)
    nums = find_numbers(region)
    if nums:
        return Parsed(nums[-1], "last", closed)
    return Parsed(None, None, closed)


def gold_answer(reference_solution: str) -> float:
    """GSM8K reference solutions end with '#### <number>'."""
    return float(reference_solution.rsplit("####", 1)[1].strip().replace(",", "").replace("$", ""))


def is_correct(pred: Optional[float], gold: float) -> bool:
    return pred is not None and abs(pred - gold) < 1e-4


def format_number(x: Optional[float]) -> Optional[str]:
    """Canonical string for result files: 18.0 -> '18', 0.5 -> '0.5', None -> None."""
    if x is None:
        return None
    return str(int(x)) if float(x).is_integer() and abs(x) < 1e15 else repr(float(x))

"""GSM8K access. A problem is identified by its position in the official split: gsm8k-train-0042, gsm8k-test-1318.

Our own subsets of the official TRAIN split are stored in splits/split_v1.json (built by p2.data.make_split):
  "train"   problems used for GRPO
  "medusa"  problems reserved for generating Medusa head training sequences (never used for GRPO)
  "val"     validation: every checkpoint / hyper-parameter / threshold choice is made on these
  "excluded" train problems dropped because they are near-copies of official test problems
The official test split is only read by the final evaluation.
"""
import json
from functools import lru_cache

from .answer import gold_answer
from .constants import GSM8K_REVISION, SPLIT_FILE

SUBSETS = ("train", "medusa", "val")


def problem_id(split: str, index: int) -> str:
    return f"gsm8k-{split}-{index:04d}"


@lru_cache(maxsize=None)
def load_gsm8k(split: str) -> list:
    """split: 'train' or 'test'. Returns a list of dicts: id, index, question, reference, gold."""
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split, revision=GSM8K_REVISION)
    return [dict(id=problem_id(split, i), index=i, question=r["question"], reference=r["answer"],
                 gold=gold_answer(r["answer"])) for i, r in enumerate(ds)]


@lru_cache(maxsize=None)
def load_split(path: str = str(SPLIT_FILE)) -> dict:
    with open(path) as f:
        return json.load(f)


def get_problems(subset: str, limit: int = None) -> list:
    """subset: 'train' | 'medusa' | 'val' (our subsets of official train) or 'test' (official test, final runs only)."""
    if subset == "test":
        problems = load_gsm8k("test")
    else:
        assert subset in SUBSETS, subset
        train = load_gsm8k("train")
        problems = [train[i] for i in load_split()[subset]]
    return problems[:limit] if limit else problems

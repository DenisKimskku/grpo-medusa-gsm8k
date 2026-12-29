"""GSM8K access. A problem is identified by its position in the official split: gsm8k-train-0042, gsm8k-test-1318.

Our own subsets of the official TRAIN split are stored in splits/split_v1.json (built by grpo_medusa.data.make_split):
  "train"   problems used for GRPO
  "medusa"  problems reserved for generating Medusa head training sequences (never used for GRPO)
  "val"     validation: every checkpoint / hyper-parameter / threshold choice is made on these
  "excluded" train problems dropped because they are near-copies of official test problems
The official test split is only read by the final evaluation.
"""
import json
import os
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


def add_problem_arguments(ap) -> None:
    """Command-line options that choose the problems of a decoding run (grpo_medusa.eval.run_eval, grpo_medusa.medusa.decode)."""
    ap.add_argument("--subset", choices=SUBSETS + ("test",), help="our subsets of official train, or test")
    ap.add_argument("--indices-file", help='json {"indices": [...]}: these official-train problems instead of --subset')
    ap.add_argument("--final", action="store_true", help="required with --subset test (final runs only)")
    ap.add_argument("--limit", type=int, help="only the first N problems")


def problems_from_args(ap, args) -> tuple:
    """(problems, subset label for the result file) from the options of add_problem_arguments; misuse is reported
    through ap.error. The official test split needs --final."""
    if (args.subset is None) == (args.indices_file is None):
        ap.error("give exactly one of --subset and --indices-file")
    if args.subset == "test" and not args.final:
        ap.error("--subset test reads the official test split: final runs only, add --final")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be at least 1")
    if args.subset:
        return get_problems(args.subset, args.limit), args.subset
    with open(args.indices_file) as f:
        indices = json.load(f)["indices"]
    train = load_gsm8k("train")
    return [train[i] for i in indices[:args.limit]], "train-indices:" + os.path.basename(args.indices_file)

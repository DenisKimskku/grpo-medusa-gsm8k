"""Result files (baseline.json / stage1.json / stage2.json and every validation run use the same layout).

{
  "meta":    {... system name, model, split, decoding settings, code version ...},
  "summary": {"n", "accuracy", "accuracy_strict", "mean_tokens", "finished_rate", ...},
  "results": [{"id": "gsm8k-test-0000", "gold": "18", "answer": "18", "correct": true, "strict": true,
               "n_tokens": 612, "n_think_tokens": 540, "finished": true, "response": "<think>...", ...}, ...]
}
"n_tokens" counts every generated token, reasoning included (the stop token counts as one token).
"""
import json
import os
import subprocess
import time

from .answer import extract_answer, format_number, is_correct
from .constants import REPO_ROOT


def score_completion(problem: dict, token_ids: list, finished: bool, text: str, think_close_id: int) -> dict:
    """One row of a result file for one generated completion."""
    parsed = extract_answer(text)
    n_think = token_ids.index(think_close_id) + 1 if think_close_id in token_ids else None
    return dict(id=problem["id"], gold=format_number(problem["gold"]), answer=format_number(parsed.value),
                correct=is_correct(parsed.value, problem["gold"]), strict=parsed.strict, rule=parsed.rule,
                n_tokens=len(token_ids), n_think_tokens=n_think, finished=bool(finished), response=text)


def summarize(rows: list) -> dict:
    n = len(rows)
    return dict(n=n,
                accuracy=sum(r["correct"] for r in rows) / n,
                accuracy_strict=sum(r["correct"] and r["strict"] for r in rows) / n,
                n_correct=sum(r["correct"] for r in rows),
                mean_tokens=sum(r["n_tokens"] for r in rows) / n,
                finished_rate=sum(r["finished"] for r in rows) / n,
                no_answer_rate=sum(r["answer"] is None for r in rows) / n)


def code_version() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True).stdout.strip()     # modified tracked files only
        return (rev or "unknown") + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


def write_results(path: str, meta: dict, rows: list, extra_summary: dict = None) -> dict:
    summary = summarize(rows)
    summary.update(extra_summary or {})
    meta = dict(meta, written=time.strftime("%Y-%m-%d %H:%M:%S"), code_version=code_version())
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(meta=meta, summary=summary, results=rows), f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)
    return summary


def read_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)

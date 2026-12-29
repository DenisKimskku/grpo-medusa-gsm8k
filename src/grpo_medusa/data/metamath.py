"""Extra training questions from MetaMathQA (meta-math/MetaMathQA; public math data is allowed by the course).

Only rows of type "GSM_Rephrased" are used: LLM rewordings of official GSM8K-train questions. Every row quotes its
seed question verbatim in `original_question`, so "is this a variant of a held-out problem?" has an exact answer:
a row is kept only if its seed is in our train or medusa subset. We keep the reworded QUESTION and the seed's gold
NUMBER; the MetaMathQA solution text is only used to check that the rewording still has the seed's answer.

    python -m grpo_medusa.data.metamath      writes $ARTIFACTS_DIR/data/rephrased_v1.jsonl and rephrased_v1.summary.json
                                    (after grpo_medusa.data.make_split; run grpo_medusa.data.leakcheck afterwards)

Backward questions (optional second pool, `python -m grpo_medusa.data.metamath backward` -> backward_v1.jsonl): rows of type
"GSM_SV" and "GSM_FOBAR" hide one number of the seed question behind "x", state the seed's answer and ask for x.
They are new problems (other unknown, other reasoning direction) on the stories of the training questions. The gold
answer is the hidden number, so a row is kept only if the answer MetaMathQA gives is a number of its seed question
and the query contains the variable x. The same seed rule and near-duplicate rule as for the rewordings apply.
"""
import json
import re
from collections import Counter

from grpo_medusa.common.answer import find_numbers, is_correct
from grpo_medusa.common.constants import ARTIFACTS
from grpo_medusa.common.data import load_gsm8k, load_split

SOURCE = dict(repo_id="meta-math/MetaMathQA", filename="MetaMathQA-395K.json", repo_type="dataset",
              revision="aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18")
OUT_FILE = ARTIFACTS / "data" / "rephrased_v1.jsonl"
BACKWARD_FILE = ARTIFACTS / "data" / "backward_v1.jsonl"
_FINAL = re.compile(r"The answer is:\s*(-?\d+(?:\.\d+)?)\s*$")


def final_answer(response: str):
    """The number after the trailing "The answer is:" of a MetaMathQA solution. None if the solution does not end
    that way or the answer is not a plain number (such a row is dropped rather than guessed at)."""
    m = _FINAL.search(response)
    return float(m.group(1)) if m else None


def build() -> dict:
    # hf_hub_download (the downloader underneath `datasets`) returns the cached file and also works offline;
    # datasets.load_dataset cannot open this repository without a connection.
    from huggingface_hub import hf_hub_download

    from grpo_medusa.data import neardup                            # scikit-learn + MiniLM: needed to build, not to load
    with open(hf_hub_download(**SOURCE)) as f:             # a JSON list of {query, response, type, original_question}
        rows = [r for r in json.load(f) if r["type"] == "GSM_Rephrased"]
    train, split = load_gsm8k("train"), load_split()
    seed_of = {p["question"]: p["index"] for p in train}
    subset_of = {i: name for name in ("train", "medusa", "val") for i in split[name]}
    subset_of.update({e["index"]: "excluded" for e in split["excluded"]})

    candidates, dropped = [], Counter()
    seen = {neardup.clean(p["question"]) for p in train}   # a "rewording" equal to an original question adds nothing
    for r in rows:
        seed = seed_of.get(r["original_question"])
        subset = subset_of.get(seed, "unknown")
        key = neardup.clean(r["query"])                    # same words and numbers = same question
        if subset not in ("train", "medusa"):
            dropped["seed_" + subset] += 1                 # a variant of a held-out (val / excluded) problem
        elif not is_correct(final_answer(r["response"]), train[seed]["gold"]):
            dropped["answer_differs_from_seed"] += 1
        elif key in seen:
            dropped["duplicate_question"] += 1
        else:
            seen.add(key)
            candidates.append(dict(seed_index=seed, subset=subset, question=r["query"].strip(),
                                   gold=train[seed]["gold"]))

    kept = _drop_near_held_out(candidates, train, split, dropped)
    return _write(OUT_FILE, kept, split, dict(source=SOURCE, gsm_rephrased_rows=len(rows)), dropped)


def _drop_near_held_out(candidates: list, train: list, split: dict, dropped: Counter) -> list:
    """Leak rule: a variant may have drifted towards a held-out question that its seed was not close to."""
    from grpo_medusa.data import neardup
    held = [train[i]["question"] for i in split["val"]] + [p["question"] for p in load_gsm8k("test")]
    held_f, candidates_f = neardup.featurize(held), neardup.featurize([r["question"] for r in candidates])
    kept = []
    for a in range(0, len(candidates), 2048):              # row blocks keep the dense cosine matrices small
        close = neardup.closeness(*neardup.cosines(tuple(f[a:a + 2048] for f in candidates_f), held_f))
        for r, c, j in zip(candidates[a:a + 2048], close.max(1), close.argmax(1)):
            if c >= neardup.BUILD_MIN:
                dropped["near_duplicate_of_" + ("val" if j < len(split["val"]) else "test")] += 1
            else:
                kept.append(r)
    kept.sort(key=lambda r: r["seed_index"])               # stable: variants of one seed keep their source order
    return kept


def _write(out_file, kept: list, split: dict, head: dict, dropped: Counter) -> dict:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = dict(**head, kept=len(kept), dropped=dict(dropped))
    for name in ("train", "medusa"):
        per_seed = Counter(r["seed_index"] for r in kept if r["subset"] == name)
        summary[name] = dict(rows=sum(per_seed.values()), seeds_covered=len(per_seed), seeds=len(split[name]),
                             mean_rows_per_covered_seed=round(sum(per_seed.values()) / len(per_seed), 2))
    with open(out_file.with_suffix(".summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def backward_gold(row: dict):
    """Gold answer of a GSM_SV / GSM_FOBAR row, or None if the row is not usable: the answer has to be a number
    that the seed question states (the one hidden behind x) and the query has to ask for x."""
    answer = final_answer(row["response"])
    if answer is None or not re.search(r"\bx\b", row["query"]):
        return None
    return answer if any(is_correct(answer, n) for n in find_numbers(row["original_question"])) else None


def build_backward() -> dict:
    from huggingface_hub import hf_hub_download

    from grpo_medusa.data import neardup
    with open(hf_hub_download(**SOURCE)) as f:
        rows = [r for r in json.load(f) if r["type"] in ("GSM_SV", "GSM_FOBAR")]
    train, split = load_gsm8k("train"), load_split()
    seed_of = {p["question"]: p["index"] for p in train}
    subset_of = {i: name for name in ("train", "medusa", "val") for i in split[name]}
    subset_of.update({e["index"]: "excluded" for e in split["excluded"]})
    candidates, dropped, seen = [], Counter(), set()
    for r in rows:
        seed = seed_of.get(r["original_question"])
        subset, gold, key = subset_of.get(seed, "unknown"), backward_gold(r), neardup.clean(r["query"])
        if subset not in ("train", "medusa"):
            dropped["seed_" + subset] += 1                 # a variant of a held-out (val / excluded) problem
        elif gold is None:
            dropped["answer_not_a_number_of_the_seed"] += 1
        elif key in seen:
            dropped["duplicate_question"] += 1
        else:
            seen.add(key)
            candidates.append(dict(seed_index=seed, subset=subset, kind=r["type"][4:], question=r["query"].strip(),
                                   gold=gold))
    kept = _drop_near_held_out(candidates, train, split, dropped)
    return _write(BACKWARD_FILE, kept, split, dict(source=SOURCE, gsm_backward_rows=len(rows)), dropped)


def _load(path, subset: str) -> dict:
    members, out = set(load_split()[subset]), {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["subset"] == subset:
                assert r["seed_index"] in members, f"{path} does not match the split: rebuild it"
                out.setdefault(r["seed_index"], []).append(dict(question=r["question"], gold=r["gold"]))
    return out


def load_rephrased(subset: str) -> dict:
    """seed_index -> [{"question", "gold"}, ...]: the kept rewordings of the problems of `subset` (train | medusa)."""
    return _load(OUT_FILE, subset)


def load_backward(subset: str) -> dict:
    """seed_index -> [{"question", "gold"}, ...]: the kept backward questions on the problems of `subset`."""
    return _load(BACKWARD_FILE, subset)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pool", nargs="?", choices=["rephrased", "backward"], default="rephrased")
    print(json.dumps(build_backward() if ap.parse_args().pool == "backward" else build(), indent=1))

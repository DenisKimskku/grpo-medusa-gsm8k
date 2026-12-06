"""Extra training questions from MetaMathQA (meta-math/MetaMathQA; public math data is allowed by the course).

Only rows of type "GSM_Rephrased" are used: LLM rewordings of official GSM8K-train questions. Every row quotes its
seed question verbatim in `original_question`, so "is this a variant of a held-out problem?" has an exact answer:
a row is kept only if its seed is in our train or medusa subset. We keep the reworded QUESTION and the seed's gold
NUMBER; the MetaMathQA solution text is only used to check that the rewording still has the seed's answer.

    python -m p2.data.metamath      writes $P2_ARTIFACTS/data/rephrased_v1.jsonl and rephrased_v1.summary.json
                                    (after p2.data.make_split; run p2.data.leakcheck afterwards)
"""
import json
import re
from collections import Counter

from p2.common.answer import is_correct
from p2.common.constants import ARTIFACTS
from p2.common.data import load_gsm8k, load_split

SOURCE = dict(repo_id="meta-math/MetaMathQA", filename="MetaMathQA-395K.json", repo_type="dataset",
              revision="aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18")
OUT_FILE = ARTIFACTS / "data" / "rephrased_v1.jsonl"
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

    from p2.data import neardup                            # scikit-learn + MiniLM: needed to build, not to load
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

    # Leak rule: a rewording may have drifted towards a held-out question that its seed was not close to.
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
    kept.sort(key=lambda r: r["seed_index"])               # stable: rewordings of one seed keep their source order

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = dict(source=SOURCE, gsm_rephrased_rows=len(rows), kept=len(kept), dropped=dict(dropped))
    for name in ("train", "medusa"):
        per_seed = Counter(r["seed_index"] for r in kept if r["subset"] == name)
        summary[name] = dict(rows=sum(per_seed.values()), seeds_covered=len(per_seed), seeds=len(split[name]),
                             mean_rows_per_covered_seed=round(sum(per_seed.values()) / len(per_seed), 2))
    with open(OUT_FILE.with_suffix(".summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def load_rephrased(subset: str) -> dict:
    """seed_index -> [{"question", "gold"}, ...]: the kept rewordings of the problems of `subset` (train | medusa)."""
    members, out = set(load_split()[subset]), {}
    with open(OUT_FILE) as f:
        for line in f:
            r = json.loads(line)
            if r["subset"] == subset:
                assert r["seed_index"] in members, f"{OUT_FILE} does not match the split: rebuild it"
                out.setdefault(r["seed_index"], []).append(dict(question=r["question"], gold=r["gold"]))
    return out


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))

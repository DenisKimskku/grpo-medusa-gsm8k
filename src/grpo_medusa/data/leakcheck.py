"""Leak check:  python -m grpo_medusa.data.leakcheck      (exit code 1 if anything is wrong)

Claim checked: no question we train on is a near-duplicate (grpo_medusa.data.neardup: TF-IDF cosine >= 0.35 or MiniLM
cosine >= 0.82) of a held-out question.
  training questions = our train and medusa subsets of GSM8K + the MetaMathQA rewordings (rephrased_v1.jsonl, if built)
  held-out questions = our val subset + the official test split
The check starts from the finished files and compares every training question with every held-out question. It
shares only the similarity definition with the builders: it knows nothing about clusters or seed mapping.
Writes $ARTIFACTS_DIR/data/leakcheck_v1.json. Run it again whenever the split or the rephrased file is rebuilt.
"""
import hashlib
import json
import sys
import time

import numpy as np

from grpo_medusa.common.constants import ARTIFACTS, SPLIT_FILE
from grpo_medusa.common.data import load_gsm8k, problem_id
from grpo_medusa.data import neardup
from grpo_medusa.data.metamath import OUT_FILE as REPHRASED_FILE

REPORT_FILE = ARTIFACTS / "data" / "leakcheck_v1.json"


def main() -> int:
    with open(SPLIT_FILE) as f:
        split = json.load(f)
    train, test = load_gsm8k("train"), load_gsm8k("test")
    parts = [split["train"], split["medusa"], split["val"], [e["index"] for e in split["excluded"]]]
    is_partition = sorted(i for part in parts for i in part) == list(range(len(train)))

    # everything we train on as (source, label, question); everything held out as (label, question)
    training = [(name, f"{train[i]['id']} ({name})", train[i]["question"])
                for name in ("train", "medusa") for i in split[name]]
    wrong_seed = 0                                         # rewordings whose seed is not in the subset they claim
    if REPHRASED_FILE.exists():
        members = {name: set(split[name]) for name in ("train", "medusa")}
        with open(REPHRASED_FILE) as f:
            for line in f:
                r = json.loads(line)
                wrong_seed += r["seed_index"] not in members.get(r["subset"], ())
                label = f"rewording of {problem_id('train', r['seed_index'])} ({r['subset']})"
                training.append(("rephrased", label, r["question"]))
    held = [(f"{train[i]['id']} (val)", train[i]["question"]) for i in split["val"]]
    held += [(p["id"], p["question"]) for p in test]
    held_f = neardup.featurize([q for _, q in held])

    # Positive control: copies of held-out questions, featurized afresh like training questions, must come out
    # with cosine 1 on both measures. A broken detector would otherwise report "no leak" forever.
    tfidf, emb = neardup.cosines(neardup.featurize([q for _, q in held[::25]]), tuple(f[::25] for f in held_f))
    detector_works = bool(min(tfidf.diagonal().min(), emb.diagonal().min()) > 0.999)

    training_f = neardup.featurize([q for _, _, q in training])
    best = np.zeros((len(training), 3), np.float32)        # per training question: max tfidf, max embed, closeness
    nearest = np.zeros(len(training), int)                 # its closest held-out question ...
    pair = np.zeros((len(training), 2), np.float32)        # ... and the (tfidf, embed) cosines of that pair
    for a in range(0, len(training), 2048):                # row blocks keep the dense cosine matrices small
        tfidf, emb = neardup.cosines(tuple(f[a:a + 2048] for f in training_f), held_f)
        close = neardup.closeness(tfidf, emb)
        j, rows = close.argmax(1), np.arange(len(close))
        best[a:a + 2048] = np.stack([tfidf.max(1), emb.max(1), close.max(1)], axis=1)
        nearest[a:a + 2048], pair[a:a + 2048] = j, np.stack([tfidf[rows, j], emb[rows, j]], axis=1)
    violation = (best[:, 0] >= neardup.TFIDF_MIN) | (best[:, 1] >= neardup.EMBED_MIN)      # the rule, written out

    sources = np.array([source for source, _, _ in training])
    report = dict(
        ok=bool(is_partition and detector_works and wrong_seed == 0 and not violation.any()),
        checked=time.strftime("%Y-%m-%d %H:%M:%S"),
        files={str(path): hashlib.md5(path.read_bytes()).hexdigest()                       # what exactly was checked
               for path in (SPLIT_FILE, REPHRASED_FILE) if path.exists()},
        rule=dict(tfidf_min=neardup.TFIDF_MIN, embed_min=neardup.EMBED_MIN),
        split_is_partition=is_partition, detector_works=detector_works, rephrased_rows_with_wrong_seed=wrong_seed,
        violations=int(violation.sum()), held_out=dict(val=len(split["val"]), test=len(test)), training={},
        closest_pairs=[dict(closeness=round(float(best[i, 2]), 4), tfidf=round(float(pair[i, 0]), 4),
                            embed=round(float(pair[i, 1]), 4), training=training[i][1], held_out=held[nearest[i]][0],
                            training_question=training[i][2], held_out_question=held[nearest[i]][1])
                       for i in np.argsort(-best[:, 2])[:20].tolist()])
    for name in ("train", "medusa", "rephrased"):
        rows = sources == name
        if rows.any():
            report["training"][name] = dict(questions=int(rows.sum()), violations=int(violation[rows].sum()),
                                            max_tfidf=round(float(best[rows, 0].max()), 4),
                                            max_embed=round(float(best[rows, 1].max()), 4))
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_FILE, "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in report.items() if k != "closest_pairs"}, indent=1))
    print("LEAK CHECK", "PASSED" if report["ok"] else "FAILED", "->", REPORT_FILE)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    sys.exit(main())

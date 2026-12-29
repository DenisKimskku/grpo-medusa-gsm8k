"""Builds splits/split_v1.json: our subsets of the official GSM8K train split (the test split is never split).

  excluded  train problems that are near-duplicates (grpo_medusa.data.neardup) of an official TEST problem: never used
  val       1,200 problems: the 300 already used for exploratory measurements (with their clusters; they stay in
            val even if they resemble a test problem), plus randomly drawn clusters
  medusa    1,000 problems reserved for Medusa head training
  train     the rest (GRPO)
A cluster is a connected component of the near-duplicate graph over the non-excluded problems. Clusters are never
split, so no problem of one subset has a near-duplicate in another subset.

    python -m grpo_medusa.data.make_split        (deterministic: running it again writes the identical file)
    then: python -m grpo_medusa.data.metamath, python -m grpo_medusa.data.leakcheck
"""
import hashlib
import json

import numpy as np

from grpo_medusa.common.constants import SPLIT_FILE
from grpo_medusa.common.data import load_gsm8k
from grpo_medusa.data import neardup

N_VAL, N_MEDUSA = 1200, 1000
SEED = 20261206          # the day the split was made; never tuned


def forced_val(n_train: int) -> set:
    """The 300 problems that were drawn this way for baseline measurements before the split existed.
    They have influenced early decisions, so they (and their clusters) must be validation problems."""
    return set(np.random.RandomState(0).choice(n_train, 300, replace=False).tolist())


def connected_components(nodes, edges) -> list:
    """Union-find over `nodes` (ints) joined by `edges` (pairs). Returns the clusters as sorted lists, ordered by
    their smallest member."""
    parent = {v: v for v in nodes}

    def root(v):
        while parent[v] != v:
            v = parent[v]
        return v

    for a, b in edges:
        parent[root(a)] = root(b)
    clusters = {}
    for v in sorted(parent):
        clusters.setdefault(root(v), []).append(v)
    return sorted(clusters.values())


def assign_clusters(clusters: list, forced: set, n_val: int, n_medusa: int, seed: int) -> dict:
    """Whole clusters -> val / medusa / train. Clusters that hold a forced problem go to val. The others are
    visited in a seeded random order; each goes to val if all of it still fits, else to medusa if it fits there,
    else to train. With many one-problem clusters both target sizes are met exactly.
    The random order is the order of SHA-256(seed, smallest member): a cluster's place depends only on itself, so
    one changed cluster (a pair sitting exactly on a threshold) cannot reshuffle all the others."""
    order = sorted(clusters, key=lambda c: hashlib.sha256(f"{seed}:{c[0]}".encode()).hexdigest())
    out = {"val": [v for c in order if forced & set(c) for v in c], "medusa": [], "train": []}
    for c in order:
        if not forced & set(c):
            fits_val, fits_medusa = len(out["val"]) + len(c) <= n_val, len(out["medusa"]) + len(c) <= n_medusa
            out["val" if fits_val else "medusa" if fits_medusa else "train"] += c
    return {name: sorted(members) for name, members in out.items()}


def build() -> dict:
    train_q = [p["question"] for p in load_gsm8k("train")]
    test_q = [p["question"] for p in load_gsm8k("test")]
    forced = forced_val(len(train_q))
    train_f = neardup.featurize(train_q)

    # 1. train problems that are near-duplicates of a test problem, each with its closest test problem as evidence.
    #    They are excluded, except forced problems: those stay in val (held out either way; listed in meta).
    tfidf, emb = neardup.cosines(train_f, neardup.featurize(test_q))
    close = neardup.closeness(tfidf, emb)
    near_test = []
    for i in np.flatnonzero(close.max(1) >= neardup.BUILD_MIN).tolist():
        j = int(close[i].argmax())
        by_tfidf = tfidf[i, j] / neardup.TFIDF_MIN >= emb[i, j] / neardup.EMBED_MIN
        near_test.append(dict(index=i, reason="tfidf" if by_tfidf else "embed", test_index=j,
                              similarity=round(float(tfidf[i, j] if by_tfidf else emb[i, j]), 4)))
    excluded = [e for e in near_test if e["index"] not in forced]

    # 2. clusters of the remaining problems
    kept = set(range(len(train_q))) - {e["index"] for e in excluded}
    pairs = np.argwhere(np.triu(neardup.closeness(*neardup.cosines(train_f, train_f)) >= neardup.BUILD_MIN, k=1))
    edges = [(a, b) for a, b in pairs.tolist() if a in kept and b in kept]
    clusters = connected_components(kept, edges)

    # 3. whole clusters -> subsets
    subsets = assign_clusters(clusters, forced, N_VAL, N_MEDUSA, SEED)
    sizes = sorted((len(c) for c in clusters), reverse=True)
    meta = dict(
        built_by="python -m grpo_medusa.data.make_split",
        source=f"openai/gsm8k main: official train ({len(train_q)} problems); official test ({len(test_q)}) "
               "read as text only, to find its near-duplicates in train",
        rule="near-duplicate = TF-IDF cosine (word 1-2-grams; max of raw and digit-masked text) >= tfidf_min "
             "OR all-MiniLM-L6-v2 cosine >= embed_min; the builder applies both thresholds times build_min",
        tfidf_min=neardup.TFIDF_MIN, embed_min=neardup.EMBED_MIN, build_min=neardup.BUILD_MIN,
        embed_model=f"{neardup.EMBED_MODEL}@{neardup.EMBED_REVISION}", seed=SEED,
        forced_val=f"np.random.RandomState(0).choice({len(train_q)}, 300, replace=False): used for measurements "
                   "before the split existed; they and their clusters are in val",
        forced_val_near_test=[e for e in near_test if e["index"] in forced],
        counts=dict(train=len(subsets["train"]), medusa=len(subsets["medusa"]), val=len(subsets["val"]),
                    excluded=len(excluded), val_from_forced_clusters=sum(len(c) for c in clusters if forced & set(c)),
                    near_duplicate_pairs=len(edges), clusters=len(clusters),
                    clusters_larger_than_1=sum(s > 1 for s in sizes), largest_clusters=sizes[:5]))
    return dict(meta=meta, train=subsets["train"], medusa=subsets["medusa"], val=subsets["val"], excluded=excluded)


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    split = build()
    SPLIT_FILE.parent.mkdir(exist_ok=True)
    with open(SPLIT_FILE, "w") as f:                         # one top-level key per line keeps the file readable
        f.write("{\n" + ",\n".join(f'"{key}": {json.dumps(value)}' for key, value in split.items()) + "\n}\n")
    print(json.dumps(split["meta"], indent=1))

"""grpo_medusa.data: the stored split, cluster assignment, the near-duplicate rule, the leak checker, the MetaMathQA helpers.
CPU only; needs the cached GSM8K dataset and the small MiniLM encoder."""
import json
import re

import numpy as np
import pytest

from grpo_medusa.common.constants import SPLIT_FILE
from grpo_medusa.common.data import get_problems, load_gsm8k
from grpo_medusa.data import leakcheck, metamath, neardup
from grpo_medusa.data.make_split import N_MEDUSA, N_VAL, assign_clusters, connected_components, forced_val

N_TRAIN, N_TEST = 7473, 1319        # sizes of the official GSM8K splits


@pytest.fixture(scope="module")
def split():
    with open(SPLIT_FILE) as f:
        return json.load(f)


# ---- the stored split ------------------------------------------------------------------------------------------

def test_split_is_a_partition_of_official_train(split):
    parts = [split["train"], split["medusa"], split["val"], [e["index"] for e in split["excluded"]]]
    for part in parts:
        assert part == sorted(part) and all(type(i) is int for i in part)
    assert sorted(i for part in parts for i in part) == list(range(N_TRAIN))      # complete, pairwise disjoint


def test_split_sizes(split):
    assert len(split["val"]) == N_VAL == 1200
    assert len(split["medusa"]) == N_MEDUSA == 1000
    assert len(split["train"]) == N_TRAIN - 1200 - 1000 - len(split["excluded"])
    counts = split["meta"]["counts"]
    assert [counts[k] for k in ("train", "medusa", "val", "excluded")] == \
           [len(split[k]) for k in ("train", "medusa", "val", "excluded")]


def test_forced_problems_are_in_val(split):
    forced = forced_val(N_TRAIN)
    assert len(forced) == 300 and {6447, 6827, 39, 4229, 5594} <= forced     # start of the recorded exploratory draw
    assert forced <= set(split["val"])


def test_excluded_entries_carry_evidence(split):
    assert not {e["index"] for e in split["excluded"]} & forced_val(N_TRAIN)
    for e in split["excluded"] + split["meta"]["forced_val_near_test"]:
        assert set(e) == {"index", "reason", "test_index", "similarity"} and 0 <= e["test_index"] < N_TEST
        threshold = {"tfidf": neardup.TFIDF_MIN, "embed": neardup.EMBED_MIN}[e["reason"]]
        assert e["similarity"] >= threshold * neardup.BUILD_MIN - 1e-4          # 1e-4: stored with 4 decimals


def test_shared_loader_reads_the_split(split):
    val = get_problems("val")
    assert [p["index"] for p in val] == split["val"] and val[0]["id"] == f"gsm8k-train-{split['val'][0]:04d}"
    assert len(get_problems("train")) + len(get_problems("medusa")) == len(split["train"]) + 1000


# ---- clustering and assignment (toy inputs) --------------------------------------------------------------------

def test_connected_components():
    assert connected_components(range(8), [(0, 1), (1, 2), (5, 4), (7, 2)]) == [[0, 1, 2, 7], [3], [4, 5], [6]]
    assert connected_components([3, 9], []) == [[3], [9]]


def test_assignment_never_splits_a_cluster_and_is_deterministic():
    rng = np.random.RandomState(0)
    for trial in range(30):
        clusters = connected_components(range(60), rng.randint(0, 60, size=(20, 2)).tolist())
        forced = set(rng.choice(60, 4, replace=False).tolist())
        out = assign_clusters(clusters, forced, n_val=20, n_medusa=10, seed=trial)
        assert out == assign_clusters(clusters, forced, n_val=20, n_medusa=10, seed=trial)
        assert sorted(out["val"] + out["medusa"] + out["train"]) == list(range(60))
        assert forced <= set(out["val"])
        for cluster in clusters:                               # each cluster lies inside exactly one subset
            assert sum(set(cluster) <= set(members) for members in out.values()) == 1
        forced_total = sum(len(c) for c in clusters if forced & set(c))
        assert len(out["val"]) <= max(20, forced_total) and len(out["medusa"]) <= 10


def test_assignment_meets_the_sizes_exactly_when_single_problem_clusters_remain():
    clusters = connected_components(range(100), [(0, 1), (1, 2), (3, 4), (5, 6), (6, 7), (7, 8)])
    results = [assign_clusters(clusters, {4}, n_val=10, n_medusa=7, seed=seed) for seed in range(10)]
    assert all(len(r["val"]) == 10 and len(r["medusa"]) == 7 and {3, 4} <= set(r["val"]) for r in results)
    assert any(r != results[0] for r in results)               # the seed matters


# ---- the near-duplicate rule -----------------------------------------------------------------------------------

def test_clean():
    assert neardup.clean("Tom’s 12 apples cost $1,250.50 — total?") == "tom s 12 apples cost 1 250 50 total"
    assert neardup.clean("Tom’s 12 apples cost $1,250.50", mask_digits=True) == "tom s 0 apples cost 0 0 0"
    assert neardup.clean("１２ apples") == "12 apples"          # full-width digits (NFKC)


def test_rule_catches_copies_and_rewordings_but_not_unrelated_questions():
    original = load_gsm8k("train")[0]["question"]              # "Natalia sold clips to 48 of her friends in April, ..."
    texts = [original,
             original.replace("48", "62"),
             "In April Natalia sold clips to 48 friends, and in May she sold half that number. "
             "How many clips did she sell in the two months together?",
             "A train travels 60 miles per hour for 3 hours. How far does it go?"]
    tfidf, emb = neardup.cosines(neardup.featurize(texts), neardup.featurize([original]))
    close = neardup.closeness(tfidf, emb)[:, 0]
    assert tfidf[0, 0] == pytest.approx(1, abs=1e-5) and emb[0, 0] == pytest.approx(1, abs=1e-5)
    assert tfidf[1, 0] == pytest.approx(1, abs=1e-5)           # other numbers, same template: the masked variant
    assert close[2] >= 1                                       # a rewording is still a near-duplicate
    assert close[3] < 0.5


# ---- the leak checker (toy world: 12 "train" problems, 2 further train problems standing in for "test") ---------

def test_leakcheck_passes_clean_files_and_fails_on_planted_leaks(tmp_path, monkeypatch):
    problems = load_gsm8k("train")
    toy_test = [dict(p, id=f"gsm8k-test-{k:04d}") for k, p in enumerate(problems[12:14])]
    monkeypatch.setattr(leakcheck, "load_gsm8k", lambda name: problems[:12] if name == "train" else toy_test)
    for name in ("SPLIT_FILE", "REPHRASED_FILE", "REPORT_FILE"):
        monkeypatch.setattr(leakcheck, name, tmp_path / name)
    split = dict(train=[0, 1, 2, 3, 4, 5], medusa=[6, 7], val=[8, 9], excluded=[dict(index=10), dict(index=11)])
    harmless = dict(seed_index=0, subset="train", question="What is two plus two?", gold=4.0)

    def run(split, rephrased):
        leakcheck.SPLIT_FILE.write_text(json.dumps(split))
        leakcheck.REPHRASED_FILE.write_text("".join(json.dumps(r) + "\n" for r in rephrased))
        return leakcheck.main(), json.loads(leakcheck.REPORT_FILE.read_text())

    code, report = run(split, [harmless])
    assert code == 0 and report["ok"] and report["violations"] == 0
    assert {name: group["questions"] for name, group in report["training"].items()} == \
           {"train": 6, "medusa": 2, "rephrased": 1}

    other_numbers = re.sub(r"\d+", "7", problems[8]["question"])          # a val question with its numbers changed
    code, report = run(split, [dict(harmless, question=other_numbers)])
    assert code == 1 and report["violations"] == 1
    assert report["closest_pairs"][0]["held_out"] == "gsm8k-train-0008 (val)"

    code, report = run(split, [dict(harmless, seed_index=8)])            # a rewording of a val problem
    assert code == 1 and report["rephrased_rows_with_wrong_seed"] == 1 and report["violations"] == 0

    code, report = run(dict(split, train=[0, 1, 2, 3, 4, 5, 8]), [])     # a val problem that is also in train
    assert code == 1 and not report["split_is_partition"] and report["violations"] == 1


# ---- MetaMathQA ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("response,value", [
    ("16 * $47 = $752.\n#### 752\nThe answer is: 752", 752.0),
    ("The answer is: -5", -5.0),
    ("x = 3.5\nThe answer is: 3.50\n", 3.5),
    ("The answer is:7 ", 7.0),
    ("The answer is: \\frac{1}{2}", None),                     # not a plain number
    ("The answer is: 12 apples", None),
    ("The answer is: 1,250", None),
    ("#### 18", None),                                         # no marker
    ("The answer is: 5\nOn second thought it is 6.", None),    # the marker must end the solution
])
def test_final_answer(response, value):
    assert metamath.final_answer(response) == value


def test_load_rephrased(split, tmp_path, monkeypatch):
    monkeypatch.setattr(metamath, "OUT_FILE", tmp_path / "rephrased.jsonl")
    a, b = split["train"][0], split["medusa"][0]
    rows = [dict(seed_index=a, subset="train", question="q1", gold=3.0),
            dict(seed_index=b, subset="medusa", question="q2", gold=5.0),
            dict(seed_index=a, subset="train", question="q3", gold=3.0)]
    metamath.OUT_FILE.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert metamath.load_rephrased("train") == {a: [dict(question="q1", gold=3.0), dict(question="q3", gold=3.0)]}
    assert metamath.load_rephrased("medusa") == {b: [dict(question="q2", gold=5.0)]}
    stale = dict(seed_index=split["val"][0], subset="train", question="q", gold=1.0)
    metamath.OUT_FILE.write_text(json.dumps(stale) + "\n")
    with pytest.raises(AssertionError):                        # a rewording of a validation problem is never served
        metamath.load_rephrased("train")


@pytest.mark.skipif(not metamath.OUT_FILE.exists(), reason="rephrased_v1.jsonl has not been built")
def test_rephrased_file_matches_the_split(split):
    train = load_gsm8k("train")
    members = {name: set(split[name]) for name in ("train", "medusa")}
    questions = set()
    with open(metamath.OUT_FILE) as f:
        for line in f:
            r = json.loads(line)
            assert set(r) == {"seed_index", "subset", "question", "gold"}
            assert r["seed_index"] in members[r["subset"]] and r["gold"] == train[r["seed_index"]]["gold"]
            assert r["question"] and r["question"] not in questions
            questions.add(r["question"])
    assert sum(len(v) for name in members for v in metamath.load_rephrased(name).values()) == len(questions)

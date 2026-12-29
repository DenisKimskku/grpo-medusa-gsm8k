"""Accuracy per seed and mean over seeds for several systems, and each system against a reference, problem by problem.

    python scripts/seed_table.py <directory> <reference> <system> [<system> ...]

Reads <directory>/<name>_s<seed>.json (result files of grpo_medusa.eval.run_eval) for every seed that exists for a name.
For a seed that both a system and the reference have: problems gained and lost and the paired difference; over all
shared seeds: the mean difference with a 95% bootstrap interval over problems (the per-problem mean over seeds is
resampled, so problems, not seeds, are the unit).
"""
import glob
import json
import os
import random
import re
import sys


def runs_of(directory, name):
    out = {}
    for path in glob.glob(os.path.join(directory, f"{name}_s*.json")):
        m = re.fullmatch(re.escape(name) + r"_s(\d+)\.json", os.path.basename(path))
        if m:
            with open(path) as f:
                run = json.load(f)
            out[int(m.group(1))] = {row["id"]: bool(row["correct"]) for row in run["results"]}, run["summary"], run["meta"]
    return dict(sorted(out.items()))


def main():
    directory, reference, systems = sys.argv[1], sys.argv[2], sys.argv[3:]
    ref = runs_of(directory, reference)
    assert ref, f"no run of {reference} in {directory}"
    for name in [reference] + systems:
        runs = runs_of(directory, name)
        if not runs:
            print(f"{name}: no run"); continue
        acc = {seed: summary["accuracy"] for seed, (_, summary, _) in runs.items()}
        some = next(iter(runs.values()))
        print(f"{name}: n = {some[1]['n']}, {some[2]['dtype']}, cap {some[2]['max_new_tokens']}   " +
              "  ".join(f"s{seed} {100 * a:.2f}" for seed, a in acc.items()) +
              f"   mean {100 * sum(acc.values()) / len(acc):.2f}" +
              f"   tokens {sum(s['mean_tokens'] for _, s, _ in runs.values()) / len(runs):.0f}" +
              f"   finished {100 * sum(s['finished_rate'] for _, s, _ in runs.values()) / len(runs):.1f}")
        shared = [seed for seed in runs if seed in ref]
        if name == reference or not shared:
            continue
        ids = sorted(ref[shared[0]][0])
        assert all(sorted(runs[seed][0]) == ids and sorted(ref[seed][0]) == ids for seed in shared), "different problems"
        for seed in shared:
            gained = sum(runs[seed][0][i] and not ref[seed][0][i] for i in ids)
            lost = sum(ref[seed][0][i] and not runs[seed][0][i] for i in ids)
            print(f"    s{seed}: {gained} gained, {lost} lost, difference {100 * (gained - lost) / len(ids):+.2f}")
        diff = [sum(runs[seed][0][i] - ref[seed][0][i] for seed in shared) / len(shared) for i in ids]
        rng = random.Random(0)
        means = sorted(sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(5000))
        print(f"    mean over seeds {shared}: {100 * sum(diff) / len(diff):+.2f}   95% interval "
              f"[{100 * means[124]:+.2f}, {100 * means[4874]:+.2f}]")


if __name__ == "__main__":
    main()

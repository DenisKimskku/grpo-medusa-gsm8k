"""Paired comparison of two result files that contain the same problems.

    python -m grpo_medusa.eval.compare $ARTIFACTS_DIR/runs/val/base_main.json $ARTIFACTS_DIR/runs/val/grpo_main.json

Prints both accuracies, the difference B - A with a 95% confidence interval and the 2x2 agreement table.
"""
import argparse

import numpy as np

from grpo_medusa.common.results import read_results


def paired_bootstrap_ci(a, b, n_boot=10000, seed=0):
    """95% confidence interval of accuracy(B) - accuracy(A).

    a, b: boolean arrays, correctness of the two systems on the same problems. The problems are resampled with
    replacement n_boot times and both systems are scored on the same resample ("paired"): the difficulty of the
    drawn problems cancels, only problems on which the systems disagree move the difference. The interval is the
    2.5th to 97.5th percentile of the resampled differences."""
    rng = np.random.default_rng(seed)
    diff = b.astype(float) - a.astype(float)         # per problem: +1 only B right, -1 only A right, 0 agreement
    n = len(diff)
    means = [diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)]
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="result file of system A")
    ap.add_argument("b", help="result file of system B")
    args = ap.parse_args()
    rows_a, rows_b = read_results(args.a)["results"], read_results(args.b)["results"]
    by_id = {r["id"]: r["correct"] for r in rows_b}
    assert len(by_id) == len(rows_b) == len(rows_a) and all(r["id"] in by_id for r in rows_a), \
        "the two files must contain the same problems"
    a = np.array([r["correct"] for r in rows_a])
    b = np.array([by_id[r["id"]] for r in rows_a])
    n = len(a)
    low, high = paired_bootstrap_ci(a, b)
    print(f"A  {args.a}\n   accuracy {a.mean():.4f}  ({a.sum()}/{n})")
    print(f"B  {args.b}\n   accuracy {b.mean():.4f}  ({b.sum()}/{n})")
    print(f"B - A  {b.mean() - a.mean():+.4f}   95% CI [{low:+.4f}, {high:+.4f}]   (paired bootstrap, 10000 resamples)")
    print(f"both right {(a & b).sum()} | only A right {(a & ~b).sum()} | only B right {(~a & b).sum()} "
          f"| both wrong {(~a & ~b).sum()}")


if __name__ == "__main__":
    main()

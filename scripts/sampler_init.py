"""Problem-sampler start values for a GRPO run from the rollouts of an earlier run (recipe B started from those of
recipe A). For every training problem seen in the earlier rollouts: [visits, solved], scaled down to at most 16
rollouts' worth of evidence, because the new policy differs from the old one.

    python scripts/sampler_init.py <run directory with rollouts/iter_*.jsonl.gz> <out.json>
"""
import collections
import glob
import gzip
import json
import os
import sys

run, out_path = sys.argv[1], sys.argv[2]
seen, solved = collections.Counter(), collections.Counter()
for path in sorted(glob.glob(os.path.join(run, "rollouts", "iter_*.jsonl.gz"))):
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            seen[r["problem"]] += 1
            solved[r["problem"]] += r["reward"] > 0
out = {}
for k, n in seen.items():
    s = min(1.0, 16 / n)
    out[str(k)] = [round(n * s, 3), round(solved[k] * s, 3)]
with open(out_path, "w") as f:
    json.dump(out, f)
print(f"{len(out)} problems with history -> {out_path}")

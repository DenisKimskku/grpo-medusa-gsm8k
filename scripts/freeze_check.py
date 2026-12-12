"""Freeze rule of Stage 1 (stated to the user on 2026-12-11 before the extra seeds existed): the checkpoint with the
highest mean validation accuracy over seeds under the `sampled` protocol line wins; within 0.5 points the earlier
checkpoint wins. Usage: python scripts/freeze_check.py <directory of runs> <candidate> <other candidate> ... -> exit 0 and a JSON
record on stdout if the FIRST candidate wins against every other one, else exit 1."""
import glob
import json
import os
import re
import sys
import time

directory, names = sys.argv[1], sys.argv[2:]
table = {}
for name in ["base"] + names:
    runs = {}
    for path in sorted(glob.glob(os.path.join(directory, f"{name}_s*.json"))):
        seed = int(re.fullmatch(re.escape(name) + r"_s(\d+)\.json", os.path.basename(path)).group(1))
        with open(path) as f:
            runs[seed] = json.load(f)["summary"]["accuracy"]
    table[name] = dict(accuracy_by_seed=runs, mean=sum(runs.values()) / len(runs))
first = table[names[0]]
iteration = lambda name: int(name.rsplit("_it", 1)[1])
wins = len(first["accuracy_by_seed"]) >= 3 and all(
    first["mean"] > table[other]["mean"] + (0.005 if iteration(other) < iteration(names[0]) else -0.005)
    for other in names[1:])
print(json.dumps(dict(decided=time.strftime("%Y-%m-%d %H:%M:%S"), frozen=names[0] if wins else None, rule=__doc__.split("Usage")[0].strip(),
                      validation=table), indent=1))
sys.exit(0 if wins else 1)

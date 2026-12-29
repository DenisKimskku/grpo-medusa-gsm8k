"""Stage 2 policy choice (rule agreed with the user on 2026-12-11, before the final sweep existed): among chain
policies (one candidate per depth) of the validation sweep, the highest rho such that S_calls >= 1.10 and each
required head (depths 1 and 2) proposes in at least 1% of the rounds. Ties: higher S_calls, then fewer heads.
Usage: python scripts/select_policy.py <sweep.json> <policy.yaml to write>   (prints the decision as JSON)"""
import json
import sys
import time

import yaml

sweep, out = sys.argv[1], sys.argv[2]
rows = json.load(open(sweep))["rows"]
chain = [r for r in rows if all(c == 1 for c in r["policy"]["c_max"][:r["policy"]["max_depth"]])]
ok = [r for r in chain if r["S_calls"] >= 1.10 and len(r["fraction_using_depth"]) >= 2
      and min(r["fraction_using_depth"][:2]) >= 0.01]
assert ok, "no chain policy meets the rule"
best = max(ok, key=lambda r: (r["rho"], r["S_calls"], -r["policy"]["max_depth"]))
policy = {k: best["policy"][k] for k in ("max_depth", "c_max", "min_accept")}
for k in ("c_max", "min_accept"):
    policy[k] = policy[k][:policy["max_depth"]]
with open(out, "w") as f:
    f.write("# Chosen on validation by scripts/select_policy.py (rule: " + __doc__.split("Usage")[0].split(":", 1)[1].strip().replace("\n", " ")
            + ")\n# sweep: " + sweep + "\n")
    yaml.safe_dump(policy, f, default_flow_style=None, sort_keys=False)
print(json.dumps(dict(decided=time.strftime("%Y-%m-%d %H:%M:%S"), policy=policy, rho=best["rho"], S_calls=best["S_calls"],
                      fraction_using_depth=best["fraction_using_depth"], rho_fixed_depth=best["rho_fixed_depth"],
                      candidates=[dict(policy=r["policy"], rho=r["rho"], S_calls=r["S_calls"],
                                       uses=r["fraction_using_depth"]) for r in sorted(chain, key=lambda r: -r["rho"])]),
                 indent=1))

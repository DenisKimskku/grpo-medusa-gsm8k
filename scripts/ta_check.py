#!/usr/bin/env python
"""Independent audit of the submission, as a TA who has only the two zips would check it:

    python scripts/ta_check.py --submit <ID-project2-submit.zip> --ckpt <ID-project2-ckpt.zip> [--work <dir>] [--quick]

Unzips both into a fresh work directory (default $P2_ARTIFACTS/scratch/ta_check/<time>; the unzipped checkpoint is
deleted at the end); imports and runs only the unzipped code. One PASS / WARN / FAIL line per check; exit 1 on a FAIL.
  layout    names and nesting of both zips (slides 14-15); the code holds README, requirements, split indices,
            configs, both stages, evaluation and tests
  commands  every `python -m p2.<module>` command of the code README and the ckpt README: `--help` runs and lists every
            flag the README uses (a module without an argument parser would run, so it is only imported)
  tests     `python -m pytest -q` in the unzipped code (--quick: tests/test_answer.py, tests/test_medusa_metrics.py),
            with P2_ARTIFACTS = <unzipped code>/artifacts: its data/ folder is used, nothing else is written to
  outputs   required fields; the 1,319 test ids once; gold = official answer; correct = (answer == gold); answer =
            parser(response); accuracy and mean tokens recomputed; stage2 rho, N_Medusa, T_Medusa, T_AR (from
            stage1.json), N_AR, S_calls recomputed from per-problem fields; rho_j consistent with rho; one protocol;
            stage1 and stage2 from the same weights; success gates of both stages. Sampled protocol: every run of a
            file (the first seed at its top level, the others under "other_seeds") gets the same checks; seeds,
            accuracy per seed and mean accuracy recomputed; the Stage 1 gate compares mean accuracies
  report    4-8 pages; report/report.tex declares 11pt; dominant font size of the PDF; \\todo markers left
  ckpt      README names base model and revision; SHA-256 of every file; grpo/model loads (CPU, float32), fingerprint
            = README = stage1/stage2 meta; heads load on it, trained on it (train_metrics.json), = heads of stage2.json;
            policy = policy of stage2.json; original model = baseline.json's fingerprint; base + adapter = grpo/model
            (every tensor, <= 1e-6); 2 validation problems x 24 tokens: AR decoding under the rule of stage1.json
            (greedy: transformers generate; sampled: a plain loop over full forward passes) = speculative decoding
--allow-partial (stand-in tests): what only final files pass (all test ids, Stage 1 gain, trained weights) WARNs.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time, zipfile, zlib  # noqa: E401
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

TEST_IDS = {f"gsm8k-test-{i:04d}" for i in range(1319)}
FILES = ("baseline", "stage1", "stage2")
RESULTS = []                                            # (status, check, detail)


def check(name, ok, detail="", soft=False):
    """One line of the table: PASS if ok, else WARN if soft, else FAIL."""
    RESULTS.append(("PASS" if ok else "WARN" if soft else "FAIL", name, str(detail)[:200]))


def run(cmd, cwd):
    return subprocess.run([str(x) for x in cmd], cwd=cwd, capture_output=True, text=True)


def unzip(path, dest):
    with zipfile.ZipFile(path) as z:
        z.extractall(dest)
        return sorted(z.namelist())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def pdf_facts(path):
    """(pages, dominant font size in bp). Streams are inflated, as PDF >= 1.5 keeps page objects in compressed object
    streams. Font size: every Tf operator weighted by the bytes up to the next one."""
    data, streams = Path(path).read_bytes(), []
    for m in re.finditer(rb"stream\r?\n", data):
        try:
            streams.append(zlib.decompressobj().decompress(data[m.end():data.find(b"endstream", m.end())]))
        except zlib.error:
            pass
    try:
        import pypdf
        pages = len(pypdf.PdfReader(path).pages)
    except ImportError:
        pages = len(re.findall(rb"/Type\s*/Page(?![A-Za-z])", b"\n".join([data] + streams)))
    weight = Counter()
    for s in streams:
        marks = [(m.start(), float(m.group(1))) for m in re.finditer(rb"/[^\s/\[\]<>()]+\s+(\d+\.?\d*)\s+Tf\b", s)]
        for (a, size), (b, _) in zip(marks, marks[1:] + [(len(s), 0)]):
            weight[round(size, 2)] += b - a
    return pages, weight.most_common(1)[0][0] if weight else None


def layout(c):
    m = re.fullmatch(r"(\w+)-project2-submit\.zip", c.submit.name)
    c.id = m.group(1) if m else "?"
    check("file names <ID>-project2-submit.zip, <ID>-project2-ckpt.zip",
          m and c.ckpt.name == f"{c.id}-project2-ckpt.zip", f"{c.submit.name}, {c.ckpt.name}")
    names = unzip(c.submit, c.work / "submit")
    check("submit zip = code zip, report PDF, outputs zip (top level)",
          names == sorted(f"{c.id}-project2-{s}" for s in ("code.zip", "outputs.zip", "report.pdf")), names)
    names = unzip(c.work / "submit" / f"{c.id}-project2-outputs.zip", c.work / "outputs")
    check("outputs zip = baseline.json, stage1.json, stage2.json", names == [f"{k}.json" for k in FILES], names)
    c.res = {k: json.loads(p.read_text()) for k in FILES if (p := c.work / "outputs" / f"{k}.json").is_file()}
    unzip(c.work / "submit" / f"{c.id}-project2-code.zip", c.code)
    parts = ["README.md", "requirements.txt", "splits/split_v1.json", "configs/eval_protocol.yaml", "tests",
             "p2/grpo/trainer.py", "p2/grpo/export.py", "p2/medusa/train.py", "p2/medusa/decode.py",
             "p2/eval/run_eval.py"]
    missing = [p for p in parts if not (c.code / p).exists()]
    check("code: README, requirements, split, configs, both stages, eval, tests", not missing, missing or "present")
    check("code: training data artifacts/data/rephrased_v1.jsonl",
          (c.code / "artifacts/data/rephrased_v1.jsonl").is_file(), "", True)
    names = unzip(c.ckpt, c.ckptdir)
    top = sorted({n.split("/")[0] for n in names})
    lacking = [n for n in ("grpo/model/config.json", "grpo/adapter/adapter.safetensors", "medusa/heads.safetensors",
                           "grpo/adapter/adapter_config.json", "medusa/config.json", "medusa/train_metrics.json")
               if n not in names] + [p for p in (r"grpo/model/[^/]+\.safetensors", r"medusa/[^/]+\.ya?ml")
                                     if not any(re.fullmatch(p, n) for n in names)]
    check("ckpt zip = grpo/ (model, adapter), medusa/ (heads, metrics, policy), README.md",
          top == ["README.md", "grpo", "medusa"] and not lacking, f"{top}" + f"; missing {lacking}" * bool(lacking))


def readme_commands(text):
    """{module: flags} of every `python -m p2.<module> ...` command; backslash-continued lines are joined."""
    found = {}
    for m in re.finditer(r"python -m (p2(?:\.\w+)+)([^`#\n;&|]*)", re.sub(r"\\\n\s*", " ", text)):
        found.setdefault(m.group(1), set()).update(re.findall(r"(?<![\w-])--[A-Za-z][\w-]*", m.group(2)))
    return found


def commands(c):
    found = readme_commands((c.code / "README.md").read_text())
    for module, flags in readme_commands((c.ckptdir / "README.md").read_text()).items():
        found.setdefault(module, set()).update(flags)
    check("README commands (code README + ckpt README)", found, f"{len(found)} modules")
    for module, flags in sorted(found.items()):
        src = c.code / (module.replace(".", "/") + ".py")
        if not src.is_file():
            check(f"python -m {module}", False, "no such module in the code")
        elif "ArgumentParser" not in src.read_text():            # `--help` would run it: import only
            r = run([sys.executable, "-c", f"import {module}"], c.code)
            check(f"python -m {module} (no arguments)", r.returncode == 0 and not flags,
                  f"imports {'fine' if r.returncode == 0 else 'NOT: ' + r.stderr[-150:]}; README flags {sorted(flags)}")
        else:
            r = run([sys.executable, "-m", module, "--help"], c.code)
            unknown = [f for f in sorted(flags) if not re.search(rf"(?<![\w-]){re.escape(f)}(?![\w-])", r.stdout)]
            check(f"python -m {module} --help", r.returncode == 0 and not unknown,
                  (f"NOT in --help: {unknown}" if unknown else f"knows {' '.join(sorted(flags)) or 'no flags'}")
                  + ("" if r.returncode == 0 else f"; exit {r.returncode}: {r.stderr[-150:]}"))


def tests(c):
    files = ["tests/test_answer.py", "tests/test_medusa_metrics.py"] if c.quick else []
    r = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *files], c.code)
    (c.work / "pytest.log").write_text(r.stdout + r.stderr)
    last = ([line for line in r.stdout.splitlines() if line.strip()] or ["no output"])[-1]
    check("unit tests: pytest" + " (quick)" * c.quick, r.returncode == 0, f"{last} (log {c.work / 'pytest.log'})")


def run_seed(run):
    """Seed of a result run, from its `decoding` entry (None: greedy, or no such entry)."""
    m = re.fullmatch(r"sample T=\S+ top_k=\d+ top_p=\S+ seed=(\d+)", str(run.get("meta", {}).get("decoding")))
    return int(m.group(1)) if m else None


def outputs(c):
    from p2.common.answer import extract_answer, format_number
    from p2.common.data import load_gsm8k
    # One run per file, or one run per seed under a sampled protocol: the first at the top level, the others under
    # "other_seeds". Every run is checked in the same way.
    runs = {k: [d] + list(d.get("other_seeds", [])) for k, d in c.res.items()}
    label = {id(r): k + (f" seed {run_seed(r)}" if len(rs) > 1 else "") for k, rs in runs.items() for r in rs}
    accuracy = {}
    for k, rs in runs.items():
        for d in rs:
            name, rows, s = label[id(d)], d["results"], d["summary"]
            ids = [r.get("id") for r in rows]
            check(f"{name}: rows have id, answer, correct, n_tokens",
                  rows and all({"id", "answer", "correct", "n_tokens"} <= set(r) for r in rows), f"{len(rows)} rows")
            unique = len(ids) == len(set(ids))
            full = unique and set(ids) == TEST_IDS
            check(f"{name}: the 1,319 test problems, each once", full, "complete" if full else
                  f"PARTIAL: {len(set(ids))} ids, {len(ids)} rows, e.g. {ids[0]}", c.allow_partial and unique)
            bad = Counter()
            for r in rows:
                m = re.fullmatch(r"gsm8k-(train|test)-(\d{4})", str(r.get("id")))
                gold = format_number(load_gsm8k(m.group(1))[int(m.group(2))]["gold"]) if m else None
                hit = r["answer"] is not None and gold is not None and abs(float(r["answer"]) - float(gold)) < 1e-4
                bad["id"] += m is None
                bad["gold"] += r.get("gold", gold) != gold
                bad["correct"] += hit != r["correct"]
                bad["answer"] += "response" in r and format_number(extract_answer(r["response"]).value) != r["answer"]
            check(f"{name}: gold = GSM8K, correct = (answer == gold), answer = parse(response)", not +bad,
                  dict(+bad) or "ok")
            acc, mean = sum(r["correct"] for r in rows) / len(rows), sum(r["n_tokens"] for r in rows) / len(rows)
            accuracy[id(d)] = acc
            check(f"{name}: accuracy and mean tokens recomputed = summary", s.get("n") == len(rows) and abs(
                acc - s["accuracy"]) < 1e-9 and abs(mean - s["mean_tokens"]) < 1e-6,
                f"{100 * acc:.2f}%, {mean:.1f} tokens")
        if len(rs) > 1:
            s, seeds, accs = rs[0]["summary"], [run_seed(d) for d in rs], [accuracy[id(d)] for d in rs]
            check(f"{k}: seeds, accuracy of every seed and their mean recomputed = summary",
                  s.get("seeds") == seeds and len(set(seeds)) == len(seeds) and None not in seeds and len(
                      s.get("accuracy_by_seed", [])) == len(accs) and all(abs(x - y) < 1e-9 for x, y in zip(
                          s["accuracy_by_seed"], accs)) and abs(s.get("mean_accuracy", -1) - sum(accs) / len(accs)) < 1e-9,
                  f"seeds {seeds}: {[round(100 * x, 2) for x in accs]}, mean {100 * sum(accs) / len(accs):.2f}%")
    if set(FILES) - set(runs):
        return
    mean_acc = {k: sum(accuracy[id(d)] for d in rs) / len(rs) for k, rs in runs.items()}
    rule_of = {k: [d["meta"].get("decoding") for d in rs] for k, rs in runs.items()}
    stage1_of = {d["meta"].get("decoding"): d for d in runs["stage1"]}
    for d2 in runs["stage2"]:
        name, d1 = label[id(d2)], stage1_of.get(d2["meta"].get("decoding"))
        check(f"{name}: stage1 holds the AR run of the same decoding rule", d1 is not None, d2["meta"].get("decoding"))
        if d1 is None:
            continue
        S = defaultdict(lambda: float("nan"), d2["summary"])            # a missing field fails its checks below
        rows2, ar = d2["results"], {r["id"]: r for r in d1["results"]}
        lacking = [f for f in ("rho", "rho_j", "S_calls", "N_AR", "T_AR", "N_Medusa", "T_Medusa") if f not in S]
        check(f"{name} summary has rho, rho_j, S_calls, N_AR, T_AR, N_Medusa, T_Medusa", not lacking,
              lacking or "present")
        K, G = sum(r["accepted"] for r in rows2), sum(r["proposed"] for r in rows2)
        check(f"{name}: rho = sum accepted / sum proposed (per problem)", G and abs(K / G - S["rho"]) < 1e-9,
              f"{K} / {G} = {K / max(G, 1):.6f}, summary {S['rho']:.6f}")
        used, rho_j = S.get("rounds_using_depth") or [], S.get("rho_j") or []
        check(f"{name}: rho_j consistent with rho (sum_j rho_j n_j = sum K)", used and sum(used) == G and abs(
            sum(p * n for p, n in zip(rho_j, used)) - K) < 0.5, f"rho_j {[round(x, 4) for x in rho_j]}, n_j {used}")
        n_med, t_med = sum(r["target_calls"] for r in rows2), sum(r["n_tokens"] for r in rows2)
        t_ar = sum(ar[r["id"]]["n_tokens"] for r in rows2 if r["id"] in ar)
        s_calls = (t_ar / t_ar) / (n_med / t_med)       # N_AR = T_AR: AR decoding makes one target call per token
        check(f"{name}: N_Medusa, T_Medusa, T_AR (stage1), N_AR, S_calls recomputed", all(
            r["id"] in ar for r in rows2) and (S["N_Medusa"], S["T_Medusa"], S["T_AR"], S["N_AR"]) == (
            n_med, t_med, t_ar, t_ar) and abs(s_calls - S["S_calls"]) < 1e-9,
            f"({t_ar}/{t_ar}) / ({n_med}/{t_med}) = {s_calls:.4f}, summary {S['S_calls']:.4f}")
        same = sum(r.get("tokens") is not None and r.get("tokens") == ar.get(r["id"], {}).get("tokens") for r in rows2)
        check(f"{name} tokens = stage1 tokens (lossless decoding)", same == len(rows2), f"{same} of {len(rows2)}", True)
        acc1 = sum(ar[r["id"]]["correct"] for r in rows2 if r["id"] in ar) / len(rows2)    # on the stage2 problems
        drop = round(100 * (acc1 - accuracy[id(d2)]), 6)
        check(f"gate Stage 2 ({name}): S_calls > 1, accuracy drop <= 3 points", S["S_calls"] > 1 and drop <= 3,
              f"S_calls {S['S_calls']:.3f}, accuracy {100 * acc1:.2f} -> {100 * accuracy[id(d2)]:.2f}")
        check(f"gate Stage 2 ({name}): heads 1 and 2 both take part", len(used) >= 2 and used[0] > 0 and used[1] > 0,
              f"n_j {used}")
    metas = [d["meta"] for rs in runs.values() for d in rs]
    differ = [key for key in ("thinking", "max_new_tokens", "dtype", "protocol", "prompt_suffix") if len(
        {json.dumps(m[key]) for m in metas if key in m}) != 1 or key != "prompt_suffix" and any(
        key not in m for m in metas)]                        # p2.medusa.decode does not record the prompt suffix
    first = runs["stage1"][0]["meta"]
    check("one protocol: thinking, max_new_tokens, dtype, prompt", not differ,
          f"differ: {differ}" if differ else {k: first[k] for k in ("thinking", "max_new_tokens", "dtype")})
    kinds = {re.sub(r" seed=\d+$", "", str(text)) for texts in rule_of.values() for text in texts}
    check("one decoding rule; baseline and stage1 run by run (same seeds), stage2 on the first of them",
          len(kinds) == 1 and None not in rule_of["stage1"] and rule_of["baseline"] == rule_of["stage1"] and len(set(
              rule_of["stage1"])) == len(rule_of["stage1"]) and rule_of["stage2"] == rule_of["stage1"][:len(
                  rule_of["stage2"])], f"{sorted(kinds)}; seeds " + str({k: [run_seed(d) for d in rs]
                                                                         for k, rs in runs.items()}))
    fp = {k: sorted({str(d["meta"].get("model_fingerprint")) for d in rs}) for k, rs in runs.items()}
    check("stage1 and stage2 from the same weights (model_fingerprint)", len(fp["stage1"]) == 1 and fp["stage1"] == fp[
        "stage2"] and fp["stage1"] != ["None"] and len(fp["baseline"]) == 1, {k: [x[:12] for x in v] for k, v in fp.items()})
    check("stage1 weights differ from the original model's", fp["stage1"] != fp["baseline"], "", c.allow_partial)
    check("gate Stage 1: accuracy above the original model" + " (mean over seeds)" * (len(runs["stage1"]) > 1),
          mean_acc["stage1"] > mean_acc["baseline"],
          f"{100 * mean_acc['baseline']:.2f} -> {100 * mean_acc['stage1']:.2f}", c.allow_partial)


def report(c):
    pages, size = pdf_facts(c.work / "submit" / f"{c.id}-project2-report.pdf")
    check("report: 4-8 pages", 4 <= pages <= 8, f"{pages} pages")
    tex = (c.code / "report/report.tex").read_text() if (c.code / "report/report.tex").is_file() else ""
    m = re.search(r"\\documentclass\s*\[([^\]]*)\]", tex)
    check("report: report/report.tex declares 11pt", m and "11pt" in [o.strip() for o in m.group(1).split(",")],
          m.group(0) if m else "no report/report.tex with class options")
    check("report: dominant font size of the PDF = 11pt (10.9 bp)", size and 10.5 <= size <= 11.5, f"{size} bp", True)
    todo = tex.count("\\todo{") + tex.count("\\figtodo{")
    check("report: no \\todo / \\figtodo markers left in report.tex", todo == 0, f"{todo} markers", True)


def reference_ar(model, x, max_new, sp, rule):
    """AR decoding of prompt x [1, T] without the project's decoders. Greedy: transformers generate. Sampled: token t
    is the rule's pick from a full forward pass over the text so far (no cache)."""
    import torch
    if rule.greedy:
        return model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, do_sample=False,
                              pad_token_id=sp.pad_id)[0, x.shape[1]:].tolist()
    prompt, out, u = x[0].tolist(), [], rule.uniforms(x[0].tolist(), max_new)
    while len(out) < max_new and (not out or out[-1] not in sp.stop_ids):
        with torch.no_grad():
            logits = model(torch.tensor([prompt + out])).logits[0, -1]
        out.append(rule.pick(logits[None], u[len(out)][None]).item())
    return out


def checkpoint(c):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from p2.common.constants import BASE_MODEL, BASE_REVISION
    from p2.common.data import get_problems
    from p2.common.modelio import weights_fingerprint
    from p2.common.prompt import encode_prompt, special_ids
    from p2.common.rule import DecodingRule
    from p2.medusa.decode import speculative_decode
    from p2.medusa.heads import load_heads
    from p2.medusa.policy import load_policy
    d, meta = c.ckptdir, {k: c.res.get(k, {}).get("meta", {}) for k in FILES}
    readme = (d / "README.md").read_text()
    check("ckpt README: base model and revision (= code, baseline.json)", BASE_MODEL in readme and BASE_REVISION in
          readme and meta["baseline"].get("base_revision") == BASE_REVISION, f"{BASE_MODEL} {BASE_REVISION}")
    listed = {path: h for h, path in re.findall(r"^([0-9a-f]{64}) [ *](\S+)$", readme, re.M)}
    files = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and p != d / "README.md")
    bad = [f for f in files if listed.get(f) != sha256(d / f)] + sorted(set(listed) - set(files))
    check("ckpt README: SHA-256 of every file", files and not bad, f"{len(files)} files" + f"; wrong {bad}" * bool(bad))
    model = AutoModelForCausalLM.from_pretrained(str(d / "grpo/model"), dtype=torch.float32).eval()
    fp = weights_fingerprint(model)
    recorded = [meta[k].get("model_fingerprint") for k in ("stage1", "stage2")]
    check("grpo/model loads (CPU, fp32); fingerprint = README = stage1/2", fp in readme and recorded == [fp, fp],
          f"{fp[:16]}{' (not in README)' * (fp not in readme)}; stage1/2 meta: {[str(r)[:12] for r in recorded]}")
    with open(d / "medusa/train_metrics.json") as f:
        trained_on = sorted({x["fingerprint"] for x in json.load(f)["caches"]})
    heads = load_heads(str(d / "medusa"), model).eval()
    check("heads load; train_metrics.json backbone = grpo/model", trained_on == [fp],
          f"heads trained on {[t[:12] for t in trained_on]}, grpo/model is {fp[:12]}")
    hfp = weights_fingerprint(heads)
    check("heads = heads of stage2.json (fingerprint, config)", hfp == meta["stage2"].get("heads_fingerprint") and
          heads.config == meta["stage2"].get("heads_config"), f"{hfp[:12]}, {heads.config}")
    policy_file = sorted(d.glob("medusa/*.y*ml"))[0]
    cfg = load_policy(str(policy_file))
    check(f"medusa/{policy_file.name} = policy of stage2.json", json.loads(json.dumps(asdict(cfg))) == meta[
        "stage2"].get("policy"), f"depth {cfg.max_depth} of {heads.n_heads}, c_max {cfg.c_max}, gate {cfg.min_accept}")
    tok = AutoTokenizer.from_pretrained(str(d / "grpo/model"))
    sp, same, calls, n = special_ids(tok), 0, 0, 0
    rule = DecodingRule.parse(meta["stage1"].get("decoding", "greedy"))
    for p in get_problems("val", 2):
        x = torch.tensor([encode_prompt(tok, p["question"], bool(meta["stage1"].get("thinking", True)))])
        ar = reference_ar(model, x, 24, sp, rule)
        spec, _, k = speculative_decode(model, heads, x[0].tolist(), 24, cfg, sp.stop_ids, rule)
        same, calls, n = same + (ar == spec), calls + k, n + len(spec)
    check(f"smoke, 2 val problems x 24 tokens ({rule.describe()}): AR = speculative", same == 2,
          f"{same}/2 identical; speculative: {n} tokens in {calls} target calls")
    del model, heads
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=torch.float32)
    bfp = weights_fingerprint(base)
    check("original model (HF, base revision) = baseline.json fingerprint", bfp == meta["baseline"].get(
        "model_fingerprint"), bfp[:16])
    acfg = json.loads((d / "grpo/adapter/adapter_config.json").read_text())
    lora, weights = load_file(str(d / "grpo/adapter/adapter.safetensors")), base.state_dict()
    scale, worst, merged = acfg.get("scale", acfg["lora_alpha"] / acfg["lora_r"]), 0.0, 0
    for st in sorted((d / "grpo/model").glob("*.safetensors")):
        with safe_open(str(st), "pt") as f:
            for name in f.keys():
                w, module = weights[name], name[:-len("weight")]
                if module + "lora_A" in lora:
                    w, merged = w + (scale * lora[module + "lora_B"]) @ lora[module + "lora_A"], merged + 1
                worst = max(worst, (w - f.get_tensor(name)).abs().max().item())
    check("adapter: W_base + scale * B @ A = grpo/model, every tensor", worst <= 1e-6 and 2 * merged == len(lora),
          f"{merged} LoRA modules, scale {scale}, max |difference| {worst:.1e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submit", required=True, help="<ID>-project2-submit.zip")
    ap.add_argument("--ckpt", required=True, help="<ID>-project2-ckpt.zip")
    ap.add_argument("--work", help="fresh work directory (default $P2_ARTIFACTS/scratch/ta_check/<time>)")
    ap.add_argument("--quick", action="store_true", help="run two unit-test files instead of all")
    ap.add_argument("--allow-partial", action="store_true", help="stand-in tests: final-only checks WARN, not FAIL")
    args = ap.parse_args()
    root = Path(os.environ.get("P2_ARTIFACTS", "/data/huggingface/llm-proj-class-2"), "scratch", "ta_check")
    work = Path(args.work or root / time.strftime("%Y%m%d-%H%M%S")).resolve()
    if work.exists() and any(work.iterdir()):
        sys.exit(f"{work} is not empty: the audit needs a fresh work directory")
    work.mkdir(parents=True, exist_ok=True)
    c = SimpleNamespace(submit=Path(args.submit).resolve(), ckpt=Path(args.ckpt).resolve(), work=work, id="?",
                        code=work / "code", ckptdir=work / "ckpt", quick=args.quick, allow_partial=args.allow_partial,
                        res={})
    os.environ.update(P2_ARTIFACTS=str(c.code / "artifacts"), CUDA_VISIBLE_DEVICES="")    # not the real artifacts
    sys.path.insert(0, str(c.code))                                         # import the submitted code only
    t0 = time.time()
    for section in (layout, commands, tests, outputs, report, checkpoint):
        try:
            section(c)
        except Exception as error:                                          # the section's remaining checks fail
            check(f"{section.__name__}: could not finish", False, f"{type(error).__name__}: {error}")
    shutil.rmtree(c.ckptdir, ignore_errors=True)
    print(f"\nTA check of {c.submit.name} + {c.ckpt.name}  ({time.time() - t0:.0f} s, work directory {work})")
    width = max(len(name) for _, name, _ in RESULTS)
    for i, (status, name, detail) in enumerate(RESULTS, 1):
        print(f"{i:>2} {status:<4}  {name:<{width}}  {detail}")
    counts = Counter(status for status, _, _ in RESULTS)
    print(f"RESULT: {counts['PASS']} PASS, {counts['WARN']} WARN, {counts['FAIL']} FAIL")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()

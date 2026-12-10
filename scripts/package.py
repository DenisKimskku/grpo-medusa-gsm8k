#!/usr/bin/env python
"""Builds the submission files of project 2 from finished artifacts. Run from the repository root:

    python scripts/package.py --id <student id> --baseline <json> --stage1 <json> --stage2 <json> \
        --grpo-model <merged model dir> --grpo-checkpoint <trainer checkpoint .pt> --heads <heads dir> \
        --policy <policy yaml> --report <pdf> --out <dir> [--calibrator <json>]

All checks run before anything is written. Into --out (ID = --id):
  ID-project2-code.zip     `git archive` of the committed HEAD (refused while tracked files have uncommitted
                           changes; the commit id is printed) + artifacts/data/rephrased_v1.jsonl and its summary from
                           $P2_ARTIFACTS/data (training data, found at the default P2_ARTIFACTS=./artifacts) + the
                           files given with --logs under logs/ (training logs, per-round Medusa log).
  ID-project2-outputs.zip  baseline.json, stage1.json, stage2.json: the given result files, renamed, after checks (rows
                           with id / answer / correct / n_tokens, the 1,319 test problems once, Stage 2 metrics, one
                           protocol, stage1 and stage2 from the weights of --grpo-model, heads and policy of stage2).
                           Sampled protocol: give one result file per seed to --baseline / --stage1 (and to --stage2
                           for the seeds decoded with the heads), in the same seed order. Each json then holds the
                           first seed's run as usual (meta, summary, results), the other runs under "other_seeds",
                           and in its summary "seeds", "accuracy_by_seed" and "mean_accuracy".
  ID-project2-report.pdf   copy of --report (4-8 pages; report/report.tex must declare 11pt).
  ID-project2-submit.zip   the three files above at its top level, for iCampus.
  ID-project2-ckpt.zip     for Google Drive: grpo/model/ (the merged float32 model directory), grpo/adapter/ (LoRA
                           factors + config from the trainer checkpoint, no optimizer state), medusa/ (heads, their
                           config.json and train_metrics.json, policy.yaml [, calibrator.json]), README.md (loading
                           instructions, base revision, versions, fingerprints, code commit, SHA-256 of every file).
Several --grpo-checkpoint files = --grpo-model is their average (p2.grpo.export): the adapter then holds the
concatenated factors (rank n*r) with scale alpha / (r*n), i.e. the same mean update.
--allow-partial (stand-in tests only): checks only the final files can pass (all test ids, test subset, stage1 is not
the original model) print a warning instead of stopping.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tempfile, zipfile, zlib  # noqa: E401
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import torch  # noqa: E402
import yaml  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from p2.common.constants import ARTIFACTS, BASE_MODEL, BASE_REVISION, PROMPT_SUFFIX  # noqa: E402
from p2.common.modelio import load_model, weights_fingerprint  # noqa: E402
from p2.medusa.heads import load_heads  # noqa: E402
from p2.common.rule import DecodingRule, protocol_rule  # noqa: E402
from p2.medusa.policy import PolicyConfig  # noqa: E402

FILES = ("baseline", "stage1", "stage2")
TEST_IDS = {f"gsm8k-test-{i:04d}" for i in range(1319)}
STAGE2_FIELDS = ("rho", "rho_j", "S_calls", "N_AR", "T_AR", "N_Medusa", "T_Medusa")
CODE_PARTS = ("README.md", "requirements.txt", "splits/split_v1.json", "configs/", "p2/", "tests/")
ALLOW_PARTIAL = False
README = """# Project 2 checkpoints of student {id}

Stage 1: `Qwen/Qwen3-0.6B`, Hugging Face revision `{revision}`, fine-tuned with GRPO (LoRA, merged). Stage 2: Medusa
heads on the frozen Stage 1 model; no backbone weights changed, the Medusa system is `grpo/model` + `medusa/`.
Code: `{id}-project2-code.zip`, git commit `{commit}`. Run the commands from its root; `C` = the folder of this file.

- `grpo/model/`: the Stage 1 model (LoRA merged into the base weights, float32) and the unchanged base tokenizer.
- `grpo/adapter/`: the same update as LoRA factors (no optimizer state): `adapter.safetensors` (`<module>.lora_A`
  [rank, in] and `<module>.lora_B` [out, rank] for {n_modules} linear maps: {targets}) and `adapter_config.json` (rank,
  alpha, scale, trainer iteration(s) {iterations}, training configuration).
- `medusa/`: the heads (`heads.safetensors`, `config.json`: {heads_config}), `train_metrics.json` (training metrics and
  the fingerprint of the backbone they were trained on), `policy.yaml` (proposal policy of stage2.json){cal_note}.

Python 3.10 with exactly these packages (`requirements.txt`):

```
{requirements}
```

Loading (from the code root):

```python
import json, torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from p2.medusa.heads import load_heads
C = "/path/to/unzipped/ckpt"
model = AutoModelForCausalLM.from_pretrained(C + "/grpo/model", dtype=torch.float32)       # Stage 1 GRPO model
tok = AutoTokenizer.from_pretrained(C + "/grpo/model")
heads = load_heads(C + "/medusa", model).eval()      # Stage 2 heads; call it once the model is on its final device
# grpo/model rebuilt from the adapter as in p2/grpo/export.py (float32; equal up to rounding): W += scale * B @ A,
# scale = {scale} ({scale_note})
cfg = json.load(open(C + "/grpo/adapter/adapter_config.json"))
lora = load_file(C + "/grpo/adapter/adapter.safetensors")
rebuilt = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", revision="{revision}", dtype=torch.float32)
weights = rebuilt.state_dict()                       # shares memory with the parameters
for name in [n for n in lora if n.endswith(".lora_A")]:
    module = name[:-len("lora_A")]                   # e.g. "model.layers.0.self_attn.q_proj."
    weights[module + "weight"] += (cfg["scale"] * lora[module + "lora_B"]) @ lora[name]
```

Evaluation ({decoding_note}) and speculative decoding with the heads:

    python -m p2.eval.run_eval --model $C/grpo/model --subset test --final --protocol {protocol}{seed_option} --out stage1.json
    python -m p2.medusa.decode --model $C/grpo/model --heads $C/medusa --policy $C/medusa/policy.yaml \\
           --subset test --final --protocol {protocol}{seed_option} --out stage2.json --ar-results stage1.json

`p2.medusa.decode` refuses heads whose `train_metrics.json` names another backbone than `--model`. Fingerprints
(`p2.common.modelio.weights_fingerprint`: SHA-256 over every parameter's name, shape and bytes): `grpo/model`
`{fingerprint}` (= `model_fingerprint` in stage1.json and stage2.json), heads `{heads_fingerprint}`
(= `heads_fingerprint` in stage2.json). SHA-256 of the other files (`sha256sum -c` format, run in `C`):

```
{sums}
```
"""


def need(ok, message, final_only=False):
    """Stops unless ok; with --allow-partial a requirement of the final files only prints a warning."""
    if not ok:
        if not (final_only and ALLOW_PARTIAL):
            sys.exit(f"package.py: ERROR: {message}")
        print(f"WARNING (accepted with --allow-partial): {message}")


def check_outputs(args):
    """Checks the result files and returns {kind: [run, ...]}: one run per seed in the order given (one run under a
    greedy protocol), each the content of a result file."""
    runs = {}
    for k in FILES:
        runs[k] = []
        for path in getattr(args, k):
            with open(path) as f:
                r = json.load(f)
            name = f"{k} ({Path(path).name})"
            need(isinstance(r, dict) and {"meta", "summary", "results"} <= set(r) and r["results"], f"{name}: no results")
            ids = [row.get("id") for row in r["results"]]
            lacking = [row.get("id") for row in r["results"] if not {"id", "answer", "correct", "n_tokens"} <= set(row)]
            need(not lacking, f"{name}: {len(lacking)} rows lack id / answer / correct / n_tokens, e.g. {lacking[:3]}")
            need(len(set(ids)) == len(ids) == r["summary"].get("n"), f"{name}: repeated ids or summary n != rows")
            need(set(ids) == TEST_IDS, f"{name}: {len(ids)} problems, not the 1,319 test problems", True)
            runs[k].append(r)
    meta = {k: [r["meta"] for r in rs] for k, rs in runs.items()}
    everyone = [m for ms in meta.values() for m in ms]
    for s2 in runs["stage2"]:
        need(all(k in s2["summary"] for k in STAGE2_FIELDS),
             f"stage2 summary lacks {[k for k in STAGE2_FIELDS if k not in s2['summary']]}")
    for key in ("thinking", "max_new_tokens", "dtype", "protocol", "prompt_suffix"):  # p2.medusa.decode does not
        values = {json.dumps(m[key]) for m in everyone if key in m}                    # record the prompt suffix
        need(len(values) == 1 and (key == "prompt_suffix" or all(key in m for m in everyone)),
             f"protocol setting {key!r} differs between the result files or is missing: {sorted(values)}")
    # The decoding rule, seed included, run by run: baseline and stage1 cover the same seeds in the same order, the
    # stage2 runs are the heads on the first of them.
    rules = {k: [m.get("decoding") for m in ms] for k, ms in meta.items()}
    need(rules["baseline"] == rules["stage1"] and None not in rules["stage1"],
         f"baseline and stage1 were not decoded under the same rules, run by run: {rules}")
    need(len(set(rules["stage1"])) == len(rules["stage1"]), f"a decoding rule (seed) is given twice: {rules['stage1']}")
    need(rules["stage2"] == rules["stage1"][:len(rules["stage2"])],
         f"the stage2 runs must use the first rules (seeds) of stage1, in order: {rules}")
    seeds = [DecodingRule.parse(text).seed for text in rules["stage1"]]
    with open(REPO / "configs" / "eval_protocol.yaml") as f:
        line = yaml.safe_load(f).get(everyone[0]["protocol"], {})
    if line.get("decoding", "greedy") == "greedy":
        need(rules["stage1"] == ["greedy"], f"a greedy protocol has one run, decoded greedily: {rules['stage1']}")
    else:
        expected = [protocol_rule(line, seed).describe() for seed in line["seeds"]]
        need(rules["stage1"] == expected, f"the protocol's runs are {expected}, given: {rules['stage1']}", True)
        need(set(rules["stage1"]) <= {protocol_rule(line, seed).describe() for seed in seeds},
             f"runs that do not follow the protocol's sampling rule: {rules['stage1']}")
    for k in ("baseline", "stage1"):
        need(all(m.get("prompt_suffix") == PROMPT_SUFFIX for m in meta[k]),
             f"the prompt suffix of {k} is not PROMPT_SUFFIX of p2/common/constants.py")
        need(not any(m.get("overrides") for m in meta[k]), f"a {k} run overrode the protocol")
    need(all((m.get("model"), m.get("base_revision")) == (BASE_MODEL, BASE_REVISION) for m in meta["baseline"]),
         "baseline.json is not a run of the original model at BASE_REVISION")
    fps = {k: sorted({str(m.get("model_fingerprint")) for m in ms}) for k, ms in meta.items()}
    need(len(fps["baseline"]) == 1, f"the baseline runs come from different weights: {fps['baseline']}")
    need(len(fps["stage1"]) == 1 and fps["stage1"] == fps["stage2"] and fps["stage1"] != ["None"],
         f"stage1 and stage2 come from different weights: {fps}")
    need(fps["stage1"] != fps["baseline"], "stage1.json was produced by the original model's weights", True)
    for key in ("heads_fingerprint", "policy"):
        need(len({json.dumps(m.get(key), sort_keys=True) for m in meta["stage2"]}) == 1,
             f"the stage2 runs differ in {key}")
    subsets = {m.get("subset") for m in everyone}
    need(len(subsets) == 1, f"the files cover different subsets: {subsets}")
    need(subsets == {"test"}, f"subset {subsets}, not the official test split", True)
    for s1, s2 in zip(runs["stage1"], runs["stage2"]):
        need({r["id"] for r in s2["results"]} <= {r["id"] for r in s1["results"]}, "stage2 holds problems stage1 lacks")

    many = len(seeds) > 1
    print(f"\n{'system':<16}{'seed':>6}{'n':>6}{'accuracy %':>12}{'rho %':>9}{'mean tokens':>13}{'S_calls':>9}")
    for name, k in (("Original model", "baseline"), ("GRPO (AR)", "stage1"), ("GRPO + Medusa", "stage2")):
        for seed, r in zip(seeds, runs[k]):
            x = r["summary"]
            rho, calls = (f"{100 * x['rho']:.2f}", f"{x['S_calls']:.3f}") if k == "stage2" else ("-", "-")
            print(f"{name:<16}{seed if many else '-':>6}{x['n']:>6}{100 * x['accuracy']:>12.2f}{rho:>9}"
                  f"{x['mean_tokens']:>13.1f}{calls:>9}")
        if many and len(runs[k]) > 1:
            print(f"{name:<16}{'mean':>6}{'':>6}{100 * mean_accuracy(runs[k]):>12.2f}")
    gain = 100 * (mean_accuracy(runs["stage1"]) - mean_accuracy(runs["baseline"]))
    changes = [100 * (s2["summary"]["accuracy"] - s1["summary"]["accuracy"])
               for s1, s2 in zip(runs["stage1"], runs["stage2"])]
    print(f"rho_j {[[round(x, 4) for x in s2['summary']['rho_j']] for s2 in runs['stage2']]}; gates: Stage 1 gain "
          f"{gain:+.2f} points (> 0), Stage 2 accuracy change {[f'{c:+.2f}' for c in changes]} points (>= -3), "
          f"S_calls {[round(s2['summary']['S_calls'], 3) for s2 in runs['stage2']]} (> 1)\n")
    return runs


def mean_accuracy(runs):
    return sum(r["summary"]["accuracy"] for r in runs) / len(runs)


def output_json(runs):
    """Text of one output file. One run: the result file as it is. Several runs (one per seed): the first run at the
    top level as usual, the others under "other_seeds"; the summary also names the seeds, the accuracy of each run
    and their mean ("accuracy" stays the accuracy of the first run, which "results" holds)."""
    first = dict(runs[0])
    if len(runs) > 1:
        first["summary"] = dict(first["summary"], seeds=[DecodingRule.parse(r["meta"]["decoding"]).seed for r in runs],
                                accuracy_by_seed=[r["summary"]["accuracy"] for r in runs],
                                mean_accuracy=mean_accuracy(runs))
        first["other_seeds"] = [dict(r) for r in runs[1:]]
    return json.dumps(first)


def pdf_pages(path):
    """pypdf if installed, else the number of /Type /Page objects, also inside compressed object streams."""
    try:
        import pypdf
        return len(pypdf.PdfReader(path).pages)
    except ImportError:
        data, parts = Path(path).read_bytes(), []
        for m in re.finditer(rb"stream\r?\n", data):
            try:
                parts.append(zlib.decompressobj().decompress(data[m.end():data.find(b"endstream", m.end())]))
            except zlib.error:
                pass
        return len(re.findall(rb"/Type\s*/Page(?![A-Za-z])", b"\n".join([data] + parts)))


def shipped_policy(policy, calibrator=None):
    """(text of medusa/policy.yaml, calibrator file to ship). A calibrator the policy names by path is inlined:
    PolicyConfig opens that path relative to the working directory, which the shipped file cannot rely on."""
    text = Path(policy).read_text()
    fields = yaml.safe_load(text)
    if isinstance(fields.get("calibrator"), str):
        path = Path(fields["calibrator"])
        path = path if path.is_absolute() or path.exists() else REPO / path
        need(calibrator is None or Path(calibrator).read_bytes() == path.read_bytes(), "--calibrator != policy's")
        fields["calibrator"], calibrator = json.loads(path.read_text()), path
        text = f"# {Path(policy).name}, calibrator {path.name} inlined\n" + yaml.safe_dump(fields, sort_keys=False)
    return text, calibrator


def extract_adapter(checkpoints):
    """LoRA factors and settings of the trainer checkpoint(s), without optimizer or sampler state."""
    ckpts = [torch.load(p, map_location="cpu", weights_only=True) for p in checkpoints]
    r, alpha, n = ckpts[0]["config"]["lora_r"], ckpts[0]["config"]["lora_alpha"], len(ckpts)
    need(all((c["config"]["lora_r"], c["config"]["lora_alpha"]) == (r, alpha) for c in ckpts), "ranks differ")
    # mean of the n updates B_k A_k = [B_1 ... B_n] @ [A_1; ...; A_n] / n: one LoRA pair of rank n*r per module
    tensors = {k: torch.cat([c["lora"][k].float() for c in ckpts], dim=0 if k.endswith("lora_A") else 1).contiguous()
               for k in ckpts[0]["lora"]}
    config = dict(base_model=BASE_MODEL, base_revision=BASE_REVISION, lora_r=r, lora_alpha=alpha, rank=r * n,
                  scale=alpha / r / n, iterations=[c["iteration"] for c in ckpts], n_modules=len(tensors) // 2,
                  target_modules=sorted({k.split(".")[-2] for k in tensors}),
                  checkpoints=[Path(p).name for p in checkpoints],
                  rule="W = W_base + scale * (B @ A) in float32; A = <module>.lora_A [rank, in], B = <module>.lora_B",
                  training_config=ckpts[0]["config"] if n == 1 else [c["config"] for c in ckpts])
    return tensors, config


def verify_adapter(model, tensors, config, n_check=4):
    """W_base + scale * B @ A must give the merged weights on a few modules (base weights from the HF cache)."""
    merged, worst = model.state_dict(), 0.0
    prefixes = sorted(k[:-len("lora_A")] for k in tensors if k.endswith("lora_A"))
    with safe_open(hf_hub_download(BASE_MODEL, "model.safetensors", revision=BASE_REVISION), "pt") as base:
        for p in prefixes[::max(1, len(prefixes) // n_check)]:
            update = (config["scale"] * tensors[p + "lora_B"]) @ tensors[p + "lora_A"]
            diff = base.get_tensor(p + "weight").float() + update - merged[p + "weight"]
            worst = max(worst, diff.abs().max().item())
    need(worst <= 1e-6, f"the adapter does not rebuild --grpo-model (max difference {worst:.2e}): wrong checkpoint?")
    return worst


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def write_zip(path, files, texts=()):
    """files: (source, name in the zip); weights, zips and PDFs stored, the rest deflated; renamed when complete."""
    with zipfile.ZipFile(f"{path}.tmp", "w") as z:
        for src, arc in files:
            stored = arc.endswith((".safetensors", ".zip", ".pdf"))
            z.write(src, arc, zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
        for arc, text in texts:
            z.writestr(arc, text, zipfile.ZIP_DEFLATED)
    os.replace(f"{path}.tmp", path)


def write_ckpt_zip(path, model_dir, adapter, heads_dir, policy, calibrator, info):
    """adapter = extract_adapter(...); info: id, commit, fingerprint, heads_fingerprint and decoding_info(...).
    Checks nothing."""
    (tensors, config), (policy_text, calibrator) = adapter, shipped_policy(policy, calibrator)
    with tempfile.TemporaryDirectory(dir=Path(path).parent) as tmp:
        save_file(tensors, f"{tmp}/adapter.safetensors", metadata={"format": "pt"})
        Path(tmp, "adapter_config.json").write_text(json.dumps(config, indent=1))
        Path(tmp, "policy.yaml").write_text(policy_text)
        files = [(p, f"grpo/model/{p.name}") for p in sorted(Path(model_dir).iterdir()) if p.is_file()]
        files += [(Path(tmp, n), f"grpo/adapter/{n}") for n in ("adapter.safetensors", "adapter_config.json")]
        files += [(Path(heads_dir, n), f"medusa/{n}") for n in ("heads.safetensors", "config.json",
                                                                 "train_metrics.json")]
        files += [(Path(tmp, "policy.yaml"), "medusa/policy.yaml")]
        files += [(calibrator, "medusa/calibrator.json")] if calibrator else []
        n = len(config["iterations"])
        readme = README.format(
            **info, revision=BASE_REVISION, requirements=(REPO / "requirements.txt").read_text().strip(),
            n_modules=config["n_modules"], targets=", ".join(config["target_modules"]), iterations=config["iterations"],
            heads_config=json.dumps(json.loads(Path(heads_dir, "config.json").read_text())), scale=config["scale"],
            scale_note=f"alpha / r = {config['lora_alpha']} / {config['lora_r']}" + (n > 1) * f", divided by the {n} "
                       f"averaged checkpoints, whose factors are concatenated (rank {config['rank']})",
            cal_note="; `calibrator.json`, the calibrator of the policy (inlined in policy.yaml)" * bool(calibrator),
            sums="\n".join(f"{sha256(src)}  {arc}" for src, arc in files))
        write_zip(path, files, [("README.md", readme)])


def decoding_info(protocol, decodings):
    """README fields about the evaluation protocol: its name, a sentence on the decoding rule, the seed option of
    the commands. decodings: the `decoding` entries of the stage1 runs (one per seed under a sampled protocol)."""
    rules = [DecodingRule.parse(text) for text in decodings]
    line = f"protocol `{protocol}` of `configs/eval_protocol.yaml`"
    if rules[0].greedy:
        return dict(protocol=protocol, seed_option="", decoding_note=f"greedy decoding, {line}")
    seeds = ", ".join(str(r.seed) for r in rules)
    return dict(protocol=protocol, seed_option=f" --seed {rules[0].seed}",
                decoding_note=f"{line}: sampled decoding, temperature {rules[0].temperature}, top-k {rules[0].top_k}, "
                              f"top-p {rules[0].top_p}, one response per problem; one run per seed, seeds {seeds}; "
                              f"the commands below are the run of seed {rules[0].seed}, which the json files hold "
                              f"first, and `--seed` selects another")


GIT = ["git", "--no-optional-locks", "-C", str(REPO)]


def clean_commit():
    """Commit id of HEAD; stops while tracked files have uncommitted changes (the zip would not hold them)."""
    dirty = subprocess.run(GIT + ["status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                           check=True).stdout
    need(not dirty.strip(), f"tracked files have uncommitted changes, commit them first:\n{dirty}")
    return subprocess.run(GIT + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def build_code_zip(path, commit, logs=()):
    """logs: "NAME=PATH" or "PATH" entries; each file is stored as logs/NAME (default: its file name)."""
    subprocess.run(GIT + ["archive", "--format=zip", "-o", f"{path}.tmp", commit], check=True)
    with zipfile.ZipFile(f"{path}.tmp", "a", zipfile.ZIP_DEFLATED) as z:
        for name in ("rephrased_v1.jsonl", "rephrased_v1.summary.json"):
            src, arc = Path(ARTIFACTS, "data", name), f"artifacts/data/{name}"
            need(src.is_file() and arc not in z.namelist(), f"{src} is missing, or {arc} is tracked")
            z.write(src, arc)
        for entry in logs:
            arc, _, src = entry.rpartition("=")
            src = Path(src)
            arc = f"logs/{arc or src.name}"
            need(src.is_file() and arc not in z.namelist(), f"--logs {entry}: not a file, or {arc} given twice")
            z.write(src, arc)
        names = z.namelist()
    need(all(any(n.startswith(p) for n in names) for p in CODE_PARTS), f"the code zip lacks one of {CODE_PARTS}")
    os.replace(f"{path}.tmp", path)


def main():
    global ALLOW_PARTIAL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag, text in (("--baseline", "result file(s), one per seed -> baseline.json"),
                       ("--stage1", "result file(s), one per seed -> stage1.json"),
                       ("--stage2", "result file(s) of the first seed(s) -> stage2.json")):
        ap.add_argument(flag, required=True, nargs="+", help=text)
    for flag, text in (("--id", "student ID"), ("--grpo-model", "merged float32 model directory (p2.grpo.export)"),
                       ("--heads", "heads directory (p2.medusa.train)"), ("--policy", "policy YAML of stage2"),
                       ("--report", "report PDF"), ("--out", "output directory")):
        ap.add_argument(flag, required=True, help=text)
    ap.add_argument("--grpo-checkpoint", required=True, nargs="+", help="trainer checkpoint(s) of --grpo-model")
    ap.add_argument("--calibrator", help="calibrator JSON of the policy, if any")
    ap.add_argument("--logs", nargs="*", default=[], help="NAME=PATH or PATH: files stored under logs/ in the code zip")
    ap.add_argument("--allow-partial", action="store_true", help="stand-in tests: not the full test set")
    args = ap.parse_args()
    ALLOW_PARTIAL = args.allow_partial
    need(re.fullmatch(r"\w+", args.id), f"--id {args.id!r}: letters and digits only")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    name = {k: Path(args.out, f"{args.id}-project2-{k}")
            for k in ("code.zip", "outputs.zip", "report.pdf", "submit.zip", "ckpt.zip")}
    commit = clean_commit()                         # 1. checks: nothing is written before they all pass
    runs = check_outputs(args)
    meta = {k: runs[k][0]["meta"] for k in FILES}           # the stage1 / stage2 runs share weights, heads and policy
    pages = pdf_pages(args.report)
    need(4 <= pages <= 8, f"{args.report} has {pages} pages, not 4-8")
    m = re.search(r"\\documentclass\s*\[([^\]]*)\]", (REPO / "report" / "report.tex").read_text())
    need(m and "11pt" in [o.strip() for o in m.group(1).split(",")], "report/report.tex does not declare 11pt")
    policy = asdict(PolicyConfig(**yaml.safe_load(shipped_policy(args.policy, args.calibrator)[0])))
    policy, recorded = json.loads(json.dumps(policy)), meta["stage2"].get("policy") or {}
    need(policy == recorded, f"--policy differs from stage2's in {[k for k in policy if policy[k] != recorded.get(k)]}")
    model = load_model(args.grpo_model, "float32", "cpu")
    fingerprint = weights_fingerprint(model)
    need(fingerprint == meta["stage1"]["model_fingerprint"], f"--grpo-model ({fingerprint[:12]}) is not stage1's model")
    with open(Path(args.heads, "train_metrics.json")) as f:
        trained_on = sorted({c["fingerprint"] for c in json.load(f)["caches"]})
    need(trained_on == [fingerprint], f"--heads were trained on another backbone: {trained_on}")
    heads_fingerprint = weights_fingerprint(load_heads(args.heads, model))
    need(heads_fingerprint == meta["stage2"].get("heads_fingerprint"), "--heads are not the heads of stage2.json")
    adapter = extract_adapter(args.grpo_checkpoint)
    worst = verify_adapter(model, *adapter)
    del model

    build_code_zip(name["code.zip"], commit, args.logs)        # 2. files
    write_zip(name["outputs.zip"], [(getattr(args, k)[0], f"{k}.json") for k in FILES if len(runs[k]) == 1],
              [(f"{k}.json", output_json(runs[k])) for k in FILES if len(runs[k]) > 1])
    shutil.copyfile(args.report, name["report.pdf"])
    write_zip(name["submit.zip"], [(name[k], name[k].name) for k in ("code.zip", "report.pdf", "outputs.zip")])
    write_ckpt_zip(name["ckpt.zip"], args.grpo_model, adapter, args.heads, args.policy, args.calibrator,
                   dict(id=args.id, commit=commit, fingerprint=fingerprint, heads_fingerprint=heads_fingerprint,
                        **decoding_info(meta["stage1"]["protocol"], [r["meta"]["decoding"] for r in runs["stage1"]])))
    print(f"packaged commit {commit}; report {pages} pages; model fingerprint {fingerprint}; the adapter rebuilds "
          f"the merged weights (max difference {worst:.1e})")
    for k in ("submit.zip", "ckpt.zip"):
        print(f"{name[k]}  {name[k].stat().st_size / 2 ** 20:,.1f} MiB")
    print("iCampus: the submit zip (Google Drive folder link in the comment); Google Drive: the ckpt zip")


if __name__ == "__main__":
    main()

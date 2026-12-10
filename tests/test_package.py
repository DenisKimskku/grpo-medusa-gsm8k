"""scripts/package.py and scripts/ta_check.py: the parts that a run on real artifacts may not reach (tiny model, CPU)."""
import copy
import importlib.util
import json
import shutil
import tempfile
from dataclasses import asdict

import torch

from p2.common.constants import ARTIFACTS, REPO_ROOT
from p2.common.modelio import load_model
from p2.common.tiny import make_tiny_model
from p2.grpo.export import export_merged
from p2.grpo.lora import inject_lora, lora_state_dict
from p2.medusa.policy import load_policy


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


package, ta_check = load_script("package"), load_script("ta_check")


def test_adapter_of_two_averaged_checkpoints_rebuilds_the_export():
    """Two checkpoints: one LoRA pair of rank 2r per module with scale alpha / 2r gives the export's merged weights."""
    base = make_tiny_model()
    (ARTIFACTS / "scratch").mkdir(parents=True, exist_ok=True)
    out = tempfile.mkdtemp(dir=ARTIFACTS / "scratch")                  # ~40 MB: not on the small root disk
    try:
        paths = [f"{out}/ckpt{i}.pt" for i in range(2)]
        for i, path in enumerate(paths):
            model = copy.deepcopy(base)
            inject_lora(model, r=4, alpha=8, seed=i)
            generator = torch.Generator().manual_seed(10 + i)
            for name, p in model.named_parameters():
                if name.endswith("lora_B"):
                    p.data.copy_(0.05 * torch.randn(p.shape, generator=generator))
            torch.save(dict(iteration=100 * (i + 1), config=dict(lora_r=4, lora_alpha=8), lora=lora_state_dict(model)),
                       path)
        export_merged(paths, f"{out}/merged", base_model=copy.deepcopy(base))
        merged = load_model(f"{out}/merged", "float32", "cpu").state_dict()
        tensors, config = package.extract_adapter(paths)
    finally:
        shutil.rmtree(out)
    assert (config["rank"], config["scale"], config["iterations"], config["n_modules"]) == (8, 1.0, [100, 200], 14)
    weights, changed = base.state_dict(), 0.0
    for name in [k for k in tensors if k.endswith("lora_A")]:
        module = name[:-len("lora_A")]
        rebuilt = weights[module + "weight"] + (config["scale"] * tensors[module + "lora_B"]) @ tensors[name]
        assert (rebuilt - merged[module + "weight"]).abs().max() <= 1e-6
        changed = max(changed, (merged[module + "weight"] - weights[module + "weight"]).abs().max().item())
    assert changed > 1e-3                                                # the update is not trivially zero


def test_shipped_policy_inlines_a_calibrator_file(tmp_path):
    calibrator = [{"x": [0.0, 0.5, 1.0], "y": [0.0, 0.45, 0.99]}, {"x": [0.0, 1.0], "y": [0.1, 0.9]}]
    (tmp_path / "cal.json").write_text(json.dumps(calibrator))
    (tmp_path / "policy.yaml").write_text(f"max_depth: 2\nc_max: [1, 1]\nmin_accept: [0.9, 0.95]\n"
                                          f"calibrator: {tmp_path / 'cal.json'}\n")
    text, shipped = package.shipped_policy(tmp_path / "policy.yaml")
    (tmp_path / "shipped.yaml").write_text(text)
    (tmp_path / "cal.json").unlink()                                     # the shipped policy must not need the file
    assert shipped == tmp_path / "cal.json" and load_policy(str(tmp_path / "shipped.yaml")).calibrator == calibrator
    assert asdict(load_policy(str(tmp_path / "shipped.yaml")))["min_accept"] == [0.9, 0.95]


def test_readme_commands_join_continued_lines_and_skip_comments():
    text = ("python -m p2.eval.run_eval --model base --subset val    # --not-a-flag\n"
            "python -m p2.medusa.decode --model $S1 \\\n       --policy x.yaml [--shard i/n]\n"
            "run `python -m p2.grpo.export --checkpoint a.pt --out d` then --other; python -m pytest -q\n")
    assert ta_check.readme_commands(text) == {"p2.eval.run_eval": {"--model", "--subset"},
                                              "p2.medusa.decode": {"--model", "--policy", "--shard"},
                                              "p2.grpo.export": {"--checkpoint", "--out"}}


def test_pdf_page_count(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(tmp_path / "three.pdf") as pdf:
        for i in range(3):
            fig = plt.figure()
            fig.text(0.5, 0.5, f"page {i}")
            pdf.savefig(fig)
            plt.close(fig)
    assert package.pdf_pages(tmp_path / "three.pdf") == ta_check.pdf_facts(tmp_path / "three.pdf")[0] == 3


# ---- output files: one run per file (greedy protocol) or one run per seed (sampled protocol) -------------------

def fake_run(kind, decoding, wrong, tmp_path, name, protocol="sampled", n=6):
    """A result file as p2.eval.run_eval (baseline, stage1) or p2.medusa.decode (stage2) writes it, over the first
    n official-train problems, with the problems in `wrong` answered wrongly. Returns its path."""
    from p2.common.answer import format_number
    from p2.common.constants import BASE_MODEL, BASE_REVISION, PROMPT_SUFFIX
    from p2.common.data import load_gsm8k
    from p2.common.results import write_results
    rows = []
    for i, p in enumerate(load_gsm8k("train")[:n]):
        gold = format_number(p["gold"])
        answer = format_number(float(gold) + 1) if i in wrong else gold
        tokens = [5, 6, 7 + i] + [8] * (kind == "baseline")        # stage1 and stage2 rows hold the same tokens
        rows.append(dict(id=p["id"], gold=gold, answer=answer, correct=i not in wrong, n_tokens=len(tokens),
                         tokens=tokens, response=f"so #### {answer}", finished=True, strict=True))
    weights = "0" * 64 if kind == "baseline" else "1" * 64
    meta = dict(system=kind, model=BASE_MODEL if kind == "baseline" else "exports/x", model_fingerprint=weights,
                base_model=BASE_MODEL, base_revision=BASE_REVISION, subset="val", protocol=protocol, thinking=True,
                max_new_tokens=8192 if protocol == "sampled" else 4096, dtype="float32", decoding=decoding)
    extra = {}
    if kind == "stage2":
        for row in rows:                                            # 3 tokens in 2 calls: one round, 2 of 2 accepted
            row.update(accepted=2, proposed=2, target_calls=2)
        total = sum(r["n_tokens"] for r in rows)
        meta.update(heads_fingerprint="2" * 64, policy=dict(max_depth=2, c_max=[1, 1]), batch_size=1)
        extra = dict(rho=1.0, rho_j=[1.0, 1.0], rounds_using_depth=[n, n], N_AR=total, T_AR=total, N_Medusa=2 * n,
                     T_Medusa=total, S_calls=total / (2 * n))
    else:
        meta.update(overrides=[], prompt_suffix=PROMPT_SUFFIX)
    write_results(str(tmp_path / name), meta, rows, extra)
    return str(tmp_path / name)


def sampled(seed):
    return f"sample T=0.6 top_k=20 top_p=0.95 seed={seed}"


def audit(files):
    """ta_check.outputs on the three output files; returns {check name: status}."""
    from types import SimpleNamespace
    ta_check.RESULTS.clear()
    ta_check.outputs(SimpleNamespace(res=files, allow_partial=True))
    return {name: status for status, name, _ in ta_check.RESULTS}


def checked(tmp_path, **paths):
    """package.check_outputs with the stand-in allowance (the fake runs are not the test split)."""
    from types import SimpleNamespace
    package.ALLOW_PARTIAL = True
    try:
        return package.check_outputs(SimpleNamespace(**paths))
    finally:
        package.ALLOW_PARTIAL = False


def test_outputs_of_three_seeds_are_packed_per_file_and_pass_the_audit(tmp_path, capsys):
    """Sampled protocol: one run per seed. baseline.json / stage1.json hold the run of the first seed as a result
    file does, the others under "other_seeds", and the mean accuracy over the seeds; the audit recomputes all of it."""
    import pytest
    wrong = dict(baseline={17: {0, 1, 2}, 18: {0, 1}, 19: {1, 2, 3}}, stage1={17: {0}, 18: {1}, 19: set()})
    paths = {k: [fake_run(k, sampled(seed), wrong[k][seed], tmp_path, f"{k}{seed}.json") for seed in (17, 18, 19)]
             for k in ("baseline", "stage1")}
    paths["stage2"] = [fake_run("stage2", sampled(17), {0}, tmp_path, "stage2_17.json")]     # the heads on seed 17
    runs = checked(tmp_path, **paths)
    table = capsys.readouterr().out
    assert [len(runs[k]) for k in package.FILES] == [3, 3, 1] and "mean" in table and "Stage 1 gain +33.33" in table  # (16 - 10) / 18
    files = {k: json.loads(package.output_json(runs[k])) for k in package.FILES}
    stage1 = files["stage1"]
    assert stage1["summary"]["seeds"] == [17, 18, 19] and len(stage1["other_seeds"]) == 2
    assert stage1["summary"]["accuracy_by_seed"] == pytest.approx([5 / 6, 5 / 6, 1.0])
    assert stage1["summary"]["mean_accuracy"] == pytest.approx(16 / 18)
    assert stage1["summary"]["accuracy"] == pytest.approx(5 / 6)                  # of the run in "results": seed 17
    assert stage1["meta"]["decoding"] == sampled(17) and stage1["other_seeds"][1]["meta"]["decoding"] == sampled(19)
    assert json.loads(open(paths["stage2"][0]).read()) == files["stage2"]         # a single run is the file itself
    status = audit(files)
    assert not [name for name, s in status.items() if s == "FAIL"], status
    assert {name for name, s in status.items() if s == "WARN"} == {
        f"{k}: the 1,319 test problems, each once" for k in (
            "baseline seed 17", "baseline seed 18", "baseline seed 19", "stage1 seed 17", "stage1 seed 18",
            "stage1 seed 19", "stage2")}
    assert status["stage1: seeds, accuracy of every seed and their mean recomputed = summary"] == "PASS"
    assert status["gate Stage 1: accuracy above the original model (mean over seeds)"] == "PASS"
    assert status["stage2 tokens = stage1 tokens (lossless decoding)"] == "PASS"

    # the audit notices a changed mean, a run of another rule, and a Stage 2 run without its AR run
    files["stage1"]["summary"]["mean_accuracy"] += 0.01
    assert audit(files)["stage1: seeds, accuracy of every seed and their mean recomputed = summary"] == "FAIL"
    files["stage1"]["summary"]["mean_accuracy"] -= 0.01
    files["baseline"]["other_seeds"][0]["meta"]["decoding"] = sampled(20)
    status = audit(files)
    assert status["one decoding rule; baseline and stage1 run by run (same seeds), stage2 on the first of them"] == "FAIL"
    assert status["baseline: seeds, accuracy of every seed and their mean recomputed = summary"] == "FAIL"
    files["baseline"]["other_seeds"][0]["meta"]["decoding"] = sampled(18)
    files["stage2"]["meta"]["decoding"] = sampled(21)
    assert audit(files)["stage2: stage1 holds the AR run of the same decoding rule"] == "FAIL"


def test_packaging_refuses_runs_that_do_not_pair_up(tmp_path):
    import pytest
    run = lambda kind, decoding, name, **kw: fake_run(kind, decoding, {0}, tmp_path, name, **kw)  # noqa: E731
    base = [run("baseline", sampled(s), f"b{s}.json") for s in (17, 18)]
    stage1 = [run("stage1", sampled(s), f"s{s}.json") for s in (17, 18)]
    stage2 = [run("stage2", sampled(17), "m17.json")]
    checked(tmp_path, baseline=base, stage1=stage1, stage2=stage2)                # two seeds stand in for the three
    with pytest.raises(SystemExit, match="same rules, run by run"):               # seeds in another order
        checked(tmp_path, baseline=base[::-1], stage1=stage1, stage2=stage2)
    with pytest.raises(SystemExit, match="same rules, run by run"):               # a baseline seed is missing
        checked(tmp_path, baseline=base[:1], stage1=stage1, stage2=stage2)
    with pytest.raises(SystemExit, match="first rules"):                          # the heads decoded another seed
        checked(tmp_path, baseline=base, stage1=stage1, stage2=[run("stage2", sampled(18), "m18.json")])
    with pytest.raises(SystemExit, match="given twice"):
        checked(tmp_path, baseline=base[:1] * 2, stage1=stage1[:1] * 2, stage2=stage2)
    other = [run(k, "sample T=0.7 top_k=20 top_p=0.95 seed=17", f"{k}_t.json") for k in package.FILES]
    with pytest.raises(SystemExit, match="do not follow the protocol's sampling rule"):
        checked(tmp_path, baseline=other[:1], stage1=other[1:2], stage2=other[2:])
    greedy = [run(k, "greedy", f"{k}_g.json") for k in package.FILES]
    with pytest.raises(SystemExit, match="do not follow the protocol's sampling rule|not a decoding rule|protocol's runs"):
        checked(tmp_path, baseline=greedy[:1], stage1=greedy[1:2], stage2=greedy[2:])   # greedy runs, sampled line
    with pytest.raises(SystemExit, match="a greedy protocol has one run"):
        mixed = [run(k, sampled(17), f"{k}_m.json", protocol="main") for k in package.FILES]
        checked(tmp_path, baseline=mixed[:1], stage1=mixed[1:2], stage2=mixed[2:])


def test_one_greedy_run_per_file_is_packed_unchanged_and_passes_the_audit(tmp_path):
    paths = {k: [fake_run(k, "greedy", {0, 1} if k == "baseline" else {0}, tmp_path, f"{k}.json", protocol="main")]
             for k in package.FILES}
    runs = checked(tmp_path, **paths)
    files = {k: json.loads(package.output_json(runs[k])) for k in package.FILES}
    assert all(files[k] == json.loads(open(paths[k][0]).read()) and "other_seeds" not in files[k] for k in files)
    status = audit(files)
    assert not [name for name, s in status.items() if s == "FAIL"], status
    assert status["gate Stage 1: accuracy above the original model"] == "PASS"
    assert status["gate Stage 2 (stage2): S_calls > 1, accuracy drop <= 3 points"] == "PASS"


def test_readme_names_the_decoding_rule_and_the_seed_of_the_commands():
    greedy = package.decoding_info("main", ["greedy"])
    assert greedy["seed_option"] == "" and greedy["decoding_note"].startswith("greedy decoding, protocol `main`")
    info = package.decoding_info("sampled", [sampled(17), sampled(18), sampled(19)])
    assert info["seed_option"] == " --seed 17" and "seeds 17, 18, 19" in info["decoding_note"]
    assert "temperature 0.6, top-k 20, top-p 0.95" in info["decoding_note"]
    text = package.README.format(
        id="X", revision="r", commit="c", n_modules=1, targets="q_proj", iterations=[1], heads_config="{}",
        cal_note="", requirements="torch", scale=2.0, scale_note="", fingerprint="f", heads_fingerprint="h", sums="",
        **info)
    commands = ta_check.readme_commands(text)                           # what the audit runs with --help
    assert commands["p2.eval.run_eval"] == {"--model", "--subset", "--final", "--protocol", "--seed", "--out"}
    assert "--seed" in commands["p2.medusa.decode"] and "--protocol sampled --seed 17 --out stage1.json" in text


def test_audit_reference_decoding_equals_speculative_decoding_under_both_rules():
    """The smoke check of the audit on the tiny model: its own AR decoding (greedy: transformers generate; sampled:
    the rule's pick from full forward passes) gives the tokens of speculative decoding under the same rule."""
    from decoding_helpers import SAMPLED, prompts, random_heads, tiny_backbone
    from p2.common.prompt import special_ids
    from p2.common.rule import GREEDY
    from p2.medusa.decode import speculative_decode
    from p2.medusa.policy import PolicyConfig
    from p2.common.modelio import load_tokenizer
    model = tiny_backbone().eval()
    sp, cfg = special_ids(load_tokenizer()), PolicyConfig(max_depth=2, c_max=[2, 2])
    heads = random_heads(model, "hydra").eval()
    outputs = {}
    for rule in (GREEDY, SAMPLED):
        for i, prompt in enumerate(prompts(2)):
            reference = ta_check.reference_ar(model, torch.tensor([prompt]), 12, sp, rule)
            assert reference == speculative_decode(model, heads, prompt, 12, cfg, sp.stop_ids, rule)[0]
            outputs[rule.describe(), i] = reference
    assert any(outputs["greedy", i] != outputs[SAMPLED.describe(), i] for i in range(2))   # the rule matters

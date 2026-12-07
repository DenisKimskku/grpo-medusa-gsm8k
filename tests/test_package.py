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

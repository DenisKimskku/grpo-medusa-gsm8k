"""LoRA checkpoint -> plain float32 model directory: the model that is evaluated, used by Stage 2 and submitted.

    python -m grpo_medusa.grpo.export --checkpoint $ARTIFACTS_DIR/runs/<name>/checkpoints/best.pt --out <model directory>
    python -m grpo_medusa.grpo.export --checkpoint <ckpt 1> <ckpt 2> ... --out <model directory>      # average of several
"""
import argparse
import os

from grpo_medusa.common.constants import BASE_MODEL
from grpo_medusa.common.modelio import load_model, load_tokenizer
from grpo_medusa.grpo.lora import read_checkpoint


def export_merged(checkpoint_paths, out_dir: str, base_model=None) -> None:
    """Add (alpha / r) * B @ A to every wrapped weight of the float32 base model and save model + tokenizer.

    The merge is done in float32 on the CPU, independently of the precision used in training, so the saved model
    contains no LoRA modules and loads with AutoModelForCausalLM.from_pretrained(out_dir).
    Several checkpoints (a list of paths) are averaged: the mean of their updates B @ A is merged. The products are
    averaged, not the factors, because the mean of products is the mean of the models' weights (checkpoint
    averaging along one training run: Izmailov et al. 2018, "Averaging Weights Leads to Wider Optima").
    `base_model` (a float32 CPU model) replaces the original Qwen3-0.6B in tests."""
    paths = [checkpoint_paths] if isinstance(checkpoint_paths, (str, os.PathLike)) else list(checkpoint_paths)
    model = base_model if base_model is not None else load_model(BASE_MODEL, "float32", "cpu")
    weights = model.state_dict()                            # tensors that share memory with the model's parameters
    iterations = []
    for path in paths:
        ckpt = read_checkpoint(path)
        lora, scale = ckpt["lora"], ckpt["config"]["lora_alpha"] / ckpt["config"]["lora_r"]
        iterations.append(ckpt["iteration"])
        for name in lora:
            if name.endswith("lora_A"):
                prefix = name[:-len("lora_A")]              # e.g. "model.layers.0.self_attn.q_proj."
                weights[prefix + "weight"] += (scale / len(paths)) * lora[prefix + "lora_B"] @ lora[name]
    model.save_pretrained(out_dir)
    load_tokenizer().save_pretrained(out_dir)
    print(f"merged {len(lora) // 2} LoRA updates of iteration(s) {iterations} into {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, nargs="+", help="one checkpoint, or several to average")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    export_merged(args.checkpoint, args.out)

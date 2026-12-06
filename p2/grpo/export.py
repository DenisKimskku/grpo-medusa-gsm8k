"""LoRA checkpoint -> plain float32 model directory: the model that is evaluated, used by Stage 2 and submitted.

    python -m p2.grpo.export --checkpoint $P2_ARTIFACTS/runs/<name>/checkpoints/best.pt --out <model directory>
"""
import argparse

import torch

from p2.common.constants import BASE_MODEL
from p2.common.modelio import load_model, load_tokenizer


def export_merged(checkpoint_path: str, out_dir: str, base_model=None) -> None:
    """Add (alpha / r) * B @ A to every wrapped weight of the float32 base model and save model + tokenizer.

    The merge is done in float32 on the CPU, independently of the precision used in training, so the saved model
    contains no LoRA modules and loads with AutoModelForCausalLM.from_pretrained(out_dir).
    `base_model` (a float32 CPU model) replaces the original Qwen3-0.6B in tests."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    lora, scale = ckpt["lora"], ckpt["config"]["lora_alpha"] / ckpt["config"]["lora_r"]
    model = base_model if base_model is not None else load_model(BASE_MODEL, "float32", "cpu")
    weights = model.state_dict()                            # tensors that share memory with the model's parameters
    for name in lora:
        if name.endswith("lora_A"):
            prefix = name[:-len("lora_A")]                  # e.g. "model.layers.0.self_attn.q_proj."
            weights[prefix + "weight"] += scale * lora[prefix + "lora_B"] @ lora[name]
    model.save_pretrained(out_dir)
    load_tokenizer().save_pretrained(out_dir)
    print(f"merged {len(lora) // 2} LoRA updates of iteration {ckpt['iteration']} into {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    export_merged(args.checkpoint, args.out)

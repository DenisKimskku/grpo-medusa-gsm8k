"""LoRA (Hu et al. 2022, "LoRA: Low-Rank Adaptation of Large Language Models"), written in plain PyTorch.

A frozen linear map W (out x in) is replaced by W + (alpha / r) * B @ A, where only A (r x in) and B (out x r) are
trained. B starts at zero, so training starts exactly at the original model, and switching the update off gives the
original model back: the same network is both the GRPO policy and the reference policy of its KL term.
"""
import math
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

# Every linear map inside a transformer layer: attention projections and MLP. Embedding / LM head and norms stay frozen.
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """Stands in for a frozen nn.Linear: y = x W^T + (alpha / r) * (x A^T) B^T."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, generator: torch.Generator):
        super().__init__()
        # The base parameters keep their nn.Linear names, so `module.weight` and the model's state-dict keys still work.
        self.weight, self.bias = base.weight, base.bias
        self.scale = alpha / r
        self.enabled = True
        # A: small random values (the default nn.Linear range); B: zeros, hence B @ A = 0 before the first update.
        # Both are float32 even when W is bfloat16: an optimizer step of ~1e-5 is below bfloat16 resolution (3 digits).
        bound = 1 / math.sqrt(base.in_features)
        a = torch.empty(r, base.in_features).uniform_(-bound, bound, generator=generator)
        self.lora_A = nn.Parameter(a.to(base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        if self.enabled:
            # Low-rank path in the dtype of the activations (bfloat16 on the GPU); the out x in matrix is never formed.
            out = out + self.scale * F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out

    def lora_factors(self):
        """(A [r, in], B [out, r], scale), the float32 parameters themselves, or None while the update is switched
        off. For code that reads raw weights instead of calling the module (the lean decode step of
        grpo_medusa.common.fastgen): it has to add scale * (x A^T) B^T itself, exactly as forward() does, so that sampling
        and training use the same policy. A weight with the update merged in is a different function in bfloat16:
        W is stored on the bfloat16 grid and W + scale * B @ A is rounded back onto it, which drops the update in
        every entry where it is smaller than half a grid step."""
        return (self.lora_A, self.lora_B, self.scale) if self.enabled else None


def inject_lora(model, r: int, alpha: float, seed: int = 0) -> list:
    """Freeze every parameter of `model` and wrap the TARGETS of each layer.
    Returns the LoRA matrices, the only trainable parameters. Call it after the model has its final dtype."""
    for p in model.parameters():
        p.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)     # the initialisation depends on the seed only
    params = []
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in TARGETS and isinstance(child, nn.Linear):
                wrapped = LoRALinear(child, r, alpha, generator)
                setattr(parent, name, wrapped)
                params += [wrapped.lora_A, wrapped.lora_B]
    return params


@contextmanager
def lora_enabled(model, enabled: bool):
    """Temporarily switch all LoRA updates on or off. Off = the original model = the reference policy."""
    layers = [m for m in model.modules() if isinstance(m, LoRALinear)]
    before = [m.enabled for m in layers]
    for m in layers:
        m.enabled = enabled
    try:
        yield
    finally:
        for m, was in zip(layers, before):
            m.enabled = was


def lora_state_dict(model) -> dict:
    """Name -> float32 CPU tensor for the LoRA matrices only: all that a checkpoint has to store of the policy."""
    return {k: v.cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}


def load_lora(model, state: dict) -> None:
    """Copy saved LoRA matrices into a model prepared by inject_lora with the same rank."""
    result = model.load_state_dict(state, strict=False)     # not strict: `state` does not contain the base weights
    assert not result.unexpected_keys and not any("lora_" in k for k in result.missing_keys), result


def read_checkpoint(path) -> dict:
    """A trainer checkpoint (.pt): {"lora": state, "config": {... "lora_r", "lora_alpha" ...}, "iteration", ...}."""
    return torch.load(path, map_location="cpu", weights_only=True)


def load_lora_checkpoint(model, path, scale: float = None) -> dict:
    """Copy the LoRA matrices of a checkpoint into a model prepared by inject_lora (same rank). With `scale`, the
    checkpoint must have been trained with the same alpha / r: the matrices only mean the update at their own scale.
    Returns the checkpoint."""
    ckpt = read_checkpoint(path)
    if scale is not None:
        assert ckpt["config"]["lora_alpha"] / ckpt["config"]["lora_r"] == scale, \
            f"{path}: LoRA scale {ckpt['config']['lora_alpha']} / {ckpt['config']['lora_r']} != {scale}"
    load_lora(model, ckpt["lora"])
    return ckpt


def apply_lora_checkpoint(model, path) -> dict:
    """inject_lora with the checkpoint's own rank and alpha, then its matrices: the checkpoint's policy with the update
    unmerged (what the GRPO sampler decoded with). Returns the checkpoint."""
    ckpt = read_checkpoint(path)
    inject_lora(model, ckpt["config"]["lora_r"], ckpt["config"]["lora_alpha"])
    load_lora(model, ckpt["lora"])
    return ckpt

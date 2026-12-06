"""Medusa heads: small trainable modules that read the frozen backbone's final hidden state and predict tokens
further ahead than the backbone's own LM head does.

Notation (as in the assignment): h_t is the final hidden state at position t (after the last norm, i.e. the tensor that
feeds the LM head). The base head (the frozen LM head) gives y_{t+1}; additional head k (k = 1..K) predicts y_{t+1+k},
so one backbone call can propose up to K + 1 tokens.

Two architectures, selected by config["arch"]:

  "medusa"  logits_k = lm_head(h + W2_k SiLU(W1_k h))
            The residual block of Medusa-1 (Cai et al. 2024, "Medusa: Simple LLM Inference Acceleration Framework with
            Multiple Decoding Heads"). Cai et al. give every head its own copy of the vocabulary projection; ours has
            151,936 x 1024 = 156 M weights, so all heads share the backbone's frozen LM head instead and the trainable
            part is W1_k (d -> width) and W2_k (width -> d).

  "hydra"   logits_k = lm_head(h + MLP_k([h, E(y_{t+1}), ..., E(y_{t+k})]))
            Sequentially dependent heads (Ankner et al. 2024, "Hydra: Sequentially-Dependent Draft Heads for Medusa
            Decoding"): head k also reads the input embeddings of the k tokens that precede its target. When a path
            is proposed, y_{t+1} is the base head's own token and the deeper ones are the candidates chosen above
            on that path; during training they are the true tokens (teacher forcing).

In both, the last layer of every head is zero-initialised, so an untrained head adds nothing to h and returns exactly
the base head's logits (the initialisation idea of Cai et al.).
"""
import json
import os

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

WEIGHTS_FILE, CONFIG_FILE = "heads.safetensors", "config.json"


def _unit_rms(x):
    """Rescales every vector to root-mean-square 1 (RMSNorm without a gain). Measured on Qwen3-0.6B: h has RMS ~4, an
    embedding row ~0.03. Fed as they are, the first layer of a hydra head would hardly see the token embeddings."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class MedusaHeads(nn.Module):
    def __init__(self, config: dict, lm_head: torch.Tensor, emb: torch.Tensor):
        """config: arch ("medusa" | "hydra"), n_heads (K), width and depth (hidden layers) of every head's MLP.
        lm_head, emb: weights [V, d] of the backbone's LM head (a linear layer without bias) and input embedding
        (one tied tensor in Qwen3), already on the device and in the dtype the heads will run with."""
        super().__init__()
        assert config["arch"] in ("medusa", "hydra"), config["arch"]
        self.config = dict(config)
        self.arch, self.n_heads = config["arch"], config["n_heads"]
        # detach() gives plain tensors that share the backbone's memory (no copy). Being ordinary attributes and not
        # nn.Parameters, they are invisible to the optimizer and absent from state_dict(), which is what gets saved.
        self.lm_head, self.emb = lm_head.detach(), emb.detach()
        d = lm_head.shape[1]
        self.mlps = nn.ModuleList()
        for k in range(1, self.n_heads + 1):
            n_in = d * (k + 1) if self.arch == "hydra" else d     # a hydra head k also reads k token embeddings
            layers = []
            for _ in range(config["depth"]):
                linear = nn.Linear(n_in, config["width"])
                if self.arch == "hydra":
                    # He initialisation keeps the size of the activations from layer to layer when the inputs have
                    # unit scale, as here (_unit_rms). PyTorch's default is sqrt(6) times smaller per layer, which
                    # made a 2-layer head start several times slower. Medusa heads read h as it is (RMS ~4), for
                    # which the default already gives pre-activations of size ~2.
                    nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
                layers += [linear, nn.SiLU()]
                n_in = config["width"]
            out = nn.Linear(n_in, d)
            nn.init.zeros_(out.weight)                            # zero update of h: the head starts as the base head
            nn.init.zeros_(out.bias)
            self.mlps.append(nn.Sequential(*layers, out))

    def head_logits(self, k: int, h: torch.Tensor, prev_tokens: torch.Tensor = None) -> torch.Tensor:
        """Logits [..., V] of additional head k (1-based) for hidden states h [..., d].
        prev_tokens [..., k] (hydra only): prev_tokens[..., 0] is the base-head token y_{t+1}, prev_tokens[..., j] the
        token chosen at depth j on this candidate path. Medusa heads ignore prev_tokens."""
        x = h
        if self.arch == "hydra":
            x = torch.cat([_unit_rms(h), _unit_rms(self.emb[prev_tokens]).flatten(-2)], dim=-1)   # [..., (k + 1) d]
        return F.linear(h + self.mlps[k - 1](x), self.lm_head)


def count_parameters(heads: MedusaHeads) -> list:
    """Trainable parameters of each additional head (the frozen LM head and embedding are not part of the heads)."""
    return [sum(p.numel() for p in mlp.parameters()) for mlp in heads.mlps]


def save_heads(heads: MedusaHeads, out_dir: str):
    """Writes heads.safetensors + config.json. state_dict() holds the MLPs only, so no backbone weight is written."""
    os.makedirs(out_dir, exist_ok=True)
    save_file(heads.state_dict(), os.path.join(out_dir, WEIGHTS_FILE))
    with open(os.path.join(out_dir, CONFIG_FILE), "w") as f:
        json.dump(heads.config, f, indent=1)


def load_heads(out_dir: str, model) -> MedusaHeads:
    """Rebuilds saved heads on top of `model`: its LM head and embedding are referenced, the MLPs are loaded.
    Call it after the model is on its final device (moving the model afterwards would leave stale references)."""
    with open(os.path.join(out_dir, CONFIG_FILE)) as f:
        config = json.load(f)
    lm_head = model.lm_head.weight
    heads = MedusaHeads(config, lm_head, model.get_input_embeddings().weight)
    heads.load_state_dict(load_file(os.path.join(out_dir, WEIGHTS_FILE)))
    return heads.to(device=lm_head.device, dtype=lm_head.dtype)

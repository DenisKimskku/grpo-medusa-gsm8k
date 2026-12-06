"""A tiny randomly initialised Qwen3-architecture model for CPU unit tests (same tokenizer, same module layout,
28 -> 2 layers, hidden 1024 -> 64). Its outputs are gibberish; it exists so every code path can be tested in seconds."""
import torch


def make_tiny_model(seed: int = 0, dtype=torch.float32, n_layers: int = 2):
    from transformers import AutoConfig, AutoModelForCausalLM

    from .constants import BASE_MODEL, BASE_REVISION
    cfg = AutoConfig.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    cfg.hidden_size, cfg.intermediate_size = 64, 128
    cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = n_layers, 4, 2, 16
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:n_layers]
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg).to(dtype).eval()
    return model

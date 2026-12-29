"""Loading the tokenizer and causal LM, plus a weight fingerprint used to prove a backbone did not change."""
import hashlib

import torch

from .constants import BASE_MODEL, BASE_REVISION

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def load_tokenizer(path: str = BASE_MODEL):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, revision=BASE_REVISION if path == BASE_MODEL else None)
    tok.padding_side = "left"          # decoder-only generation: pad on the left
    return tok


def load_model(path: str = BASE_MODEL, dtype: str = "float32", device: str = "cuda"):
    """path: the Hugging Face id of the base model (pinned to BASE_REVISION) or a local checkpoint directory."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path, revision=BASE_REVISION if path == BASE_MODEL else None,
                                                 dtype=DTYPES[dtype])
    return model.to(device).eval()


def weights_fingerprint(model) -> str:
    """SHA-256 over all parameters (name, shape, raw bytes). Equal fingerprints <=> bit-identical weights."""
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str(tuple(p.shape)).encode())
        h.update(p.detach().to("cpu").contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def cap_gpu_memory(gib: float) -> float:
    """Let this process reserve at most `gib` GiB of GPU 0 (a cohort that is too big then fails at the cap, and
    fastgen splits it, instead of filling the card). Returns the cap in bytes."""
    cap = gib * 2 ** 30
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / torch.cuda.get_device_properties(0).total_memory))
    return cap

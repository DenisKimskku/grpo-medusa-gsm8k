"""Final project package: grpo_medusa.common (shared), grpo_medusa.data, grpo_medusa.eval, grpo_medusa.grpo (Stage 1), grpo_medusa.medusa (Stage 2)."""
import os

# Must be set before the first CUDA allocation: it lets PyTorch's allocator return and merge freed blocks. The
# generation loop (grpo_medusa/common/fastgen.py) re-packs its key/value cache all the time; without this setting the same
# run reserved 7.4 GiB instead of 5.7 GiB and was 20% slower.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

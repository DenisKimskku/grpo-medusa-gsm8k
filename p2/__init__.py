"""Final project package: p2.common (shared), p2.data, p2.eval, p2.grpo (Stage 1), p2.medusa (Stage 2)."""
import os

# Must be set before the first CUDA allocation: it lets PyTorch's allocator return and merge freed blocks. The
# generation loop (p2/common/fastgen.py) re-packs its key/value cache all the time; without this setting the same
# run reserved 7.4 GiB instead of 5.7 GiB and was 20% slower.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

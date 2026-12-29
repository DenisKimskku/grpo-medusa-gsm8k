"""Constants shared by every stage. Changing anything here changes the evaluation protocol."""
import os
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3-0.6B"
BASE_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"   # commit of the Hugging Face repo used throughout
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"  # openai/gsm8k commit: problem ids are row positions

# One prompt for every system (original model, GRPO model, GRPO + Medusa): a single user turn, no system message.
PROMPT_SUFFIX = ("\n\nSolve this math problem step by step. Finish your response with the final numeric answer "
                 "on its own line in the form: #### <number>")

REPO_ROOT = Path(__file__).resolve().parents[3]   # src/grpo_medusa/common -> repository root
# Large files (checkpoints, rollouts, caches, run logs) live outside the repository.
ARTIFACTS = Path(os.environ.get("ARTIFACTS_DIR", REPO_ROOT / "artifacts"))
SPLIT_FILE = REPO_ROOT / "splits" / "split_v1.json"

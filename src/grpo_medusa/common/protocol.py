"""The evaluation protocol file (configs/eval_protocol.yaml): one entry per protocol line (main, sampled, fallback)
plus `cap_sensitivity`. Every command that decodes for a result file reads its line from here."""
import yaml

from .constants import REPO_ROOT

PROTOCOL_FILE = REPO_ROOT / "configs" / "eval_protocol.yaml"


def load_protocols(path=None) -> dict:
    """The whole protocol file (default: PROTOCOL_FILE, looked up at call time so that tests can replace it)."""
    with open(path or PROTOCOL_FILE) as f:
        return yaml.safe_load(f)

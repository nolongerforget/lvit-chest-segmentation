"""Session limits affect execution boundaries, never scientific stopping criteria."""
import os
from pathlib import Path
import time


def pause_requested(root: Path) -> bool:
    deadline = float(os.environ.get("LVIT_SESSION_DEADLINE", "inf"))
    return time.time() >= deadline or (Path(root) / "PAUSE_REQUESTED").exists()


def completed_by_protocol(history: list[dict], config: dict, best_epoch: int) -> bool:
    if not history:
        return False
    epoch = int(history[-1]["epoch"])
    return epoch >= int(config["min_epochs"]) and epoch-best_epoch >= int(config["early_stop_patience"])

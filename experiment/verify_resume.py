"""Check the real training loop on tiny development subsets, including a restart."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

import train as training
from common import write_json


class TinyBank(training.DataBank):
    def indices(self, split: str) -> np.ndarray:
        return super().indices(split)[:8]


def main(root: Path) -> None:
    training.DataBank = TinyBank
    base = {"seed": 987, "condition": "paired", "learning_rate": 3e-4,
            "batch_size": 4, "effective_batch_size": 8,
            "max_epochs": 2, "min_epochs": 2, "early_stop_patience": 25}
    for name in ["continuous", "interrupted"]:
        write_json(root / (name+".json"), dict(base, run_dir=str(root / name)))
    training.train(root / "continuous.json")
    with patch.object(training, "pause_requested", return_value=True):
        training.train(root / "interrupted.json")
    assert json.loads((root/"interrupted/status.json").read_text())["status"] == "paused"
    assert (root/"interrupted/last.pt").is_file() and not (root/"interrupted/summary.json").exists()
    training.train(root / "interrupted.json")
    first = torch.load(root / "continuous/last.pt", map_location="cpu", weights_only=False)
    second = torch.load(root / "interrupted/last.pt", map_location="cpu", weights_only=False)
    maximum = max(float((first["model"][k].float()-second["model"][k].float()).abs().max()) for k in first["model"])
    assert maximum == 0, f"Resume changed weights by {maximum}"
    assert first["initial_state_sha256"] == second["initial_state_sha256"]
    for a, b in zip(first["history"], second["history"]):
        for key in ["train_loss", "val_image_DSC", "val_group_DSC", "learning_rate"]:
            assert a[key] == b[key], (key, a[key], b[key])
    result = {"status": "passed", "test_data_accessed": False, "epochs_per_check": 2,
              "train_images": 8, "validation_images": 8,
              "max_absolute_weight_difference": maximum, "rng_optimizer_scheduler_scaler_restored": True}
    write_json(Path("checks/resume.json"), result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="lvit_resume_") as scratch:
        main(Path(scratch))

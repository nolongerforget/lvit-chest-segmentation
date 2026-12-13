"""Recompute every saved mask metric, optionally replay all six GPU checkpoints."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch

from common import seed_everything, sha256, timestamp, write_json
from data import DataBank
from evaluate import verify_test_gate
from metrics import METRICS, segmentation_metrics
from model import PairedLViT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference", action="store_true", help="Replay every test inference, not only metrics")
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parent
    registered, identity = verify_test_gate(root)
    outcome = root / "outcomes"
    completed = json.loads((outcome / "evaluation_complete.json").read_text())
    assert completed["identity"] == identity
    assert completed["per_image_sha256"] == sha256(outcome / "per_image.csv")
    whole = pd.read_csv(outcome / "per_image.csv")
    targets = np.load(root / "prepared/masks.npy", mmap_mode="r")
    checks, metric_maximum, inference_different_pixels = 0, 0., 0
    bank = DataBank(root, testing=True) if arguments.inference else None
    for config in registered["runs"]:
        run_name = f"{config['condition']}_s{config['seed']}"
        output = outcome / run_name
        summary = json.loads((output / "complete.json").read_text())
        assert summary["identity"] == identity
        for name, expected in summary["outputs_sha256"].items():
            assert sha256(output / name) == expected
        with np.load(output / "predictions.npz") as archive:
            indices = archive["indices"].copy()
            packed = archive["packed_masks"].copy()
        frame = pd.read_csv(output / "per_image.csv").set_index("index")
        aggregate = whole[(whole.condition == config["condition"]) & (whole.seed == config["seed"])].set_index("index")
        assert set(frame.index) == set(indices) == set(aggregate.index)
        for idx, bits in zip(indices, packed):
            prediction = np.unpackbits(bits, bitorder="little")[:224*224].reshape(224, 224).astype(bool)
            actual = segmentation_metrics(prediction, targets[int(idx)])
            for metric in METRICS:
                difference = max(abs(actual[metric]-float(frame.loc[idx, metric])),
                                 abs(actual[metric]-float(aggregate.loc[idx, metric])))
                metric_maximum = max(metric_maximum, difference)
                assert difference < 1e-10, (run_name, idx, metric, difference)
            checks += 1
        if bank is not None:
            seed_everything(config["seed"])
            checkpoint = torch.load(root / config["run_dir"] / "best.pt", map_location="cpu", weights_only=False)
            model = PairedLViT().to("cuda", memory_format=torch.channels_last)
            model.load_state_dict(checkpoint["model"]); model.eval()
            with torch.inference_mode():
                for start in range(0, len(indices), config["batch_size"]):
                    selected = indices[start:start+config["batch_size"]]
                    image, _, text = bank.batch(selected, config["condition"])
                    with torch.autocast("cuda", dtype=torch.float16):
                        replay = (model(image, text)[:, 0] >= 0).cpu().numpy()
                    for offset, mask in enumerate(replay):
                        saved = np.unpackbits(packed[start+offset], bitorder="little")[:224*224].reshape(224, 224)
                        differences = int(np.count_nonzero(mask != saved))
                        inference_different_pixels += differences
                        assert differences == 0, (run_name, int(selected[offset]), differences)
            del checkpoint, model
            torch.cuda.empty_cache()
        print(f"Verified {run_name}: {len(indices)} masks", flush=True)
    assert checks == 12678
    result = {"status": "passed", "verified_at": timestamp(), "masks_recomputed": checks,
              "maximum_metric_difference": metric_maximum, "full_inference_replayed": arguments.inference,
              "inference_different_pixels": inference_different_pixels if arguments.inference else None,
              "evaluation_identity": identity, "verifier_sha256": sha256(root / "verify_replay.py")}
    write_json(root / "checks" / ("replay_inference.json" if arguments.inference else "replay_metrics.json"), result)
    print(json.dumps({k: v for k, v in result.items() if k != "evaluation_identity"}), flush=True)


if __name__ == "__main__":
    main()

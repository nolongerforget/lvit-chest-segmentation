"""Evaluate all six frozen models once, with matched input modality at inference."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch

from common import seed_everything, sha256, timestamp, training_sources, write_json
from data import DataBank
from metrics import METRICS, segmentation_metrics
from model import PairedLViT
from session_control import pause_requested

ROOT = Path(__file__).resolve().parent


def verify_test_gate(root: Path) -> tuple[dict, dict]:
    required = ["formal_registration.json", "frozen_test_manifest.json"]
    if any(not (root/name).exists() for name in required):
        raise PermissionError("Test inference is locked until every formal run is completed and frozen")
    registered = json.loads((root / required[0]).read_text(encoding="utf-8"))
    frozen = json.loads((root / required[1]).read_text(encoding="utf-8"))
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    assert frozen["protocol_sha256"] == sha256(root / "protocol.json") == registered["protocol_sha256"]
    assert frozen["registration_sha256"] == sha256(root / "formal_registration.json")
    assert registered["sources"] == training_sources(root)
    expected = {(condition, seed) for condition in protocol["conditions"] for seed in protocol["formal"]["seeds"]}
    assert {(r["condition"], r["seed"]) for r in registered["runs"]} == expected
    assert len(registered["runs"]) == len(expected) == 6
    for config in registered["runs"]:
        run = root / config["run_dir"]
        summary = json.loads((run / "summary.json").read_text())
        assert summary["status"] == "complete" and summary["config"] == config
        assert config["min_epochs"] <= summary["epochs"] <= config["max_epochs"]
        assert 1 <= summary["best_epoch"] <= summary["epochs"]
        assert frozen["checkpoints"][config["run_dir"]+"/best.pt"] == sha256(run / "best.pt")
    audit = json.loads((root / "prepared/audit.json").read_text())
    verified_data = {}
    for name, expected_hash in audit["sha256"].items():
        if name.startswith("prepared/"):
            observed = sha256(root / name)
            assert expected_hash == observed, f"Prepared data changed: {name}"
            verified_data[name] = observed
    identity = {"checkpoints": frozen["checkpoints"], "registration_sha256": frozen["registration_sha256"],
                "data_sha256": verified_data, "code_sha256": {name: sha256(root / name) for name in
                 ["evaluate.py", "metrics.py", "evaluation_protocol.json"]}}
    return registered, identity


@torch.inference_mode()
def evaluate_run(config: dict, bank: DataBank, output: Path, identity: dict) -> dict:
    destination = output / f"{config['condition']}_s{config['seed']}"
    destination.mkdir(parents=True, exist_ok=True)
    completion = destination / "complete.json"
    if completion.exists():
        saved = json.loads(completion.read_text())
        assert saved["identity"] == identity
        for name, expected_hash in saved["outputs_sha256"].items():
            assert sha256(destination / name) == expected_hash, name
        return saved
    seed_everything(config["seed"])
    state = torch.load(ROOT / config["run_dir"] / "best.pt", map_location="cpu", weights_only=False)
    assert state["config"] == config
    model = PairedLViT().to("cuda", memory_format=torch.channels_last)
    model.load_state_dict(state["model"]); model.eval()
    indices, rows, masks = bank.indices("test"), [], []
    metadata = bank.rows.set_index("index")
    assert len(indices) == 2113 and metadata.group.nunique() == 474
    for start in range(0, len(indices), config["batch_size"]):
        selected = indices[start:start+config["batch_size"]]
        image, _, text = bank.batch(selected, config["condition"])
        with torch.autocast("cuda", dtype=torch.float16):
            predictions = (model(image, text)[:, 0] >= 0.0).cpu().numpy()
        for idx, prediction in zip(selected, predictions):
            r = metadata.loc[idx]
            truth = bank.masks[bank.positions[int(idx)]].astype(bool)
            values = segmentation_metrics(prediction, truth)
            rows.append({"condition": config["condition"], "seed": config["seed"],
                         "index": int(idx), "image_id": str(r.image_id), "group": str(r.group),
                         "patient_id": str(r.patient_id), "text_id": int(r.text_id),
                         "input_text_id": int(r.text_id) if config["condition"] == "paired" else 0,
                         "empty_prediction": not bool(prediction.any()), **values})
            masks.append(np.packbits(prediction.reshape(-1), bitorder="little"))
        if start % 400 == 0:
            write_json(output / "status.json", {"status": "evaluating", "condition": config["condition"],
                "seed": config["seed"], "images_scored": len(rows), "images_total": len(indices), "updated": timestamp()})
    table = pd.DataFrame(rows)
    table.to_csv(destination / "per_image.csv", index=False, float_format="%.15g")
    np.savez_compressed(destination / "predictions.npz", indices=indices,
                        packed_masks=np.asarray(masks, dtype=np.uint8), shape=np.asarray([224, 224]))
    means = table[list(METRICS)].mean().to_dict()
    group_means = table.groupby("group")[list(METRICS)].mean().mean().to_dict()
    result = {"status": "complete", "completed": timestamp(), "config": config,
              "selected_epoch": state["epoch"], "selected_validation": state["metrics"],
              "test_images": len(table), "test_groups": table.group.nunique(),
              "empty_predictions": int(table.empty_prediction.sum()),
              "image_metrics": means, "group_metrics": group_means, "identity": identity,
              "outputs_sha256": {name: sha256(destination / name) for name in ["per_image.csv", "predictions.npz"]}}
    write_json(completion, result)
    print(json.dumps({"condition": config["condition"], "seed": config["seed"], **means}), flush=True)
    del model, state
    torch.cuda.empty_cache()
    return result


def main() -> None:
    os.chdir(ROOT)
    registered, identity = verify_test_gate(ROOT)
    output = ROOT / "outcomes"
    output.mkdir(exist_ok=True)
    identity_path = output / "evaluation_identity.json"
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity, "Evaluation changed after test access"
    else:
        write_json(identity_path, identity)
    bank = DataBank(ROOT, testing=True)
    summaries = []
    for config in registered["runs"]:
        if pause_requested(ROOT):
            write_json(output / "status.json", {"status": "paused", "completed_runs": len(summaries), "updated": timestamp()})
            return
        summaries.append(evaluate_run(config, bank, output, identity))
    del bank
    table = pd.concat([pd.read_csv(output / f"{c['condition']}_s{c['seed']}" / "per_image.csv")
                       for c in registered["runs"]], ignore_index=True)
    assert len(table) == 12678 and not table.duplicated(["condition", "seed", "index"]).any()
    table.to_csv(output / "per_image.csv", index=False, float_format="%.15g")
    write_json(output / "evaluation_complete.json", {"status": "complete", "completed": timestamp(),
               "runs": len(summaries), "rows": len(table), "identity": identity,
               "per_image_sha256": sha256(output / "per_image.csv")})
    if (ROOT / "analyse.py").exists():
        subprocess.run([sys.executable, "-X", "utf8", "-u", "analyse.py"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

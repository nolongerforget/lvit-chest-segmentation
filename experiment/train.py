"""Train one registered comparison arm; no test pixels or test metrics accessible."""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import traceback
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch

from common import model_hash, save_torch, seed_everything, timestamp, training_sources, write_json
from data import DataBank, augment
from model import PairedLViT, segmentation_loss
from session_control import pause_requested, completed_by_protocol


@torch.inference_mode()
def validation(model: torch.nn.Module, bank: DataBank, condition: str, batch_size: int) -> tuple[dict, pd.DataFrame]:
    model.eval()
    indices = bank.indices("val")
    rows = []
    metadata = bank.rows.set_index("index")
    for start in range(0, len(indices), batch_size):
        selected = indices[start:start+batch_size]
        x, target, text = bank.batch(selected, condition)
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = model(x, text) >= 0.0
        truth = target.bool()
        intersection = (prediction & truth).sum((1, 2, 3)).float()
        sum_size = prediction.sum((1, 2, 3))+truth.sum((1, 2, 3))
        union = (prediction | truth).sum((1, 2, 3))
        dice = ((2*intersection+1e-6)/(sum_size+1e-6)).cpu().tolist()
        iou = ((intersection+1e-6)/(union+1e-6)).cpu().tolist()
        for idx, d, j in zip(selected, dice, iou):
            rows.append({"index": int(idx), "group": str(metadata.loc[idx, "group"]), "DSC": d, "IoU": j})
    table = pd.DataFrame(rows)
    grouped = table.groupby("group")[["DSC", "IoU"]].mean()
    metrics = {"val_image_DSC": float(table.DSC.mean()), "val_image_IoU": float(table.IoU.mean()),
               "val_group_DSC": float(grouped.DSC.mean()), "val_group_IoU": float(grouped.IoU.mean())}
    return metrics, table


def train(config_path: Path) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parent
    run = root / config["run_dir"]
    run.mkdir(parents=True, exist_ok=True)
    sources = training_sources(root)
    seed = int(config["seed"])
    seed_everything(seed)
    bank = DataBank(root)
    model = PairedLViT().to("cuda", memory_format=torch.channels_last)
    initial_state = model_hash(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5,
                                                        patience=8, threshold=1e-4, min_lr=3e-6)
    scaler = torch.amp.GradScaler("cuda")
    permutation_rng = np.random.default_rng(seed+173)
    augmentation_rng = torch.Generator(device="cuda").manual_seed(seed+509)
    history, best_score, best_epoch, elapsed_prior, start_epoch = [], -1.0, 0, 0.0, 1
    if (run / "last.pt").exists():
        saved = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        if saved["config"] != config or saved["sources"] != sources:
            raise RuntimeError("Resume rejected: configuration or training sources changed")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"]); scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        random.setstate(saved["python_rng"]); np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"]); torch.cuda.set_rng_state(saved["cuda_rng"])
        permutation_rng.bit_generator.state = saved["permutation_rng"]
        augmentation_rng.set_state(saved["augmentation_rng"])
        history = saved["history"]; best_score = saved["best_score"]; best_epoch = saved["best_epoch"]
        elapsed_prior = saved["elapsed_seconds"]; start_epoch = saved["epoch"]+1
        if saved["initial_state_sha256"] != initial_state:
            raise RuntimeError("Initialization changed on resume")
        del saved
    write_json(run / "provenance.json", {"config": config, "sources": sources,
               "initial_state_sha256": initial_state, "torch": torch.__version__,
               "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(), "started_or_resumed": timestamp()})
    train_indices = bank.indices("train")
    started = time.perf_counter()
    stop_reason = "maximum_epochs"
    epoch_range = range(start_epoch, config["max_epochs"]+1)
    if completed_by_protocol(history, config, best_epoch):
        stop_reason = "validation_plateau"
        epoch_range = ()
    for epoch in epoch_range:
        model.train(); total_loss, processed = 0.0, 0
        order = permutation_rng.permutation(train_indices)
        microbatch, effective = int(config["batch_size"]), int(config["effective_batch_size"])
        epoch_start = time.perf_counter()
        skipped_updates, update_count = 0, 0
        for window_start in range(0, len(order), effective):
            window = order[window_start:window_start+effective]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(window), microbatch):
                ids = window[offset:offset+microbatch]
                image, target, text = bank.batch(ids, config["condition"])
                image = augment(image, augmentation_rng)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(image, text)
                    loss = segmentation_loss(logits, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss in epoch {epoch}, index {window_start+offset}")
                scaler.scale(loss*len(ids)/len(window)).backward()
                total_loss += float(loss.detach())*len(ids)
                processed += len(ids)
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer); scaler.update()
            skipped_updates += int(scaler.get_scale() < scale_before)
            update_count += 1
            if update_count % 50 == 0 or processed == len(order):
                write_json(run / "status.json", {"status": "training", "updated": timestamp(),
                    "epoch": epoch, "max_epochs": config["max_epochs"], "processed_images": processed,
                    "training_images": len(order), "best_epoch": best_epoch, "best_val_group_DSC": best_score,
                    "condition": config["condition"], "seed": seed, "pid": os.getpid(),
                    "elapsed_seconds": elapsed_prior+time.perf_counter()-started})
        if skipped_updates > max(3, update_count*0.05):
            raise FloatingPointError(f"Too many AMP skipped updates: {skipped_updates}/{update_count}")
        metrics, val_table = validation(model, bank, config["condition"], microbatch)
        row = {"epoch": epoch, "train_loss": total_loss/processed,
               "learning_rate": optimizer.param_groups[0]["lr"], **metrics,
               "epoch_seconds": time.perf_counter()-epoch_start, "skipped_updates": skipped_updates}
        history.append(row)
        score = metrics["val_group_DSC"]
        if score > best_score:
            best_score, best_epoch = score, epoch
            save_torch(run / "best.pt", {"model": model.state_dict(), "config": config,
                 "epoch": epoch, "metrics": metrics, "sources": sources, "initial_state_sha256": initial_state})
            val_table.to_csv(run / "best_validation.csv", index=False)
        scheduler.step(score)
        elapsed = elapsed_prior+time.perf_counter()-started
        save_torch(run / "last.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "config": config,
            "sources": sources, "epoch": epoch, "history": history, "best_score": best_score,
            "best_epoch": best_epoch, "elapsed_seconds": elapsed, "initial_state_sha256": initial_state,
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
            "permutation_rng": permutation_rng.bit_generator.state,
            "augmentation_rng": augmentation_rng.get_state()})
        pd.DataFrame(history).to_csv(run / "history.csv", index=False)
        print(json.dumps({"run": config["run_dir"], **row, "best_epoch": best_epoch}), flush=True)
        if epoch >= config["min_epochs"] and epoch-best_epoch >= config["early_stop_patience"]:
            stop_reason = "validation_plateau"
            break
        if epoch < config["max_epochs"] and pause_requested(root):
            write_json(run / "status.json", {"status": "paused", "reason": "session_budget_or_user_pause",
                "updated": timestamp(), "epoch": epoch, "max_epochs": config["max_epochs"],
                "best_epoch": best_epoch, "best_val_group_DSC": best_score, "config": config,
                "elapsed_seconds": elapsed_prior+time.perf_counter()-started})
            return
    if not history:
        raise RuntimeError("No training history")
    summary = {"status": "complete", "completed": timestamp(), "config": config,
               "epochs": history[-1]["epoch"], "stop_reason": stop_reason, "best_epoch": best_epoch,
               "best_val_group_DSC": best_score, "elapsed_seconds": elapsed_prior+time.perf_counter()-started,
               "initial_state_sha256": initial_state}
    write_json(run / "summary.json", summary); write_json(run / "status.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        train(arguments.config)
    except BaseException as exc:
        config = json.loads(arguments.config.read_text(encoding="utf-8"))
        write_json(Path(config["run_dir"]) / "failure.json", {"failed": timestamp(), "error": repr(exc), "traceback": traceback.format_exc()})
        raise

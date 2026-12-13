"""Independent GPU jobs, fixed scientific protocol, recoverable Kaggle sessions."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from common import sha256, timestamp, training_sources, write_json
from session_control import pause_requested

ROOT = Path(__file__).resolve().parent


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def status(state: str, phase: str, **extra) -> None:
    write_json(ROOT / "pipeline_status.json", {"status": state, "phase": phase,
               "updated": timestamp(), "pid": os.getpid(), **extra})


def pilot_configs(protocol: dict) -> list[dict]:
    return [dict(batch_size=protocol["batch_size"], effective_batch_size=protocol["effective_batch_size"],
            seed=protocol["pilot"]["seed"], condition=condition, learning_rate=lr,
            max_epochs=protocol["pilot"]["max_epochs"], min_epochs=protocol["pilot"]["max_epochs"],
            early_stop_patience=1000, run_dir=f"runs/pilot/lr{lr:g}_{condition}_s{protocol['pilot']['seed']}")
            for lr in protocol["pilot"]["learning_rates"] for condition in protocol["conditions"]]


def choose_rate(protocol: dict, summaries: list[dict]) -> dict:
    candidates = []
    for lr in protocol["pilot"]["learning_rates"]:
        pair = [s for s in summaries if s["config"]["learning_rate"] == lr]
        assert len(pair) == 2 and {s["config"]["condition"] for s in pair} == set(protocol["conditions"])
        assert len({s["initial_state_sha256"] for s in pair}) == 1
        candidates.append({"learning_rate": lr, "both_arm_mean_validation_DSC":
                           sum(s["best_val_group_DSC"] for s in pair)/2})
    return {"selected": max(candidates, key=lambda item: item["both_arm_mean_validation_DSC"]),
            "candidates": candidates, "criterion": protocol["pilot"]["selection"], "test_performance_used": False}


def formal_configs(protocol: dict, lr: float) -> list[dict]:
    return [dict(batch_size=protocol["batch_size"], effective_batch_size=protocol["effective_batch_size"],
            seed=seed, condition=condition, learning_rate=lr, max_epochs=protocol["formal"]["max_epochs"],
            min_epochs=protocol["formal"]["min_epochs"], early_stop_patience=protocol["formal"]["early_stop_patience"],
            run_dir=f"runs/formal/{condition}_s{seed}")
            for seed in protocol["formal"]["seeds"] for condition in protocol["conditions"]]


def completed(config: dict, sources: dict) -> dict | None:
    run = ROOT / config["run_dir"]
    path = run / "summary.json"
    if not path.exists():
        return None
    saved = read(path)
    if saved["status"] != "complete" or saved["config"] != config:
        raise RuntimeError(f"Changed completed configuration: {run}")
    if read(run / "provenance.json")["sources"] != sources or not (run / "best.pt").is_file():
        raise RuntimeError(f"Missing checkpoint or changed sources: {run}")
    return saved


def run_stage(configurations: list[dict], phase: str, gpu_ids: list[str], sources: dict,
              *, worker_script: str = "train.py", poll_seconds: float = 15) -> list[dict] | None:
    pending, summaries, active = [], {}, {}
    for config in configurations:
        run = ROOT / config["run_dir"]
        run.mkdir(parents=True, exist_ok=True)
        path = run / "config.json"
        if path.exists() and read(path) != config:
            raise RuntimeError(f"Changed configuration: {path}")
        write_json(path, config)
        done = completed(config, sources)
        if done:
            summaries[config["run_dir"]] = done
        else:
            pending.append(config)
    paused, failure = False, None
    try:
        while pending or active:
            paused = paused or pause_requested(ROOT)
            for gpu in gpu_ids:
                if paused or failure or not pending:
                    break
                if gpu in active:
                    continue
                config = pending.pop(0)
                run = ROOT / config["run_dir"]
                output = (run / "console.log").open("a", encoding="utf-8")
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES=gpu, CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1")
                env.pop("PYTHONHOME", None); env.pop("PYTHONPATH", None)
                command = [sys.executable, "-X", "utf8", "-u", worker_script, "--config", str(run / "config.json")]
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
                active[gpu] = (process, output, config)
                print(f"GPU {gpu}: {config['run_dir']}", flush=True)
            for gpu, (process, output, config) in list(active.items()):
                result = process.poll()
                if result is None:
                    continue
                output.close(); del active[gpu]
                if result:
                    failure = f"{config['run_dir']} failed with exit {result}; inspect its console.log"
                    (ROOT / "PAUSE_REQUESTED").touch()
                    paused = True
                else:
                    done = completed(config, sources)
                    if done:
                        summaries[config["run_dir"]] = done
                    else:
                        state = read(ROOT / config["run_dir"] / "status.json")
                        if state["status"] != "paused":
                            raise RuntimeError(f"Worker exited without completion or pause: {config['run_dir']}")
                        paused = True
            status("pausing" if paused and active else "running", phase,
                   completed_runs=len(summaries), phase_total_runs=len(configurations),
                   active={gpu: config["run_dir"] for gpu, (_, _, config) in active.items()})
            if not active and (paused or failure):
                break
            if pending or active:
                time.sleep(poll_seconds)
    except BaseException:
        (ROOT / "PAUSE_REQUESTED").touch()
        for process, output, _ in active.values():
            try:
                process.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                process.terminate(); process.wait(timeout=30)
            output.close()
        raise
    if failure:
        raise RuntimeError(failure)
    if len(summaries) != len(configurations):
        status("paused", phase, completed_runs=len(summaries), phase_total_runs=len(configurations))
        return None
    return [summaries[c["run_dir"]] for c in configurations]


def environment(gpu_limit: int) -> list[str]:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Select a Kaggle GPU accelerator before running this experiment")
    count = min(gpu_limit, torch.cuda.device_count())
    names = [torch.cuda.get_device_name(i) for i in range(count)]
    if len(set(names)) != 1:
        raise RuntimeError("Use identical GPU models for both comparison arms")
    packages = {name: importlib.metadata.version(name) for name in
                ["torch", "torchvision", "numpy", "pandas", "scipy", "timm", "transformers"]}
    fingerprint = {"packages": packages, "cuda_runtime": torch.version.cuda,
                   "cudnn": torch.backends.cudnn.version(), "gpu_model": names[0], "python_minor": list(sys.version_info[:2])}
    lock = ROOT / "runtime_fingerprint.json"
    if lock.exists() and read(lock) != fingerprint:
        raise RuntimeError("Resume GPU/runtime differs from the first session; select the same accelerator and use the pinned dependencies")
    write_json(lock, fingerprint)
    write_json(ROOT / "session_environments" / (datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + ".json"),
               {**fingerprint, "visible_gpu_names": names, "python": sys.version,
                "nvidia_smi": subprocess.check_output(["nvidia-smi"], text=True)})
    return [str(index) for index in range(count)]


def main(gpu_limit: int, deadline: float) -> None:
    os.chdir(ROOT)
    os.environ["LVIT_SESSION_DEADLINE"] = str(deadline)
    pause_flag = ROOT / "PAUSE_REQUESTED"
    if pause_flag.exists():
        pause_flag.unlink()  # Only this runtime's generated control flag.
    def request_stop(signum, frame):
        pause_flag.touch()
        print("Pause requested; waiting for active runs to save their next epoch checkpoint.", flush=True)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    gpu_ids = environment(gpu_limit)
    protocol, sources = read(ROOT / "protocol.json"), training_sources(ROOT)
    for relative, expected in read(ROOT / "data_identity.json").items():
        assert sha256(ROOT / relative) == expected, f"Data identity changed: {relative}"
    for script in ["verify_metrics.py", "verify_analysis.py", "verify_resume.py"]:
        # The test gate must be closed only during the original preflight.
        target = ROOT / "checks" / {"verify_metrics.py": "metrics.json", "verify_analysis.py": "analysis.json", "verify_resume.py": "resume.json"}[script]
        if not target.exists():
            check_env = os.environ.copy(); check_env["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]
            check_env.pop("LVIT_SESSION_DEADLINE", None)
            subprocess.run([sys.executable, "-X", "utf8", script], cwd=ROOT, env=check_env, check=True)
        if read(target).get("status") != "passed":
            raise RuntimeError(f"Preflight did not pass: {target.name}")
    pilots = run_stage(pilot_configs(protocol), "pilot", gpu_ids, sources)
    if pilots is None:
        return
    selection = choose_rate(protocol, pilots)
    write_json(ROOT / "pilot_selection.json", selection)
    configurations = formal_configs(protocol, selection["selected"]["learning_rate"])
    registration = {"protocol_sha256": sha256(ROOT / "protocol.json"), "sources": sources,
                    "runs": configurations, "selection": selection}
    path = ROOT / "formal_registration.json"
    if path.exists() and read(path) != registration:
        raise RuntimeError("Formal registration changed")
    write_json(path, registration)
    summaries = run_stage(configurations, "formal", gpu_ids, sources)
    if summaries is None:
        return
    for seed in protocol["formal"]["seeds"]:
        assert len({s["initial_state_sha256"] for s in summaries if s["config"]["seed"] == seed}) == 1
    checkpoints = {c["run_dir"] + "/best.pt": sha256(ROOT / c["run_dir"] / "best.pt") for c in configurations}
    frozen_path = ROOT / "frozen_test_manifest.json"
    stable = {"protocol_sha256": sha256(ROOT / "protocol.json"),
              "registration_sha256": sha256(path), "checkpoints": checkpoints}
    if frozen_path.exists():
        assert all(read(frozen_path)[key] == value for key, value in stable.items())
    else:
        write_json(frozen_path, {"frozen_at": timestamp(), **stable})
    test_env = os.environ.copy(); test_env["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]
    evaluation_path = ROOT / "outcomes/evaluation_complete.json"
    analysis_path = ROOT / "analysis-output/provenance.json"
    if not evaluation_path.exists() or not analysis_path.exists():
        if pause_requested(ROOT):
            status("paused", "ready_for_test", formal_runs=6)
            return
        status("running", "evaluation", formal_runs=6)
        subprocess.run([sys.executable, "-X", "utf8", "-u", "evaluate.py"], cwd=ROOT, env=test_env, check=True)
        if not evaluation_path.exists() or not analysis_path.exists():
            status("paused", "evaluation", formal_runs=6)
            return
    evaluation, analysis = read(evaluation_path), read(analysis_path)
    assert evaluation["status"] == analysis["status"] == "complete"
    assert analysis["evaluation_sha256"] == sha256(evaluation_path)
    assert evaluation["per_image_sha256"] == sha256(ROOT / "outcomes/per_image.csv")
    for relative, expected in analysis["output_sha256"].items():
        assert sha256(ROOT / "analysis-output" / relative) == expected
    replay_path = ROOT / "checks/replay_inference.json"
    if not replay_path.exists():
        if pause_requested(ROOT) or deadline-time.time() < 900:
            status("paused", "verification_pending", formal_runs=6)
            return
        status("running", "inference_replay", formal_runs=6)
        subprocess.run([sys.executable, "-X", "utf8", "-u", "verify_replay.py", "--inference"],
                       cwd=ROOT, env=test_env, check=True)
    replay = read(replay_path)
    assert replay["status"] == "passed" and replay["full_inference_replayed"]
    assert replay["masks_recomputed"] == 12678 and replay["inference_different_pixels"] == 0
    assert replay["evaluation_identity"] == evaluation["identity"]
    assert replay["verifier_sha256"] == sha256(ROOT / "verify_replay.py")
    status("complete", "experiment_complete", formal_runs=6, test_images=2113, predictions_verified=12678)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-limit", type=int, choices=[1, 2], default=2)
    parser.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    import fcntl  # Kaggle/Linux process lock; the local Windows queue is never imported.
    with (ROOT / "cloud_pipeline.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another full-experiment pipeline is already running")
        try:
            main(args.gpu_limit, args.deadline)
        except BaseException as error:
            write_json(ROOT / "pipeline_failure.json", {"failed": timestamp(), "error": repr(error), "traceback": traceback.format_exc()})
            status("failed", "inspect_logs", error=str(error))
            raise

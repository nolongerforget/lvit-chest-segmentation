"""Download the original public assets and rebuild the locked experiment inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def download(asset: dict, destination: Path) -> None:
    if destination.is_file() and sha256(destination) == asset["sha256"]:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".download")
    for attempt in range(3):
        try:
            print(f"Downloading {destination.name} (attempt {attempt+1}/3)", flush=True)
            if "drive_id" in asset:
                import gdown
                result = gdown.download(id=asset["drive_id"], output=str(temporary), quiet=False,
                                        use_cookies=False, timeout=(20, 120))
                if result is None:
                    raise RuntimeError(f"Public Google Drive download failed: {destination.name}")
            else:
                request = urllib.request.Request(asset["url"], headers={"User-Agent": "LViT-Course-Reproduction/1.0"})
                with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
                    shutil.copyfileobj(response, output, length=4 * 1024 * 1024)
            actual = sha256(temporary)
            if actual != asset["sha256"]:
                raise RuntimeError(f"Source file hash changed: {destination.name}: {actual}")
            os.replace(temporary, destination)
            return
        except Exception as error:
            if attempt == 2:
                raise RuntimeError(f"Cannot download verified public asset {destination.name}; enable Internet and retain the error log") from error
            print(f"Download retry: {error}", flush=True)
            time.sleep(3 * (attempt+1))


def rebuild(root: Path, *, download_assets: bool = True) -> dict:
    spec = read_json(root / "online_assets.json")
    for relative, asset in spec["downloads"].items():
        destination = root / relative
        if download_assets:
            download(asset, destination)
        if not destination.is_file() or sha256(destination) != asset["sha256"]:
            raise RuntimeError(f"Verified input missing: {relative}")

    expected_files = spec["prepared_sha256"]
    if not all((root / p).is_file() and sha256(root / p) == h for p, h in expected_files.items()):
        print("Rebuilding image/mask arrays, author report pairs and patient/duplicate groups...", flush=True)
        subprocess.run([sys.executable, "-X", "utf8", "-u", "prepare.py"], cwd=root, check=True)
    for relative, expected in expected_files.items():
        if sha256(root / relative) != expected:
            raise RuntimeError(f"Rebuilt data differs from the registered experiment: {relative}")
    audit = read_json(root / "prepared/audit.json")
    counts = {"train": 5741, "val": 1403, "test": 2113, "excluded_cross_test_group": 1}
    assert audit["new_splits"] == counts and audit["author_text_matches"] == 9258
    assert audit["groups_per_split"]["test"] == 474
    result = {"status": "passed", "image_mask_text_pairs": audit["author_text_matches"],
              "counts": counts, "prepared_files_checked": expected_files,
              "fixed_split_matches_local": True, "raw_asset_hashes_checked": len(spec["downloads"])}
    (root / "checks").mkdir(exist_ok=True)
    (root / "checks/data_preparation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def encode_or_verify(root: Path) -> dict:
    import numpy as np
    identity_path = root / "data_identity.json"
    if identity_path.exists():
        identity = read_json(identity_path)
        for relative, expected in identity.items():
            if not (root / relative).is_file() or sha256(root / relative) != expected:
                raise RuntimeError(f"Resume data/features changed: {relative}; use the original resume archive")
        return identity
    if (root / "runs").exists() and any((root / "runs").rglob("last.pt")):
        raise RuntimeError("Resume checkpoint exists without its original data/text identity")
    for relative, asset in read_json(root / "online_assets.json")["bert_downloads"].items():
        download(asset, root / relative)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    subprocess.run([sys.executable, "-X", "utf8", "-u", "encode_text.py"], cwd=root, env=env, check=True)
    embedding = np.load(root / "text/bert.npy", mmap_mode="r")
    assert embedding.shape == (395, 64, 768) and embedding.dtype == np.float32
    assert np.isfinite(embedding).all()
    files = list(read_json(root / "online_assets.json")["prepared_sha256"])
    files += ["text/bert.npy", "text/valid.npy", "text/encoding.json"]
    identity = {relative: sha256(root / relative) for relative in files}
    identity_path.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    return identity


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--offline", action="store_true", help="For local verification using already verified raw files")
    args = parser.parse_args()
    os.chdir(ROOT)
    print(json.dumps(rebuild(ROOT, download_assets=not args.offline), indent=2), flush=True)
    if not args.data_only:
        encode_or_verify(ROOT)
        print("Frozen BERT features and experiment data identity are ready", flush=True)

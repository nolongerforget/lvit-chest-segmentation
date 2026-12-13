"""Hash-verified experiment snapshots for Kaggle Save Version / Add Input."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import zipfile

PROJECT_ID = "lvit-qata-full-v1"


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def safe_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not relative or not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError(f"Unsafe archive entry: {relative}")
    return path


def discover_resume(input_root: Path, override: str = "") -> Path | None:
    if override:
        path = Path(override)
        if not path.exists():
            raise FileNotFoundError(f"RESUME_FROM does not exist: {path}")
        return path
    candidates = sorted(Path(input_root).rglob("lvit_full_resume.zip"))
    if not candidates:
        candidates = [p.parent for p in Path(input_root).rglob("RESUME_MANIFEST.json")]
    if len(candidates) > 1:
        raise RuntimeError("Multiple previous outputs found. Set RESUME_FROM to one exact path:\n" + "\n".join(map(str, candidates)))
    return candidates[0] if candidates else None


def restore_snapshot(source: Path, root: Path) -> dict:
    pending = root / ".restore-pending"
    is_directory = source.is_dir()
    archive = None if is_directory else zipfile.ZipFile(source)
    try:
        if archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise RuntimeError("Duplicate paths in resume archive")
            manifest_names = [n for n in names if n == "RESUME_MANIFEST.json"]
            if len(manifest_names) != 1:
                raise RuntimeError("Not an LViT full-experiment resume archive")
            for member in archive.infolist():
                safe_path(root, member.filename)
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise RuntimeError("Symlink in resume archive")
            manifest = json.loads(archive.read("RESUME_MANIFEST.json"))
        else:
            manifest = json.loads((source / "RESUME_MANIFEST.json").read_text(encoding="utf-8"))
        if manifest["project_id"] != PROJECT_ID:
            raise RuntimeError("Wrong project snapshot")
        if manifest["source_manifest_sha256"] != sha256(root / "SOURCE_MANIFEST.json"):
            raise RuntimeError("Notebook source differs from this saved experiment; resume with the original Notebook version")
        if archive and set(archive.namelist()) != set(manifest["sha256"]) | {"RESUME_MANIFEST.json"}:
            raise RuntimeError("Unlisted file in resume archive")
        snapshot_id = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()
        if pending.is_file():
            if pending.read_text(encoding="ascii") != snapshot_id:
                raise RuntimeError("A previous restore was interrupted. Attach the same saved version to finish it")
        else:
            if (root / "data_identity.json").exists() or any((root / "runs").rglob("*.pt")):
                raise RuntimeError("Current working directory already contains an experiment")
            pending_tmp = pending.with_suffix(".tmp")
            pending_tmp.write_text(snapshot_id, encoding="ascii")
            os.replace(pending_tmp, pending)
        for relative, expected in manifest["sha256"].items():
            destination = safe_path(root, relative)
            if destination.is_file():
                if sha256(destination) == expected:
                    continue
                raise RuntimeError(f"Refusing to overwrite a different existing file: {relative}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".restore")
            if archive:
                with archive.open(relative) as data, temporary.open("wb") as output:
                    shutil.copyfileobj(data, output, length=4 * 1024 * 1024)
            else:
                source_path = safe_path(source, relative)
                if source_path.is_symlink():
                    raise RuntimeError("Symlink in snapshot directory")
                shutil.copyfile(source_path, temporary)
            if sha256(temporary) != expected:
                raise RuntimeError(f"Corrupt resume file: {relative}")
            os.replace(temporary, destination)
        pending.unlink()
        print(f"Restored and verified {len(manifest['sha256'])} files from {source}", flush=True)
        return manifest
    finally:
        if archive:
            archive.close()


def _export_snapshot(root: Path, destination: Path) -> dict:
    selected = []
    allowed_dirs = {"reference_sources", "prepared", "text", "runs", "outcomes", "analysis-output", "checks", "session_environments"}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(root)
        if "__pycache__" in relative.parts or path.suffix in {".tmp", ".download", ".restore"}:
            continue
        if len(relative.parts) == 1:
            if path.suffix not in {".py", ".json", ".md", ".txt", ".log"}:
                continue
        elif relative.parts[0] not in allowed_dirs:
            continue
        if relative.parts[0] == "prepared" and path.name in {"images.npy", "masks.npy"}:
            continue  # Rebuild from the pinned public source next session.
        if relative.parts[0] == "checks" and path.suffix == ".pt":
            continue  # Tiny preflight checkpoints are not formal experiment models.
        if path.name == "last.pt" and (path.parent / "summary.json").is_file():
            summary = json.loads((path.parent / "summary.json").read_text(encoding="utf-8"))
            if summary.get("status") == "complete":
                continue  # Completed runs need best.pt; unfinished runs retain last.pt.
        selected.append(path)
    state_path = root / "pipeline_status.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"status": "not_started"}
    manifest = {
        "project_id": PROJECT_ID, "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest_sha256": sha256(root / "SOURCE_MANIFEST.json"),
        "pipeline_state": state,
        "sha256": {path.relative_to(root).as_posix(): sha256(path) for path in selected},
        "omitted": "Raw image archive, prepared image/mask arrays and downloaded BERT weights can be fetched again. Original encoded BERT features and unfinished optimizer/RNG checkpoints ARE included.",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    required = sum(path.stat().st_size for path in selected)
    if shutil.disk_usage(destination.parent).free < required + 256 * 1024**2:
        raise RuntimeError("Insufficient space to safely export the resume archive; preserve the working directory")
    temporary = destination.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        archive.writestr("RESUME_MANIFEST.json", json.dumps(manifest, indent=2, ensure_ascii=False))
        for path in selected:
            archive.write(path, path.relative_to(root).as_posix())
    with zipfile.ZipFile(temporary) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"Export CRC validation failed: {bad}")
    os.replace(temporary, destination)
    info = {"archive": destination.name, "bytes": destination.stat().st_size,
            "sha256": sha256(destination), "files": len(selected), "pipeline_state": state}
    destination.with_suffix(".json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


def export_snapshot(root: Path, destination: Path) -> dict:
    if os.name == "nt":
        return _export_snapshot(root, destination)  # Local archive unit checks only.
    import fcntl
    with (root / "cloud_pipeline.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A pipeline is still writing checkpoints; wait before exporting")
        return _export_snapshot(root, destination)

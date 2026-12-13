"""Audit public QaTa image/mask mirror against the LViT authors' own text files."""
from __future__ import annotations

import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Components:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, x: int, y: int) -> None:
        a, b = self.find(x), self.find(y)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def main() -> None:
    out = Path("prepared")
    out.mkdir(exist_ok=True)
    descriptions: dict[str, str] = {}
    original_roles: dict[str, str] = {}
    for file in ["Train_Val_text_for_Covid19.xlsx", "Test_text_for_Covid19.xlsx"]:
        frame = pd.read_excel(Path("raw/text") / file)
        for row in frame.itertuples(index=False):
            image, text = str(row.Image).strip(), str(row.Description).strip()
            assert image not in descriptions and text and text != "nan"
            descriptions[image] = text
            if file.startswith("Test"):
                original_roles[image] = "test"
    for split, file in [("train", "Train_ID_for_Covid19.xlsx"), ("val", "Val_ID_for_Covid19.xlsx")]:
        for name in pd.read_excel(Path("raw/text") / file).Image:
            image = str(name).strip()
            assert image not in original_roles
            original_roles[image] = split
    assert len(descriptions) == len(original_roles) == 9258
    records, duplicate_edges = [], []
    with ZipFile("raw/QaTa-COV19-mirror.zip") as archive:
        entries = sorted(n for n in archive.namelist() if "/img/" in n and n.lower().endswith(".png"))
        assert len(entries) == 9258
        images = np.lib.format.open_memmap(out / "images.npy", mode="w+", dtype="uint8", shape=(9258, 224, 224))
        masks = np.lib.format.open_memmap(out / "masks.npy", mode="w+", dtype="uint8", shape=(9258, 224, 224))
        hashes = np.empty(9258, dtype=np.uint64)
        for i, entry in enumerate(entries):
            name = Path(entry).name
            image = np.asarray(Image.open(io.BytesIO(archive.read(entry))).convert("L"))
            mask_entry = entry.replace("/img/", "/label/")
            mask = np.asarray(Image.open(io.BytesIO(archive.read(mask_entry))).convert("L"))
            assert image.shape == mask.shape == (224, 224), name
            assert name in descriptions and name in original_roles, name
            source_split = entry.split("/")[1].split("_")[0].lower()
            assert source_split == original_roles[name], name
            images[i] = image
            masks[i] = mask > 0
            small = np.asarray(Image.fromarray(image).resize((32, 32), Image.Resampling.BILINEAR)).astype(np.float32)
            frequency = dctn(small, norm="ortho")[:8, :8].flatten()
            bits = frequency > np.median(frequency[1:])
            bits[0] = False
            hashes[i] = np.packbits(bits).view(np.uint64)[0]
            patient = re.search(r"sub-(S\d+)_", name)
            records.append(dict(index=i, image_id=name, original_split=source_split,
                                patient_id=patient.group(1) if patient else "",
                                patient_known=bool(patient), report=descriptions[name],
                                image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                                mask_sha256=hashlib.sha256((mask > 0).tobytes()).hexdigest(),
                                foreground_pixels=int((mask > 0).sum())))
        images.flush()
        masks.flush()
    frame = pd.DataFrame(records)
    assert frame.image_id.is_unique
    components = Components(len(frame))
    for _, ids in frame[frame.patient_known].groupby("patient_id").groups.items():
        ids = list(ids)
        for other in ids[1:]:
            components.join(ids[0], other)
    exact_groups = 0
    for _, ids in frame.groupby("image_sha256").groups.items():
        ids = list(ids)
        if len(ids) > 1:
            exact_groups += 1
        for other in ids[1:]:
            components.join(ids[0], other)
            duplicate_edges.append(dict(a=ids[0], b=other, kind="exact", correlation=1., normalized_mae=0.))
    # Image-only duplicate screen, fixed before looking at any model results.
    for start in range(0, len(frame), 256):
        distances = np.bitwise_count(hashes[start:start + 256, None] ^ hashes[None, :])
        rows, columns = np.where(distances <= 4)
        for row, b in zip(rows, columns):
            a = start + int(row)
            b = int(b)
            if b <= a or frame.iloc[a].image_sha256 == frame.iloc[b].image_sha256:
                continue
            x, y = images[a].astype(np.float32) / 255., images[b].astype(np.float32) / 255.
            xc, yc = x - x.mean(), y - y.mean()
            correlation = float((xc * yc).sum() / max(float(np.sqrt((xc * xc).sum() * (yc * yc).sum())), 1e-8))
            mae = float(np.abs(x - y).mean())
            if correlation >= 0.999 and mae <= 0.01:
                components.join(a, b)
                duplicate_edges.append(dict(a=a, b=b, kind="near", correlation=correlation, normalized_mae=mae))
    frame["group"] = [f"g{components.find(i):05d}" for i in range(len(frame))]
    test_groups = set(frame.loc[frame.original_split.eq("test"), "group"])
    excluded = frame.original_split.ne("test") & frame.group.isin(test_groups)
    remaining = frame[~excluded & frame.original_split.ne("test")]
    groups = np.array(sorted(remaining.group.unique()))
    rng = np.random.default_rng(20261209)
    order = rng.permutation(groups)
    val_groups = set(order[:round(len(order) * 0.2)])
    frame["split"] = "train"
    frame.loc[frame.group.isin(val_groups), "split"] = "val"
    frame.loc[excluded, "split"] = "excluded_cross_test_group"
    frame.loc[frame.original_split.eq("test"), "split"] = "test"
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(frame.loc[frame.split.eq(a), "group"]) & set(frame.loc[frame.split.eq(b), "group"])
    original_patient_roles = frame[frame.patient_known].groupby("patient_id").original_split.nunique()
    texts = ["A chest X-ray image."] + sorted(set(descriptions.values()))
    text_lookup = {t: i for i, t in enumerate(texts)}
    frame["text_id"] = frame.report.map(text_lookup)
    frame.to_csv(out / "manifest.csv", index=False, lineterminator="\r\n")
    pd.DataFrame(duplicate_edges).to_csv(out / "duplicate_pairs.csv", index=False, lineterminator="\r\n")
    (out / "texts.json").write_text(json.dumps(texts, ensure_ascii=False, indent=2), encoding="utf-8", newline="\r\n")
    audit = {"images":len(frame), "author_text_matches":len(frame), "source_image_splits":dict(Counter(frame.original_split)),
             "new_splits":dict(Counter(frame.split)), "groups_per_split":frame.groupby("split").group.nunique().to_dict(),
             "known_patients_crossing_original_splits":int((original_patient_roles > 1).sum()),
             "exact_duplicate_groups":exact_groups, "duplicate_edges":len(duplicate_edges),
             "excluded_development_images_linked_to_test":int(excluded.sum()),
             "empty_masks":int(frame.foreground_pixels.eq(0).sum()), "unique_reports":len(texts)-1,
             "split_seed":20261209, "duplicate_rule":"64-bit pHash distance <=4, full-image correlation >=0.999 and MAE/255<=0.01; exact pixel hashes also linked",
             "limitation":"covid_* filenames do not supply patient IDs; group isolation is proven only for known IDs and detected image duplicates.",
             "text_origin":"LViT authors' professional-assisted structured annotations, checked against masks; not original clinical free-text reports.",
             "sha256":{str(p).replace('\\','/'):sha(p) for p in [Path('raw/QaTa-COV19-mirror.zip'),out/'images.npy',out/'masks.npy',out/'manifest.csv',out/'texts.json']}}
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8", newline="\r\n")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()

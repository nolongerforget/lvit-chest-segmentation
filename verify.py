"""Check the embedded Kaggle source and reproduce both summary tables offline."""
import base64
import csv
import hashlib
import io
import json
import math
import re
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT / "experiment"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_notebook():
    nb = json.loads((ROOT / "LViT_QaTa.ipynb").read_text(encoding="utf8"))
    for index, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            assert not cell["outputs"] and cell["execution_count"] is None
            compile("".join(cell["source"]), f"notebook:{index}", "exec")
    loader = "".join(nb["cells"][2]["source"])
    payload = base64.b64decode(re.search(r'^SOURCE_ZIP_BASE64 = "([^"]+)"', loader, re.M)[1], validate=True)
    assert digest(payload) == re.search(r'^SOURCE_ZIP_SHA256 = "([a-f0-9]+)"', loader, re.M)[1]
    with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
        data = bundle.read("SOURCE_MANIFEST.json")
        assert data == (EXPERIMENT / "SOURCE_MANIFEST.json").read_bytes()
        hashes = json.loads(data)["sha256"]
        assert set(bundle.namelist()) == set(hashes) | {"SOURCE_MANIFEST.json"}
        assert len(bundle.namelist()) == len(hashes) + 1
        for name, expected in hashes.items():
            path = (EXPERIMENT / name).resolve()
            assert path.is_relative_to(EXPERIMENT)
            content = bundle.read(name)
            assert digest(content) == expected and path.read_bytes() == content, name
            if name.endswith(".py"):
                compile(content, name, "exec")
    print(f"Notebook and {len(hashes)} experiment files match.")


def summarize():
    with (ROOT / "results/runs.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    readme = (ROOT / "README.md").read_text(encoding="utf8")
    assert len(rows) == 12
    for platform, display in (("T4", "Kaggle 主实验"), ("RTX3050Ti", "RTX 3050 Ti 复验")):
        means = []
        for arm, label in (("neutral", "固定句"), ("paired", "病例描述")):
            subset = [r for r in rows if r["platform"] == platform and r["condition"] == arm]
            assert sorted(int(r["seed"]) for r in subset) == [17, 29, 43]
            cells = [display, label]
            for metric, places in (("DSC", 4), ("IoU", 4), ("95HD", 2), ("ASD", 2)):
                values = [float(row[metric]) for row in subset]
                assert all(math.isfinite(x) and x >= 0 for x in values)
                mean, sd = statistics.mean(values), statistics.stdev(values)
                cells.append(f"{mean:.{places}f} ± {sd:.{places}f}")
                if metric == "DSC":
                    means.append(mean)
            line = "| " + " | ".join(cells) + " |"
            assert line in readme, line
            print(line)
        gain = 100 * (means[1] - means[0])
        assert f"{gain:.2f} 个百分点" in readme
        print(f"{platform} DSC gain: {gain:+.2f} percentage points")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires assertions. Run python verify.py without -O.")
    check_notebook()
    summarize()

"""Recompute the three display indices from a trusted Kaggle output; print aggregate scores only."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def display_cases(frame: pd.DataFrame) -> list[tuple[int, float, float, float]]:
    """Return index, neutral DSC, paired DSC, and delta in percentage points."""
    subset = frame.loc[frame.seed == 17]
    table = subset.pivot(index="index", columns="condition", values="DSC").sort_index()
    if len(table) != 2113 or set(table.columns) != {"neutral", "paired"}:
        raise ValueError("Expected both predictions for 2,113 images, seed 17.")
    if not np.isfinite(table.values).all() or not ((table >= 0) & (table <= 1)).all().all():
        raise ValueError("DSC must be finite and in [0, 1].")
    delta = table.paired - table.neutral
    pool = delta[table.paired >= 0.8]
    if pool.empty:
        raise ValueError("No paired predictions meet the illustration criterion.")
    rows = []
    for q in (0.9, 0.5, 0.1):
        target = delta.quantile(q, interpolation="linear")
        index = int((pool - target).abs().idxmin())
        rows.append((index, table.at[index, "neutral"], table.at[index, "paired"], 100 * delta.at[index]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Completed experiment directory or lvit_full_resume.zip")
    path = parser.parse_args().source
    keys = ["index", "condition", "seed", "DSC"]
    if path.is_dir():
        frame = pd.read_csv(path / "outcomes/per_image.csv", usecols=keys)
    else:
        with ZipFile(path) as archive, archive.open("outcomes/per_image.csv") as stream:
            frame = pd.read_csv(stream, usecols=keys)
    print("index   neutral   paired   delta (pp)")
    for idx, neutral, paired, delta in display_cases(frame):
        print(f"{idx:5d}    {neutral:.3f}    {paired:.3f}      {delta:+.2f}")


if __name__ == "__main__":
    main()

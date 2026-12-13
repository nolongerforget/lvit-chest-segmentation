"""Analytic mask checks and test-lock checks, with no held-out data access."""
import json
from pathlib import Path

import numpy as np

from evaluate import verify_test_gate
from metrics import segmentation_metrics


def main() -> None:
    empty = np.zeros((11, 11), dtype=bool)
    first, second = empty.copy(), empty.copy()
    first[1, 1] = True; second[4, 5] = True
    assert segmentation_metrics(first, first) == {"DSC": 1., "IoU": 1., "95HD": 0., "ASD": 0.}
    shifted = segmentation_metrics(first, second)
    assert shifted == {"DSC": 0., "IoU": 0., "95HD": 5., "ASD": 5.}
    assert segmentation_metrics(empty, empty) == {"DSC": 1., "IoU": 1., "95HD": 0., "ASD": 0.}
    missing = segmentation_metrics(empty, first)
    assert missing["DSC"] == missing["IoU"] == 0
    assert missing["95HD"] == missing["ASD"] == np.hypot(10, 10)
    first[1, 2] = True
    both = first | second
    values = segmentation_metrics(first, both)
    assert values["DSC"] == 4/5 and values["IoU"] == 2/3
    assert segmentation_metrics(first, both) == segmentation_metrics(both, first)
    assert np.array_equal(np.unpackbits(np.packbits(both.ravel(), bitorder="little"), bitorder="little")[:both.size].reshape(both.shape), both)
    try:
        verify_test_gate(Path("."))
        raise AssertionError("Test gate unexpectedly opened before formal completion")
    except PermissionError:
        pass
    result = {"status": "passed", "analytic_mask_tests": 7, "packed_masks_roundtrip": True,
              "test_gate_closed": True, "test_data_accessed": False}
    Path("checks/metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

"""Verify cluster weighting and paired aggregation on small synthetic numbers."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyse import paired_patient_statistics


def main() -> None:
    # One patient with 3 views and another with 1 view: image != patient weighting.
    data = pd.DataFrame({"group": ["a", "a", "a", "b"], "delta": [.1, .1, .1, -.1]})
    values = paired_patient_statistics(data, repeats=1000, seed=11)
    assert abs(values["image_weighted_delta_DSC"]-.05) < 1e-12
    assert abs(values["patient_macro_delta_DSC"]) < 1e-12
    assert values["patients_improved"] == values["patients_worsened"] == 1
    assert values["two_sided_sign_test_p"] == 1
    assert np.allclose(values["image_weighted_delta_CI95"], [-.1, .1])
    assert values == paired_patient_statistics(data, repeats=1000, seed=11)
    constant = pd.DataFrame({"group": ["a", "b", "c"], "delta": [.2, .2, .2]})
    equal = paired_patient_statistics(constant, repeats=1000, seed=11)
    assert np.allclose(equal["image_weighted_delta_CI95"], [.2, .2])
    assert equal["two_sided_sign_test_p"] == .25
    zeros = paired_patient_statistics(constant.assign(delta=0), repeats=1000, seed=11)
    assert zeros["patients_tied"] == 3 and zeros["two_sided_sign_test_p"] == 1
    result = {"status": "passed", "cluster_weighting_checked": True,
              "bootstrap_reproducible": True, "ties_and_sign_test_checked": True,
              "synthetic_only": True, "test_data_accessed": False}
    Path("checks/analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

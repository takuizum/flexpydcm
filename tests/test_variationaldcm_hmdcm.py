"""Check variational Bayes for longitudinal models against R variationalDCM 2.0.1 ``hm_dcm``.

The reference file is written by ``benchmarks/compare_vb_hmdcm.py --write-reference``.
variationalDCM cannot be given starting values, so the comparison is made at its solutions,
which it reaches to about 1e-5 (its convergence criterion is the change of the bound).
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_vb_hmdcm import CASES, TWO_TIME_CASES, differences

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "variationaldcm_hmdcm.json").read_text()
)


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_matches_variationaldcm(case):
    diff = differences(REFERENCE, case)
    # the E-step and the bound at variationalDCM's variational parameters
    assert diff["posterior"] < 1e-10
    assert diff["transitions"] < 1e-9
    assert abs(diff["elbo"]) < 1e-8
    # its solution is a fixed point of flexpydcm's updates
    assert diff["beta"] < 1e-4
    assert diff["initial"] < 1e-4
    assert diff["pooled_transition"] < 1e-4
    if case["name"] in TWO_TIME_CASES:
        assert diff["optimum"] >= diff["elbo_value"] - 1e-6

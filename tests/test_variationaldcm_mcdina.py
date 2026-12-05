"""Check variational Bayes for the MC-DINA model against R variationalDCM 2.0.1 ``mc_dina``.

The reference file is written by ``benchmarks/compare_vb_mcdina.py --write-reference``.
variationalDCM re-estimates its priors in every iteration and starts at random, so single
iterations are compared (see the benchmark).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_vb_mcdina import ITERATIONS, differences

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "variationaldcm_mcdina.json").read_text()
)


def test_one_update_and_the_bound_match_variationaldcm():
    results = differences(REFERENCE)
    assert [result["iteration"] for result in results] == list(ITERATIONS)
    for result in results:
        assert result["update"] < 1e-9  # expected counts, of up to 500 persons
        assert abs(result["elbo"]) < 1e-8

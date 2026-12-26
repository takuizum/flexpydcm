"""Limited-information fit of sequential models (``FitResult.m2``).

Checked against R GDINA 2.13.2 ``modelfit()`` on its ``sim21seqDINA`` data; the reference file
is written by ``benchmarks/compare_sequential_m2.py --write-reference``.
"""

import itertools
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, Model, _core, fit, simulate
from flexpydcm._m2 import _pairs, margin_covariance, step_rows
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_sequential_m2 import CASES, at_estimates, case_data, our_fit

REFERENCE = json.loads((Path(__file__).parent / "reference" / "sequential_m2.json").read_text())[
    "cases"
]
N_MARGINS = 21 + 21 * 20 // 2
N_MULTI_STEP_ITEMS = 16


@pytest.mark.parametrize("name", list(CASES))
def test_matches_gdina_at_its_estimates(name):
    r = REFERENCE[name]
    ours = at_estimates(name, r)
    assert np.isclose(ours.srmsr, r["statistics"]["srmsr"], rtol=1e-8)
    # The margins leave a direction of every item with several steps unidentified (here one
    # each), so the rank of the Jacobian is below the number of parameters, which GDINA
    # subtracts.
    assert r["jacobian_rank"] == r["npar"] - N_MULTI_STEP_ITEMS
    assert ours.df == N_MARGINS - r["jacobian_rank"]
    assert ours.df == r["statistics"]["df"] + N_MULTI_STEP_ITEMS
    # GDINA's own Jacobian, covariance and residuals with the whole orthogonal complement.
    assert np.isclose(ours.m2, r["m2_whole_complement"], rtol=1e-7)


@pytest.mark.parametrize("name", ["gdina", "dina_missing"])
def test_own_fit_matches_gdina(name):
    r = REFERENCE[name]
    table = our_fit(name).m2(case_data(name)[1])
    assert list(table.columns) == [
        "m2",
        "df",
        "p",
        "rmsea",
        "rmsea_5",
        "rmsea_95",
        "srmsr",
        "tli",
        "cfi",
    ]
    assert table["df"].iloc[0] == N_MARGINS - r["jacobian_rank"]
    assert np.isclose(table["m2"].iloc[0], r["m2_whole_complement"], rtol=1e-5)
    assert np.isclose(table["srmsr"].iloc[0], r["statistics"]["srmsr"], rtol=1e-5)


Q_MATRIX = pd.DataFrame(
    [[1, 0], [0, 1], [1, 1], [0, 1], [1, 0], [1, 1], [0, 1], [1, 0]],
    index=pd.MultiIndex.from_tuples(
        [("a", 1), ("a", 2), ("b", 1), ("c", 1), ("c", 2), ("c", 3), ("d", 1), ("e", 1)],
        names=["item", "step"],
    ),
    columns=["A1", "A2"],
)
ROWS, VALID = step_rows(
    np.array([0, 0, 1, 2, 2, 2, 3, 4]), np.array([1, 2, 1, 1, 2, 3, 1, 1])
)  # items a, ..., e with 2, 1, 3, 1, 1 steps


def category_probs(step_probs):
    """P(X = h | class) of every item, from the step probabilities (rows as Q_MATRIX)."""
    out = []
    for rows, valid in zip(ROWS, VALID, strict=True):
        steps = step_probs[rows[valid]]
        reach = np.vstack([np.ones(steps.shape[1]), np.cumprod(steps, axis=0)])
        out.append(reach * np.vstack([1 - steps, np.ones(steps.shape[1])]))
    return out


def test_step_rows():
    assert ROWS.tolist() == [[0, 1, 0], [2, 0, 0], [3, 4, 5], [6, 0, 0], [7, 0, 0]]
    assert VALID.sum(axis=1).tolist() == [2, 1, 3, 1, 1]


def test_moments_and_covariance_against_brute_force():
    rng = np.random.default_rng(0)
    step_probs = rng.uniform(0.2, 0.9, size=(8, 4))
    class_probs = rng.dirichlet(np.ones(4))
    probs = category_probs(step_probs)
    first, second = (
        np.asarray(a)
        for a in _core.score_moments(jnp.asarray(step_probs), jnp.asarray(ROWS), jnp.asarray(VALID))
    )
    for j, p in enumerate(probs):
        scores = np.arange(len(p))
        assert np.allclose(first[j], scores @ p, atol=1e-14)
        assert np.allclose(second[j], scores**2 @ p, atol=1e-14)
    # Every response pattern, its probability, and the covariance of (X_j, X_j X_k).
    patterns = np.array(list(itertools.product(*[range(len(p)) for p in probs])))
    likelihood = np.prod([p[patterns[:, j]] for j, p in enumerate(probs)], axis=0)
    probability = likelihood @ class_probs
    pair_first, pair_second = _pairs(5)
    margins = np.hstack([patterns, patterns[:, pair_first] * patterns[:, pair_second]])
    mean = probability @ margins
    covariance = (margins * probability[:, None]).T @ margins - np.outer(mean, mean)
    assert np.allclose(margin_covariance(first, class_probs, second), covariance, atol=1e-13)


def test_one_step_items_reproduce_the_binary_statistic():
    q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 0], [0, 1]])
    binary = Model.uniform(DINA(), q_matrix=q)
    data = simulate(binary, 1500, guessing=0.15, slip=0.15, seed=5).responses
    data = data.mask(np.random.default_rng(2).random(data.shape) < 0.05)
    index = pd.MultiIndex.from_arrays([binary.item_names, [1] * len(q)], names=["item", "step"])
    sequential = Model.sequential(
        DINA(), q_matrix=pd.DataFrame(q, index=index, columns=binary.attribute_names)
    )
    one = fit(binary, data, se=None).m2(data)
    two = fit(sequential, data, se=None).m2(data)
    pd.testing.assert_frame_equal(one, two, rtol=1e-9)


def test_small_model():
    more = pd.DataFrame(
        [[1, 0], [0, 1], [1, 1], [1, 0]],
        index=pd.MultiIndex.from_tuples([(name, 1) for name in "fghi"], names=["item", "step"]),
        columns=["A1", "A2"],
    )
    spec = Model.sequential(DINA(), q_matrix=pd.concat([Q_MATRIX, more]))
    data = simulate(spec, 2000, guessing=0.2, slip=0.15, seed=5).responses
    data.iloc[::9, 2] = np.nan
    result = fit(spec, data, se=None)
    table = result.m2(data, ci=0.95)
    assert list(table.columns) == [
        "m2",
        "df",
        "p",
        "rmsea",
        "rmsea_2.5",
        "rmsea_97.5",
        "srmsr",
        "tli",
        "cfi",
    ]
    # 9 items, 45 margins; 24 item and 3 class parameters. The margins leave one direction of
    # item a unidentified and two of item c, whose expected score takes four values (one per
    # class) but has six parameters.
    assert table["df"].iloc[0] == 45 - (24 + 3 - 3)
    assert np.isfinite(table["m2"].iloc[0])
    assert table[["tli", "cfi"]].isna().all(axis=None)  # binary responses only
    with pytest.raises(SpecificationError, match="ci"):
        result.m2(data, ci=1.0)

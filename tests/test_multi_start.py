"""Multi-start EM (``EM(n_starts > 1)``).

The highest maximum over the starts is kept; start 0 is the default start, so a multi-start
fit never ends below the single-start fit of the same starts' refinement. That it finds a
higher maximum where there is one is checked against CDM in ``test_polytomous.py``.
"""

import numpy as np
import pytest

from flexpydcm import ACDM, DINA, EM, GDINA, LLM, RRUM, Model, fit, simulate
from flexpydcm.errors import SpecificationError
from flexpydcm.latent import HigherOrder, Saturated

from .conftest import Q_MATRIX

METHOD = EM(tol=1e-8, max_iter=5000)


def _multi(**settings):
    return EM(**{"tol": 1e-8, "max_iter": 5000, "n_starts": 6, "seed": 2, **settings})


@pytest.fixture(scope="module")
def mixed():
    items = (GDINA(), DINA(), LLM(), ACDM(), RRUM())
    spec = Model.from_items(
        {f"item{j + 1}": items[j % len(items)] for j in range(len(Q_MATRIX))},
        q_matrix=Q_MATRIX,
    )
    return spec, simulate(spec, 800, seed=11).responses


def test_single_start_has_no_table(mixed):
    spec, data = mixed
    assert fit(spec, data, method=METHOD, se=None).starts is None


def test_multi_start_table_and_reproducibility(mixed):
    spec, data = mixed
    single = fit(spec, data, method=METHOD, se=None)
    first = fit(spec, data, method=_multi(), se=None)
    again = fit(spec, data, method=_multi(), se=None)
    assert first.converged
    assert first.loglik >= single.loglik - 1e-6
    assert first.loglik == again.loglik
    starts = first.starts
    assert list(starts.columns) == [
        "start",
        "screen_loglik",
        "loglik",
        "converged",
        "n_iter",
        "selected",
    ]
    assert len(starts) == 6
    assert starts["selected"].sum() == 1
    assert starts["loglik"].notna().sum() == 3
    assert first.loglik == pytest.approx(starts.loc[starts["selected"], "loglik"].item())
    assert first.n_iter == starts["n_iter"].sum()
    other = fit(spec, data, method=_multi(seed=3, n_refine=6), se=None)
    assert other.starts["loglik"].notna().all()
    assert not np.array_equal(other.starts["screen_loglik"], starts["screen_loglik"])


def test_multi_start_with_constraints_groups_and_latent(mixed):
    spec, data = mixed
    fixed = spec.fix(item="item2", intercept=0.15)
    result = fit(fixed, data, method=_multi(), se=None)
    estimates = result.parameters.set_index(["item", "param"])["estimate"]
    assert estimates["item2", "intercept"] == pytest.approx(0.15)
    labels = np.repeat(["a", "b"], len(data) // 2)
    grouped = spec.with_groups(a=Saturated(), b=Saturated())
    assert fit(grouped, data, group=labels, method=_multi(), se=None).converged
    higher = fit(spec.with_latent(HigherOrder()), data, method=_multi(), se=None)
    assert higher.loglik >= fit(spec.with_latent(HigherOrder()), data, method=METHOD).loglik - 1e-4
    hierarchy = spec.with_hierarchy([("A1", "A2")])
    assert fit(hierarchy, data, method=_multi(), se=None).converged


@pytest.mark.parametrize("name", ["n_starts", "screen_iter", "n_refine"])
def test_invalid_settings(name):
    with pytest.raises(SpecificationError, match=name):
        EM(**{name: 0})


def test_longitudinal_is_not_supported(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix).longitudinal(times=2)
    data = np.zeros((10, 2 * len(q_matrix)))
    with pytest.raises(SpecificationError, match="n_starts"):
        fit(spec, data, method=EM(n_starts=2))

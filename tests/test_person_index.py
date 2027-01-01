"""``group``, ``weights`` and ``cluster`` with other row labels than the responses (#262)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, EM, Model, Saturated, dif_screen, fit, simulate
from flexpydcm.errors import SpecificationError

Q = pd.DataFrame(
    [[1, 0], [0, 1], [1, 1]] * 3, index=[f"i{j}" for j in range(9)], columns=["a", "b"]
)
SPEC = Model.uniform(DINA(), q_matrix=Q)
GROUPED = SPEC.with_groups(x=Saturated(), y=Saturated())
N = 200
PERSONS = pd.Index([f"p{i}" for i in range(N)])
DATA = simulate(SPEC, N, seed=1).responses.set_axis(PERSONS, axis=0)
GROUP = pd.Series(np.repeat(["x", "y"], N // 2), index=PERSONS)
QUICK = EM(max_iter=500, tol=1e-4)


def shuffled(values: pd.Series) -> pd.Series:
    return values.sample(frac=1, random_state=0)


ARGUMENTS: dict[str, tuple[Model, pd.Series]] = {
    "group": (GROUPED, GROUP),
    "weights": (SPEC, pd.Series(np.linspace(0.5, 1.5, N), index=PERSONS)),
    "cluster": (SPEC.with_clusters(2), pd.Series(np.repeat(np.arange(20), 10), index=PERSONS)),
}


@pytest.mark.parametrize("name", list(ARGUMENTS))
def test_fit_compares_the_index(name: str) -> None:
    spec, values = ARGUMENTS[name]

    def loglik(argument: Any, data: Any = DATA) -> float:
        return fit(spec, data, method=QUICK, se=None, **{name: argument}).loglik

    for wrong in (shuffled(values), values.reset_index(drop=True)):
        with pytest.raises(SpecificationError, match=f"^{name} must have the same index"):
            loglik(wrong)
    expected = loglik(values.to_numpy())
    assert loglik(values) == expected
    assert loglik(values.tolist()) == expected
    assert loglik(shuffled(values).loc[DATA.index]) == expected  # the remedy of the message
    # An array has no row labels, so the persons are matched by position.
    assert loglik(values, DATA.to_numpy()) == expected


def test_wrong_length_is_reported_first() -> None:
    with pytest.raises(SpecificationError, match="shape"):
        fit(GROUPED, DATA, group=GROUP.iloc[:-1])


def test_methods_with_group_compare_the_index() -> None:
    result = fit(GROUPED, DATA, group=GROUP, method=QUICK)
    calls: list[Callable[[Any], Any]] = [
        lambda g: result.score(DATA, group=g),
        lambda g: result.bootstrap(DATA, group=g, n_replicates=2, key=jax.random.key(0)),
        lambda g: result.profile_ci(DATA, group=g, parameters=["i0.intercept"]),
        lambda g: result.lagrange(DATA, release="group", group=g),
        lambda g: result.dif(DATA, group=g, items=["i0"]),
        lambda g: dif_screen(GROUPED, DATA, group=g, items=["i0"], method=QUICK),
    ]
    for call in calls:
        with pytest.raises(SpecificationError, match="group must have the same index"):
            call(shuffled(GROUP))
    assert result.score(DATA, group=GROUP).index.equals(PERSONS)
    assert len(result.dif(DATA, group=GROUP, items=["i0"])) == 1
    dif_screen(GROUPED, DATA, group=GROUP, items=["i0"], method=QUICK)

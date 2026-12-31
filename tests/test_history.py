"""Iteration history (``EM(track=True)``, ``VB(track=True)``).

Row ``iter = t`` of the history is the state after ``t`` iterations, so it must equal a fit
stopped after ``t`` iterations (``max_iter=t``), and its last row must equal the result.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, EM, GDINA, VB, History, Model, fit, simulate
from flexpydcm.latent import HigherOrder

from .conftest import Q_MATRIX


def _quiet_fit(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


def _at(frame: pd.DataFrame, t: int) -> pd.DataFrame:
    return frame[frame["iter"] == t].drop(columns="iter").reset_index(drop=True)


def _same(history_rows: pd.DataFrame, table: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(
        history_rows, table[history_rows.columns], check_dtype=False, rtol=1e-12, atol=1e-12
    )


@pytest.fixture(scope="module")
def saturated():
    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX)
    return spec, simulate(spec, 500, seed=3).responses


def test_off_by_default_and_without_effect(saturated):
    spec, data = saturated
    plain = fit(spec, data, se=None)
    tracked = fit(spec, data, method=EM(track=True), se=None)
    assert plain.history is None
    assert isinstance(tracked.history, History)
    assert tracked.n_iter == plain.n_iter
    assert tracked.loglik == plain.loglik
    assert np.array_equal(tracked.item_class_probs, plain.item_class_probs)


def test_em_rows_are_fits_stopped_after_that_many_iterations(saturated):
    spec, data = saturated
    result = fit(spec, data, method=EM(squarem=False, track=True), se=None)
    history = result.history
    trace = history.trace
    assert list(trace.columns) == ["iter", "loglik", "max_change"]
    assert trace["iter"].tolist() == list(range(result.n_iter + 1))
    assert np.isnan(trace["max_change"].iloc[0])
    assert (np.diff(trace["loglik"]) > -1e-8).all()  # EM is monotone
    assert trace["max_change"].iloc[-1] <= EM().tol < trace["max_change"].iloc[-2]
    for t in (0, 1, 2, 7):
        method = EM(squarem=False, max_iter=max(t, 1))
        stopped = _quiet_fit(spec, data, method=method, se=None)
        if t == 0:  # the starting values: the log-likelihood before the first iteration
            assert trace["loglik"].iloc[0] < stopped.loglik
            continue
        assert trace["loglik"].iloc[t] == pytest.approx(stopped.loglik, rel=1e-12)
        _same(_at(history.parameters, t), stopped.parameters)
        _same(_at(history.items, t), stopped.item_probabilities)
        _same(_at(history.classes, t), stopped.classes)
    assert trace["loglik"].iloc[-1] == pytest.approx(result.loglik, rel=1e-12)
    _same(_at(history.parameters, result.n_iter), result.parameters)
    _same(_at(history.items, result.n_iter), result.item_probabilities)
    _same(_at(history.classes, result.n_iter), result.classes)
    assert history.latent is None
    assert history.transitions is None


def test_squarem_rows_are_the_accepted_points(saturated):
    """Accelerated EM has no rows for the extrapolated points; the last row is the result."""
    spec, data = saturated
    result = fit(spec, data, method=EM(track=True), se=None)
    history, last = result.history, result.n_iter
    trace = history.trace
    assert trace["iter"].iloc[0] == 0 and trace["iter"].iloc[-1] == last
    assert len(trace) < last + 1
    assert trace.notna().iloc[1:].all(axis=None)
    assert (np.diff(trace["loglik"]) > -1e-8).all()
    assert trace["max_change"].iloc[-1] <= EM().tol
    for frame in (history.items, history.classes, history.parameters):
        assert frame["iter"].unique().tolist() == trace["iter"].tolist()
    stopped = _quiet_fit(spec, data, method=EM(max_iter=6), se=None)  # 6: a tested point
    assert trace.set_index("iter").loc[6, "loglik"] == pytest.approx(stopped.loglik, rel=1e-12)
    _same(_at(history.parameters, 6), stopped.parameters)
    _same(_at(history.parameters, last), result.parameters)
    _same(_at(history.items, last), result.item_probabilities)
    _same(_at(history.classes, last), result.classes)


def test_groups_hierarchy_and_structural_model():
    latent = HigherOrder(slopes="equal")
    spec = (
        Model.uniform(GDINA(), q_matrix=Q_MATRIX)
        .with_hierarchy([("A1", "A2")])
        .with_groups(a=latent, b=latent)
    )
    data = simulate(Model.uniform(GDINA(), q_matrix=Q_MATRIX), 600, seed=5).responses
    group = np.repeat(["a", "b"], 300)
    result = _quiet_fit(spec, data, group=group, method=EM(track=True, max_iter=500), se=None)
    history = result.history
    last = result.n_iter
    assert "group" in history.classes.columns
    _same(_at(history.items, last), result.item_probabilities)  # NaN for forbidden patterns
    _same(_at(history.classes, last), result.classes)
    _same(_at(history.latent, last), result.latent)
    assert len(history.latent) == len(history.trace) * len(result.latent)


def test_vb_rows_are_fits_stopped_after_that_many_iterations(saturated):
    spec, data = saturated
    result = fit(spec, data, method=VB(track=True))
    history = result.history
    assert list(history.trace.columns) == ["iter", "elbo", "max_change"]
    assert (np.diff(history.trace["elbo"]) > -1e-8).all()
    assert history.parameters is None and history.latent is None
    for t in (1, 4):
        stopped = _quiet_fit(spec, data, method=VB(max_iter=t))
        assert history.trace["elbo"].iloc[t] == pytest.approx(stopped.elbo, rel=1e-12)
        _same(_at(history.items, t), stopped.item_probabilities)
        _same(_at(history.classes, t), stopped.classes)
    assert history.trace["elbo"].iloc[-1] == pytest.approx(result.elbo, rel=1e-12)
    _same(_at(history.items, result.n_iter), result.item_probabilities)
    _same(_at(history.classes, result.n_iter), result.classes)


def test_mc_dina_has_no_parameter_history():
    q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]])
    rows = [np.zeros(2, dtype=int) if h == 0 else q[j] for j in range(len(q)) for h in (0, 1)]
    index = pd.MultiIndex.from_tuples([(f"item{j + 1}", h) for j in range(len(q)) for h in (0, 1)])
    spec = Model.mc_dina(q_matrix=pd.DataFrame(rows, index=index, columns=["A1", "A2"]))
    data = simulate(Model.uniform(DINA(), q_matrix=q), 300, seed=3).responses
    result = _quiet_fit(spec, data, method=EM(track=True, max_iter=300), se=None)
    assert result.history.parameters is None
    _same(_at(result.history.items, result.n_iter), result.item_probabilities)


@pytest.mark.parametrize("squarem", [False, True])
def test_multi_start_follows_the_selected_start(saturated, squarem):
    spec, data = saturated
    method = EM(track=True, n_starts=4, screen_iter=5, n_refine=2, seed=1, squarem=squarem)
    result = fit(spec, data, method=method, se=None)
    selected = result.starts[result.starts["selected"]].iloc[0]
    trace = result.history.trace
    assert trace["iter"].iloc[-1] == selected["n_iter"]
    if squarem:  # without rows for the extrapolated points
        assert trace["iter"].is_monotonic_increasing and trace["iter"].is_unique
        assert 5 in trace["iter"].to_numpy()  # the end of the screening
    else:
        assert trace["iter"].tolist() == list(range(len(trace)))
    assert (np.diff(trace["loglik"]) > -1e-8).all()  # the refinement continues the screening
    assert trace["loglik"].iloc[-1] == pytest.approx(result.loglik, rel=1e-12)
    _same(_at(result.history.parameters, selected["n_iter"]), result.parameters)


@pytest.fixture(scope="module")
def longitudinal():
    spec = Model.uniform(DINA(), q_matrix=Q_MATRIX[:6]).longitudinal(times=["pre", "post"])
    rng = np.random.default_rng(4)
    data = pd.DataFrame(
        (rng.random((400, len(spec.response_items))) < 0.6).astype(float),
        columns=list(spec.response_items),
    )
    return spec, data


@pytest.mark.parametrize("method", [EM(track=True), VB(track=True)])
def test_longitudinal(longitudinal, method):
    spec, data = longitudinal
    result = _quiet_fit(
        spec, data, method=method, **({"se": None} if isinstance(method, EM) else {})
    )
    history = result.history
    objective = "loglik" if isinstance(method, EM) else "elbo"
    trace = history.trace
    assert (np.diff(trace[objective]) > -1e-8).all()
    assert trace[objective].iloc[-1] == pytest.approx(getattr(result, objective), rel=1e-12)
    last = result.n_iter
    _same(_at(history.classes, last), result.classes)
    _same(_at(history.transitions, last), result.transitions)
    if isinstance(method, EM):
        _same(_at(history.parameters, last), result.parameters)
        stopped = _quiet_fit(spec, data, method=EM(max_iter=3), se=None)
        assert trace["loglik"].iloc[3] == pytest.approx(stopped.loglik, rel=1e-12)
    else:
        _same(_at(history.items, last), result.item_probabilities)
        stopped = _quiet_fit(spec, data, method=VB(max_iter=3))
        assert trace["elbo"].iloc[3] == pytest.approx(stopped.elbo, rel=1e-12)


@pytest.mark.parametrize("method", [EM(track=True), VB(track=True)])
def test_with_progress(saturated, method, capsys):
    """The progress callback and the history are compiled into the same loop."""
    spec, data = saturated
    kwargs = {"se": None} if isinstance(method, EM) else {}
    quiet = fit(spec, data, method=method, **kwargs)
    shown = fit(spec, data, method=method, progress=True, **kwargs)
    assert capsys.readouterr().err
    pd.testing.assert_frame_equal(shown.history.trace, quiet.history.trace)
    pd.testing.assert_frame_equal(shown.history.items, quiet.history.items)

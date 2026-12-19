"""``progress`` and ``verbose`` of ``fit()``: output on ``sys.stderr`` and the ``flexpydcm`` logger.

Neither changes the estimates. The status line is rewritten in place only on a terminal; under
pytest's capture only the summary lines are written, and the per-iteration callback is compiled
in only at verbose level 2.
"""

import logging

import numpy as np
import pytest

from flexpydcm import DINA, EM, GDINA, VB, Model, _progress, _verbose, fit, simulate
from flexpydcm.errors import SpecificationError

from .conftest import Q_MATRIX
from .test_vb_longitudinal import Q as Q_LONGITUDINAL
from .test_vb_longitudinal import simulate_paths


@pytest.fixture(scope="module")
def case():
    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX)
    return spec, simulate(spec, 300, seed=5).responses


def _messages(caplog, level):
    return [r.getMessage() for r in caplog.records if r.name == "flexpydcm" and r.levelno == level]


@pytest.mark.parametrize(("value", "expected"), [(False, 0), (True, 1), (0, 0), (1, 1), (2, 2)])
def test_check_verbose(value, expected):
    assert _verbose.check_verbose(value) == expected


@pytest.mark.parametrize("value", [3, -1, "yes", 1.5, None])
def test_invalid_verbose(value, case):
    spec, data = case
    with pytest.raises(SpecificationError, match="verbose must be"):
        fit(spec, data, verbose=value)


def test_invalid_progress(case):
    spec, data = case
    with pytest.raises(SpecificationError, match="progress must be a bool"):
        fit(spec, data, progress=1)


@pytest.mark.parametrize("method", [EM(), VB()])
def test_estimates_unchanged(case, method, capsys):
    spec, data = case
    quiet = fit(spec, data, method=method)
    loud = fit(spec, data, method=method, progress=True, verbose=2)
    np.testing.assert_array_equal(quiet.item_class_probs, loud.item_class_probs)
    np.testing.assert_array_equal(quiet.class_probs, loud.class_probs)
    assert quiet.n_iter == loud.n_iter
    capsys.readouterr()


def test_silent_by_default(case, capsys, caplog):
    spec, data = case
    with caplog.at_level(logging.DEBUG, logger="flexpydcm"):
        fit(spec, data)
    captured = capsys.readouterr()
    assert captured.err == "" and captured.out == ""
    assert not caplog.records


def test_progress_summary_lines(case, capsys):
    spec, data = case
    fit(spec, data, progress=True)
    lines = capsys.readouterr().err.splitlines()
    assert lines[0].startswith("EM: converged after ")
    assert "log-lik" in lines[0]
    assert lines[1].startswith("Standard errors (hessian): done")
    fit(spec, data, method=VB(), progress=True)
    assert capsys.readouterr().err.startswith("VB: converged after ")


def test_progress_environment_variable(case, capsys, monkeypatch):
    spec, data = case
    monkeypatch.setenv(_progress.ENV_VAR, "0")
    fit(spec, data, progress=True)
    assert capsys.readouterr().err == ""


def test_progress_live_line_shows_iterations(case, monkeypatch, capsys):
    spec, data = case
    monkeypatch.setattr(_progress, "_interactive", lambda stream: True)
    fit(spec, data, se=None, progress=True)
    err = capsys.readouterr().err
    assert "\rEM: iter 1/" in err
    assert "max change" in err
    assert err.rstrip().splitlines()[-1].lstrip("\r ").startswith("EM: converged after ")


def test_verbose_levels(case, caplog):
    spec, data = case
    with caplog.at_level(logging.DEBUG, logger="flexpydcm"):
        result = fit(spec, data, verbose=1)
    info = _messages(caplog, logging.INFO)
    assert info[0].startswith("fit: 300 persons, 14 items, 3 attributes, 8 classes, EM")
    assert any(m.startswith("EM: converged after") for m in info)
    assert any(m.startswith("Standard errors (hessian)") for m in info)
    assert not _messages(caplog, logging.DEBUG)
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="flexpydcm"):
        fit(spec, data, verbose=2, se=None)
    debug = _messages(caplog, logging.DEBUG)
    assert len(debug) == result.n_iter
    assert debug[0].startswith("EM iter 1: log-lik ")
    assert debug[-1].startswith(f"EM iter {result.n_iter}: ")


def test_verbose_logliks_match_the_fit(case, caplog):
    """The reported log-likelihood rises and the last one is that of the final iteration."""
    spec, data = case
    with caplog.at_level(logging.DEBUG, logger="flexpydcm"):
        result = fit(spec, data, verbose=2, se=None, method=EM(tol=1e-8))
    values = [
        float(m.split("log-lik ")[1].split()[0].rstrip(","))
        for m in _messages(caplog, logging.DEBUG)
    ]
    assert np.all(np.diff(values) > -1e-8)  # EM never lowers the likelihood
    assert values[-1] <= result.loglik + 1e-6
    assert result.loglik - values[-1] < 1e-3


def test_verbose_vb_reports_elbo(case, caplog):
    spec, data = case
    with caplog.at_level(logging.DEBUG, logger="flexpydcm"):
        fit(spec, data, method=VB(), verbose=2)
    assert _messages(caplog, logging.DEBUG)[0].startswith("VB iter 1: ELBO ")
    assert any(m.startswith("VB: converged") for m in _messages(caplog, logging.INFO))


def test_verbose_multi_start(case, caplog, capsys):
    spec, data = case
    with caplog.at_level(logging.DEBUG, logger="flexpydcm"):
        fit(spec, data, method=EM(n_starts=3, seed=1), se=None, verbose=2, progress=True)
    debug = _messages(caplog, logging.DEBUG)
    assert sum(m.startswith("start ") and "screen log-lik" in m for m in debug) == 3
    assert any(m.startswith("3 starts: ") for m in _messages(caplog, logging.INFO))
    assert "3 starts: " in capsys.readouterr().err


def test_verbose_uses_a_configured_handler(case, capsys):
    spec, data = case
    records = []

    class Collect(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Collect()
    logging.getLogger("flexpydcm").addHandler(handler)
    try:
        fit(spec, data, verbose=1, se=None)
    finally:
        logging.getLogger("flexpydcm").removeHandler(handler)
    assert records
    assert capsys.readouterr().err == ""  # no default stderr handler next to the user's


def test_verbose_default_handler_writes_to_stderr(case, capsys, monkeypatch):
    spec, data = case
    # pytest's logging plugin puts a handler on the root logger; without one the default
    # stderr handler is attached for the call.
    monkeypatch.setattr(_verbose.LOGGER, "hasHandlers", lambda: False)
    fit(spec, data, verbose=True, se=None)
    err = capsys.readouterr().err
    assert err.startswith("flexpydcm: fit: 300 persons")


def test_refit_inside_results_is_quiet(case, capsys):
    """Methods that refit (``fit`` is their ``_refit``) report nothing unless asked."""
    spec, data = case
    result = fit(spec, data, se=None)
    capsys.readouterr()
    result._refit(spec, data, method=EM(), se=None)
    assert capsys.readouterr().err == ""


def test_longitudinal_progress_and_verbose(caplog, capsys):
    data, *_ = simulate_paths(150, 3, seed=2)
    spec = Model.uniform(DINA(), q_matrix=Q_LONGITUDINAL).longitudinal(times=3)
    with caplog.at_level(logging.DEBUG, logger="flexpydcm"):
        em = fit(spec, data, method=EM(max_iter=30), verbose=2, progress=True)
    err = capsys.readouterr().err
    assert "EM: " in err and "Standard errors (hessian)" in err
    debug = _messages(caplog, logging.DEBUG)
    assert len(debug) == em.n_iter and debug[0].startswith("EM iter 1: log-lik ")
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="flexpydcm"):
        vb = fit(spec, data, method=VB(max_iter=30), verbose=2)
    assert _messages(caplog, logging.DEBUG)[0].startswith("VB iter 1: ELBO ")
    assert len(_messages(caplog, logging.DEBUG)) == vb.n_iter


def test_progress_line_throttles_and_flushes(capsys, monkeypatch):
    monkeypatch.setattr(_progress, "_interactive", lambda stream: True)
    line = _progress.ProgressLine("Task")
    line.update("a", force=True)
    line.update("b")  # within 0.1 s: held back
    assert "b" not in capsys.readouterr().err
    line.flush()
    assert "Task: b" in capsys.readouterr().err
    line.close("done")
    assert capsys.readouterr().err.rstrip().endswith("s)")


def test_progress_line_ends_on_error(capsys, monkeypatch):
    monkeypatch.setattr(_progress, "_interactive", lambda stream: True)
    with pytest.raises(RuntimeError), _progress.progress_line("Task", enabled=True) as line:
        line.update("working", force=True)
        raise RuntimeError("boom")
    assert capsys.readouterr().err.endswith("\n")


def test_iteration_without_reporter_is_noop():
    _progress.iteration(1, -1.0, 0.1)


def test_warnings_point_at_the_caller(case):
    """The ``verbose`` wrapper adds a frame; the warning is still attributed to the caller."""
    spec, data = case
    with pytest.warns(Warning) as caught:
        fit(spec, data, method=EM(max_iter=2), se=None)
    assert all(
        w.filename == __file__ for w in caught if w.category.__name__ == "ConvergenceWarning"
    )

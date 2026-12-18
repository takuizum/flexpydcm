"""Progress lines and verbose reports around the estimation loops of ``fit()``.

Pure host-side Python: it joins :mod:`flexpydcm._progress` (one status line rewritten in place)
and :mod:`flexpydcm._verbose` (log records) for a jitted loop (:func:`run_reported`) and for a
stage without iterations (:func:`stage`).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import jax

from flexpydcm import _progress, _verbose

__all__ = ["run_reported", "stage"]


def run_reported(
    label: str,
    call: Callable[[Callable[..., None] | None], Any],
    *,
    objective: str,
    value_of: Callable[[Any], Any],
    max_iter: int,
    tol: float,
    progress: bool,
) -> Any:
    """Call a jitted loop ``call(on_iteration)``, showing its iterations if asked.

    The iterations are reported (and the host callback compiled in) only on a live status line
    or at verbose level 2; off a terminal only the summary is written. Verbose level 1 reports
    the run from its result. The estimates are the same either way.

    Parameters
    ----------
    label : str
        Names the run in the status line and the log, e.g. ``"EM"``.
    call : callable
        ``call(on_iteration)`` runs the loop (``on_iteration=None`` compiles no callback) and
        returns its output, which has ``n_iter`` and ``converged``.
    objective : str
        ``"log-lik"`` or ``"ELBO"``.
    value_of : callable
        ``value_of(out)`` is the final objective value of the output.
    max_iter, tol
        Shown next to the iteration count and the largest change.
    progress : bool
        Whether to show the status line.
    """
    log = _verbose.emitter(_verbose.DEBUG, f"{label} ")
    begin = time.perf_counter()
    with _progress.progress_line(label, enabled=progress) as line:
        if not line.live and log is None:
            out = call(None)
        else:
            with _progress.reporter(line, objective=objective, max_iter=max_iter, tol=tol, log=log):
                line.update("starting (the first call with a new shape compiles)", force=True)
                out = call(_progress.iteration)
                # Host callbacks run before the reporter is removed.
                jax.effects_barrier()  # type: ignore[no-untyped-call]
    summary = (
        f"{'converged' if bool(out.converged) else 'did not converge'} after "
        f"{int(out.n_iter)} iterations, {objective} {float(value_of(out)):.4f}"
    )
    line.close(summary)
    _verbose.info(
        f"{label}: {summary} (max {max_iter}, tol {tol:.0e}), "
        f"{time.perf_counter() - begin:.2f} s (with compilation)"
    )
    return out


@contextmanager
def stage(label: str, *, progress: bool) -> Iterator[None]:
    """Report a step without iterations (standard errors): a status line and a log record."""
    begin = time.perf_counter()
    with _progress.progress_line(label, enabled=progress) as line:
        line.update("computing", force=True)
        yield
    line.close("done")
    _verbose.info(f"{label}: done, {time.perf_counter() - begin:.2f} s")

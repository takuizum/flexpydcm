"""Verbose reports of internal state through the ``flexpydcm`` logger.

Pure host-side Python: nothing here is traced. A public function takes ``verbose`` (``False``/``0``,
``True``/``1``, ``2``) and runs its body inside :func:`session` (the :func:`reports` decorator does
both). Inner code asks :func:`enabled` before it computes anything for a report, then calls
:func:`info` (level 1: one line per stage) or :func:`debug` (level 2: one line per iteration). The
level lives in a :class:`~contextvars.ContextVar`; code on XLA's callback thread (the EM reporter)
gets a bound :func:`emitter` instead, since the variable does not reach that thread.

``verbose`` decides which records are made; the logger's handlers decide where they go. The records
are passed to :meth:`logging.Logger.handle`, which skips the logger's own level (the caller asked
for them) but keeps the handlers' levels and filters. While a session runs with ``verbose > 0`` and
no handler is configured for the logger or its ancestors, a handler writing to ``sys.stderr`` is
attached for the duration of the call.
"""

from __future__ import annotations

import functools
import logging
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from flexpydcm import _progress
from flexpydcm.errors import SpecificationError

__all__ = [
    "DEBUG",
    "INFO",
    "LOGGER",
    "check_verbose",
    "debug",
    "emitter",
    "enabled",
    "info",
    "level",
    "quiet",
    "reports",
    "session",
]

LOGGER = logging.getLogger("flexpydcm")

INFO = 1
"""``verbose=1`` (or ``True``): one line per stage (start, convergence, standard errors, ...)."""
DEBUG = 2
"""``verbose=2``: also one line per iteration, cycle, epoch, start or replicate."""

_LOGGING_LEVEL = {INFO: logging.INFO, DEBUG: logging.DEBUG}

_LEVEL: ContextVar[int] = ContextVar("flexpydcm_verbose", default=0)

_HANDLER_LOCK = threading.Lock()
_HANDLER_USERS = 0


class _StderrHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """Writes to the ``sys.stderr`` of the moment (so pytest's ``capsys`` and Jupyter see it)."""

    def emit(self, record: logging.LogRecord) -> None:
        # Not setStream(): it flushes the previous stream, which may be closed by now (a
        # finished capture).
        self.stream = sys.stderr
        super().emit(record)


_DEFAULT_HANDLER = _StderrHandler()
_DEFAULT_HANDLER.setFormatter(logging.Formatter("flexpydcm: %(message)s"))


def check_verbose(value: object) -> int:
    """Return ``value`` as a level 0, 1 or 2; raise :class:`SpecificationError` otherwise."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, INFO, DEBUG):
        return value
    raise SpecificationError(f"verbose must be a bool or 0, 1 or 2, got {value!r}.")


def level() -> int:
    """Return the verbose level of the call that is running (0 outside a session)."""
    return _LEVEL.get()


def enabled(at: int) -> bool:
    """Whether reports of level ``at`` are made; ask before computing anything for one."""
    return _LEVEL.get() >= at


@contextmanager
def session(verbose: int) -> Iterator[None]:
    """Report at level ``verbose`` while the block runs (0: nothing, also from inner calls)."""
    global _HANDLER_USERS
    token = _LEVEL.set(verbose)
    attached = False
    if verbose > 0:
        with _HANDLER_LOCK:
            if _HANDLER_USERS > 0 or not LOGGER.hasHandlers():
                if _HANDLER_USERS == 0:
                    LOGGER.addHandler(_DEFAULT_HANDLER)
                _HANDLER_USERS += 1
                attached = True
    try:
        yield
    finally:
        if attached:
            with _HANDLER_LOCK:
                _HANDLER_USERS -= 1
                if _HANDLER_USERS == 0:
                    LOGGER.removeHandler(_DEFAULT_HANDLER)
        _LEVEL.reset(token)


@contextmanager
def quiet() -> Iterator[None]:
    """Report nothing while the block runs (inner fits of a resampling loop)."""
    token = _LEVEL.set(0)
    try:
        yield
    finally:
        _LEVEL.reset(token)


def reports[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Run a public function inside :func:`session` at the level of its ``verbose`` keyword.

    ``verbose`` is keyword-only in every public signature, so it is found in ``kwargs``; when it
    is not passed the call runs at level 0 (it also silences the reports of an outer call).
    """

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        with session(check_verbose(kwargs.get("verbose", False))):
            return func(*args, **kwargs)

    return wrapper


def _emit(at: int, message: str) -> None:
    """Hand one record to the logger's handlers, with the status line off the screen."""
    frame = sys._getframe(2)
    record = LOGGER.makeRecord(
        LOGGER.name,
        _LOGGING_LEVEL[at],
        frame.f_code.co_filename,
        frame.f_lineno,
        message,
        (),
        None,
        func=frame.f_code.co_name,
    )
    with _progress.suspended():
        LOGGER.handle(record)


def info(message: str) -> None:
    """Report one stage (level 1); nothing below that level."""
    if _LEVEL.get() >= INFO:
        _emit(INFO, message)


def debug(message: str) -> None:
    """Report one iteration (level 2); nothing below that level."""
    if _LEVEL.get() >= DEBUG:
        _emit(DEBUG, message)


def emitter(at: int, prefix: str = "") -> Callable[[str], None] | None:
    """Return a function reporting at level ``at`` from any thread, or ``None`` if it is off.

    For host callbacks (XLA's thread), which do not see the session's level.
    """
    if _LEVEL.get() < at:
        return None

    def emit(message: str) -> None:
        _emit(at, f"{prefix}{message}")

    return emit

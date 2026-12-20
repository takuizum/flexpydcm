"""Test-session configuration.

The test suite (not the library) enables 64-bit JAX globally, as a user would.

Scheduling (CONTRIBUTING.md, "Tests"; the same scheme as flexpyirt):

- pytest-xdist (``-n auto --dist loadfile``) runs a module on one worker, so the JAX compilations
  and the module-scoped fits of a module are reused. A heavy test that needs its own fit belongs
  in a module of its own, so it runs on another worker.
- ``--shard K/N`` runs only the modules of shard K (1-based) of N. Modules are packed into shards
  by the seconds per module in ``tests/durations.json`` (longest first, each into the least
  loaded shard; ``--durations-file`` for another file). A module missing from the file counts as
  its number of tests times the mean seconds per test of the modules it has.
- ``--write-durations PATH`` writes the measured seconds per module, the input for that file.
- A serial run (``-n 0``) ends with a list of the tests that are not marked ``slow`` but took
  longer than ``SLOW_SECONDS``. Parallel runs leave it out: workers that share the cores make
  every test look several times slower than it is.
"""

from __future__ import annotations

import gc
import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

DURATIONS = Path(__file__).parent / "durations.json"
SLOW_SECONDS = 5.0
"""A test (with its share of a module-scoped fit) slower than this must be marked ``slow``."""

_module_seconds: defaultdict[str, float] = defaultdict(float)
_unmarked_slow: dict[str, float] = {}

Q_MATRIX = np.array(
    [
        [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 1, 0], [1, 0, 1], [0, 1, 1],
        [1, 1, 0], [1, 0, 1], [0, 1, 1],
        [1, 1, 1], [1, 1, 1],
    ]
)  # fmt: skip


@pytest.fixture
def q_matrix() -> np.ndarray:
    return Q_MATRIX


def numpy_loglik(result, responses) -> float:
    """Marginal log-likelihood recomputed without JAX."""
    probs = result.item_class_probs
    values = np.asarray(responses, dtype=float)
    observed = ~np.isnan(values)
    x = np.where(observed, values, 0)
    loglik = (observed * x) @ np.log(probs) + (observed * (1 - x)) @ np.log1p(-probs)
    return float(np.log(np.exp(loglik) @ result.class_probs).sum())


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("flexpydcm")
    group.addoption(
        "--shard",
        default=None,
        metavar="K/N",
        help="Run only shard K (1-based) of N; modules are balanced by --durations-file.",
    )
    group.addoption(
        "--durations-file",
        default=str(DURATIONS),
        metavar="PATH",
        help="Seconds per test module (JSON) that balance --shard (default: tests/durations.json).",
    )
    group.addoption(
        "--write-durations",
        default=None,
        metavar="PATH",
        help="Write the measured seconds per test module to PATH (JSON).",
    )


def _module(item: pytest.Item) -> str:
    return item.path.stem


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Record each test's module and ``slow`` mark in its reports (read in the main process)."""
    for item in items:
        item.user_properties.append(("test_module", _module(item)))
        item.user_properties.append(("slow", item.get_closest_marker("slow") is not None))


def _parse_shard(value: str) -> tuple[int, int]:
    try:
        k, n = (int(part) for part in value.split("/"))
    except ValueError:
        raise pytest.UsageError(f"--shard must look like K/N, got {value!r}") from None
    if not 1 <= k <= n:
        raise pytest.UsageError(f"--shard needs 1 <= K <= N, got {value!r}")
    return k, n


def assign_shards(seconds: dict[str, float], n_shards: int) -> dict[str, int]:
    """Pack modules into ``n_shards`` shards: longest first, each into the least loaded shard.

    Ties are broken by name so every xdist worker gets the same assignment.
    """
    load = [0.0] * n_shards
    shard_of = {}
    for name in sorted(seconds, key=lambda g: (-seconds[g], g)):
        target = min(range(n_shards), key=lambda s: (load[s], s))
        shard_of[name] = target
        load[target] += seconds[name]
    return shard_of


def module_seconds(known: dict[str, float], counts: dict[str, int]) -> dict[str, float]:
    """Seconds of each collected module: from ``known``, else its tests at the mean per test.

    The mean is taken over the collected modules that ``known`` has (1 s if it has none), so a
    module missing from the durations file weighs like an average one rather than next to
    nothing.
    """
    measured = [g for g in counts if g in known]
    n_tests = sum(counts[g] for g in measured)
    per_test = sum(float(known[g]) for g in measured) / n_tests if n_tests else 1.0
    return {g: float(known[g]) if g in known else c * per_test for g, c in counts.items()}


class _ShardPlugin:
    """Deselects the modules of other shards (after ``-m``/``-k`` selection)."""

    def __init__(self, k: int, n: int, durations: Path) -> None:
        self.k, self.n, self.durations = k, n, durations

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> None:
        path = self.durations
        known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        counts: defaultdict[str, int] = defaultdict(int)
        for item in items:
            counts[_module(item)] += 1
        seconds = module_seconds(known, counts)
        shard_of = assign_shards(seconds, self.n)
        keep = [item for item in items if shard_of[_module(item)] == self.k - 1]
        drop = [item for item in items if shard_of[_module(item)] != self.k - 1]
        if drop:
            config.hook.pytest_deselected(items=drop)
            items[:] = keep


def pytest_configure(config: pytest.Config) -> None:
    shard = config.getoption("--shard")
    if shard:
        plugin = _ShardPlugin(*_parse_shard(shard), Path(config.getoption("--durations-file")))
        config.pluginmanager.register(plugin, "flexpydcm-shard")


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    props = dict(report.user_properties)
    if "test_module" not in props:
        return
    _module_seconds[str(props["test_module"])] += report.duration
    if report.when == "call" and not props["slow"] and report.duration > SLOW_SECONDS:
        _unmarked_slow[report.nodeid] = report.duration


def pytest_sessionfinish(session: pytest.Session) -> None:
    path = session.config.getoption("--write-durations")
    if path and not hasattr(session.config, "workerinput"):
        rounded = {g: round(s, 1) for g, s in sorted(_module_seconds.items())}
        Path(path).write_text(json.dumps(rounded, indent=2) + "\n", encoding="utf-8")


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    # The threshold is for serial runs; with xdist workers competing for the cores it is not.
    if getattr(terminalreporter.config.option, "numprocesses", None) or not _unmarked_slow:
        return
    terminalreporter.section(f"tests over {SLOW_SECONDS:g} s not marked slow")
    for nodeid, seconds in sorted(_unmarked_slow.items(), key=lambda kv: -kv[1]):
        terminalreporter.write_line(f"{seconds:8.1f}s  {nodeid}")


@pytest.fixture(autouse=True, scope="module")
def _release_jax_compilations() -> Iterator[None]:
    """Drop compiled JAX executables after each test module, so memory does not grow all session.

    Later modules recompile what they use (from the persistent compilation cache when
    ``JAX_COMPILATION_CACHE_DIR`` is set, as in CI).
    """
    yield
    jax.clear_caches()
    gc.collect()

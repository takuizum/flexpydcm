"""CI sharding (tests/conftest.py): every module lands in exactly one shard, loads are balanced."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.conftest import DURATIONS, _parse_shard, assign_shards, module_seconds

DURATIONS_FAST = DURATIONS.parent / "durations-fast.json"


def test_longest_first_into_least_loaded_shard() -> None:
    seconds = {"a": 10.0, "b": 7.0, "c": 6.0, "d": 4.0, "e": 3.0}
    assert assign_shards(seconds, 2) == {"a": 0, "b": 1, "c": 1, "d": 0, "e": 1}


def test_assignment_is_deterministic_under_ties() -> None:
    seconds = {name: 1.0 for name in "edcba"}
    assert assign_shards(seconds, 2) == assign_shards(dict(sorted(seconds.items())), 2)
    assert assign_shards(seconds, 2) == {"a": 0, "b": 1, "c": 0, "d": 1, "e": 0}


# The full tier runs in 2 shards per Python, the fast tier in 3 (.github/workflows/ci.yml).
@pytest.mark.parametrize(("path", "n_shards"), [(DURATIONS, 2), (DURATIONS_FAST, 3)])
def test_committed_durations_split_into_balanced_shards(path: Path, n_shards: int) -> None:
    seconds = json.loads(path.read_text(encoding="utf-8"))
    shard_of = assign_shards(seconds, n_shards)
    assert set(shard_of) == set(seconds)
    load = [sum(s for g, s in seconds.items() if shard_of[g] == k) for k in range(n_shards)]
    # Greedy packing is within the largest module of the ideal split.
    assert max(load) - sum(load) / n_shards <= max(seconds.values())


def test_unmeasured_module_weighs_its_tests_at_the_mean_per_test() -> None:
    known = {"a": 100.0, "b": 20.0, "gone": 5000.0}
    counts = {"a": 10, "b": 2, "new": 3}
    # (100 + 20) / (10 + 2) = 10 s per test; a module no longer collected does not count.
    assert module_seconds(known, counts) == {"a": 100.0, "b": 20.0, "new": 30.0}
    assert module_seconds({}, {"x": 4}) == {"x": 4.0}


@pytest.mark.parametrize("value", ["3", "0/4", "5/4", "a/b"])
def test_bad_shard_option(value: str) -> None:
    with pytest.raises(pytest.UsageError):
        _parse_shard(value)

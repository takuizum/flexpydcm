"""``enable_compilation_cache``: the cache is written, read back, and changes no estimate.

Compile times are not asserted (they depend on the machine and its load). What makes the second
process faster is checked instead: JAX reports that every program came from the cache.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from collections.abc import Iterator
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from jax.experimental.compilation_cache import compilation_cache

import flexpydcm as fd
from flexpydcm.cache import default_cache_dir
from flexpydcm.errors import SpecificationError

SCRIPT = """
import json, sys
from collections import Counter

import jax
import numpy as np

events = Counter()
jax.monitoring.register_event_listener(lambda name, **kwargs: events.update([name]))
jax.config.update("jax_enable_x64", True)

import flexpydcm as fd

fd.enable_compilation_cache(sys.argv[1])
q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]])
responses = np.random.default_rng(1).integers(0, 2, size=(200, 6))
result = fd.fit(fd.Model.uniform(fd.GDINA(), q_matrix=q), responses)
print(json.dumps({
    "loglik": result.loglik,
    "probs": np.asarray(result.item_class_probs).tolist(),
    "hits": events["/jax/compilation_cache/cache_hits"],
    "misses": events["/jax/compilation_cache/cache_misses"],
}))
"""


@pytest.fixture
def restore_jax_config() -> Iterator[None]:
    names = (
        "jax_compilation_cache_dir",
        "jax_persistent_cache_min_compile_time_secs",
        "jax_compilation_cache_max_size",
    )
    before = {name: getattr(jax.config, name) for name in names}
    # CI sets a size limit, with which JAX needs the `filelock` package to write any entry.
    jax.config.update("jax_compilation_cache_max_size", -1)
    compilation_cache.reset_cache()
    yield
    for name, value in before.items():
        jax.config.update(name, value)
    compilation_cache.reset_cache()
    # Without `filelock`, JAX warns once when it opens the cache again. Compile here, so that a
    # later test that turns warnings into errors does not get that warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jax.jit(lambda x: x + 1)(0.0).block_until_ready()


def _fit_in_new_process(cache: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("JAX_") or k == "JAX_PLATFORMS"}
    run = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(cache)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(run.stdout.splitlines()[-1])


@pytest.mark.slow
def test_second_process_reads_the_cache_and_gets_the_same_estimates(tmp_path: Path) -> None:
    first = _fit_in_new_process(tmp_path)
    entries = sorted(path.name for path in tmp_path.glob("*-cache"))
    second = _fit_in_new_process(tmp_path)

    assert entries and first["misses"] > 0 and first["hits"] == 0
    assert second["hits"] == first["misses"] and second["misses"] == 0
    assert sorted(path.name for path in tmp_path.glob("*-cache")) == entries
    assert second["loglik"] == first["loglik"]
    assert second["probs"] == first["probs"]


def test_changing_the_directory_takes_effect(tmp_path: Path, restore_jax_config: None) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    fd.enable_compilation_cache(old)
    jax.jit(lambda x: jnp.sin(x).sum())(jnp.arange(3.0))
    assert fd.enable_compilation_cache(new) == new.resolve()
    jax.jit(lambda x: jnp.cos(x).sum())(jnp.arange(3.0))
    assert any(new.glob("*-cache"))


def test_default_directory_and_negative_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_jax_config: None
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert default_cache_dir() == tmp_path / "flexpydcm" / "jax"
    assert fd.enable_compilation_cache() == (tmp_path / "flexpydcm" / "jax").resolve()
    with pytest.raises(SpecificationError):
        fd.enable_compilation_cache(tmp_path, min_compile_time=-1.0)


def test_import_leaves_the_jax_configuration_alone() -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("JAX_") or k == "JAX_PLATFORMS"}
    code = "import flexpydcm, jax; print(jax.config.jax_compilation_cache_dir)"
    run = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert run.stdout.strip() == "None"

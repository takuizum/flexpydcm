"""The flexpyctt functions re-exported by flexpydcm (they are validated by flexpyctt).

Only the dependency, the re-export and the passing of arguments are checked here.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

import flexpydcm as fd


def test_flexpyctt_is_required_within_one_minor_version() -> None:
    """Before 1.0 a flexpyctt minor release may break the API, so the range stays inside one."""
    path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    dependencies = tomllib.loads(path.read_text(encoding="utf-8"))["project"]["dependencies"]
    (requirement,) = [r for r in dependencies if r.startswith("flexpyctt")]
    match = re.fullmatch(r"flexpyctt>=0\.(\d+)(?:\.\d+)?,<0\.(\d+)", requirement)
    assert match is not None, requirement
    assert int(match.group(2)) == int(match.group(1)) + 1


def test_functions_are_re_exported_as_they_are() -> None:
    modules = {
        "flexpyctt.item_analysis": (
            "item_analysis",
            "coefficient_alpha",
            "coefficient_omega",
            "distractor_analysis",
            "score_responses",
            "AlphaResult",
            "OmegaResult",
        ),
        "flexpyctt.dif": ("mantel_haenszel", "logistic_dif", "DIFResult"),
    }
    for module, names in modules.items():
        for name in names:
            assert name in fd.__all__
            assert getattr(fd, name).__module__ == module


def test_arguments_and_results_pass_through() -> None:
    rng = np.random.default_rng(1)
    options = pd.DataFrame(rng.integers(1, 4, size=(200, 6)), columns=list("abcdef"))
    key = dict.fromkeys("abcdef", 1)
    scores = fd.score_responses(options, key=key)
    assert_frame_equal(scores, (options == 1).astype(float), check_dtype=False)
    assert list(fd.item_analysis(scores)["item"]) == list("abcdef")
    assert np.isfinite(fd.coefficient_alpha(scores).alpha)
    assert np.isfinite(fd.coefficient_omega(scores).omega)
    assert len(fd.distractor_analysis(options, key=key, n_groups=2)) > 0
    group = np.where(np.arange(200) % 2 == 0, "r", "f")
    for function in (fd.mantel_haenszel, fd.logistic_dif):
        assert isinstance(function(scores, group=group, focal="f"), fd.DIFResult)

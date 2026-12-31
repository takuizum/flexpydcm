"""Compare equipercentile equating with the R package equate.

``equate::equate(type = "equipercentile")`` gets the distributions of the total scores that
``equate_observed_scores()`` equates, as frequencies: two forms with different items and numbers of
items, in the new, the old and a synthetic population. Distributions with scores without
probability are compared too.

Run with ``uv run python benchmarks/compare_equating.py``; ``--write-reference`` saves the results
for ``tests/test_equating.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import (  # noqa: E402
    EM,
    GDINA,
    EquatingResult,
    FitResult,
    Model,
    equate_observed_scores,
    fit,
    simulate,
)
from flexpydcm._equating import equipercentile  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(equate); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "in.json"), simplifyVector = FALSE)
table <- function(p) as.freqtab(cbind(seq_along(p) - 1, unlist(p) * 1e6))
out <- lapply(cases, function(case) equate(table(case$new), table(case$old),
                                           type = "equipercentile")$concordance$yx)
write(toJSON(out, digits = NA), file.path(dir, "out.json"))
cat(as.character(packageVersion("equate")), "\n")
"""

ITEMS = {"new": [[1, 0], [0, 1], [1, 1]] * 4, "old": [[1, 0], [0, 1], [1, 1]] * 5}
GUESSING = {"new": 0.25, "old": 0.15}
CLASS_PROBS = {"new": [0.4, 0.2, 0.2, 0.2], "old": [0.1, 0.2, 0.2, 0.5]}
POPULATIONS: dict[str, dict[str, object]] = {
    "new": {"population": "new"},
    "old": {"population": "old"},
    "synthetic": {"population": "synthetic", "synthetic_weight": 0.3},
}
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "equating.json"


def fit_forms(n_persons: int = 1000) -> dict[str, FitResult]:
    """Fit both forms, answered by populations with different class proportions.

    By plain EM at the default tolerance, whose score distributions R equate took for the
    reference.
    """
    fits = {}
    for g, (form, rows) in enumerate(ITEMS.items()):
        names = [f"{form}{j + 1}" for j in range(len(rows))]
        spec = Model.uniform(GDINA(), q_matrix=pd.DataFrame(rows, names, ["A1", "A2"]))
        data = simulate(
            spec, n_persons, guessing=GUESSING[form], class_probs=CLASS_PROBS[form], seed=50 + g
        )
        fits[form] = fit(spec, data.responses, method=EM(squarem=False), se=None)
    return fits


def equate_populations(fits: dict[str, FitResult]) -> dict[str, EquatingResult]:
    """Equate the forms in every population."""
    return {
        name: equate_observed_scores(fits["new"], fits["old"], **options)  # type: ignore[arg-type]
        for name, options in POPULATIONS.items()
    }


def main(*, write_reference: bool = False) -> None:
    """Run equate and print the largest differences."""
    cases = {
        name: {
            "new": result.new_distribution["probability"].tolist(),
            "old": result.old_distribution["probability"].tolist(),
        }
        for name, result in equate_populations(fit_forms()).items()
    }
    cases["zeros"] = {
        "new": [0.1, 0.0, 0.2, 0.3, 0.0, 0.4],
        "old": [0.0, 0.25, 0.0, 0.0, 0.3, 0.45, 0.0],
    }
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "in.json").write_text(json.dumps(cases))
        (tmp / "equate.R").write_text(R_SCRIPT)
        run = subprocess.run(
            ["Rscript", str(tmp / "equate.R"), str(tmp)],
            capture_output=True,
            text=True,
            check=False,
        )
        if run.returncode:
            raise RuntimeError(run.stderr)
        equated = json.loads((tmp / "out.json").read_text())
    print(f"equate {run.stdout.split()[-1]}")
    for name, case in cases.items():
        ours = equipercentile(np.array(case["new"]), np.array(case["old"]))
        print(name, f"max |difference| {np.abs(ours - equated[name]).max():.1e}")
        print("  ours", ours.round(3), "\n  R   ", np.round(equated[name], 3))
    if write_reference:
        saved = {name: {**case, "equated": equated[name]} for name, case in cases.items()}
        REFERENCE_PATH.write_text(
            json.dumps({"equate_version": run.stdout.split()[-1], "cases": saved})
        )
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

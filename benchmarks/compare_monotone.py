"""Compare monotone item models (``monotone=True``) with R GDINA ``mono.constraint = TRUE``.

Cases:

- ``ecpe_gdina``: the ECPE data, G-DINA with every item monotone. Without the constraint E1
  has a lower success probability for masters of ``morphosyntactic`` alone than for
  non-masters of both attributes;
- ``simulated_gdina``: simulated DINA responses (guessing = slip = 0.2) on four attributes
  (items requiring one to four of them), fitted by G-DINA with every item monotone except the
  last two (``mono.constraint`` per item in GDINA). The constraint lowers the log-likelihood
  by 15;
- ``reversed_dina``: simulated DINA responses with two items reversed (non-masters answer
  correctly with probability 0.8, masters 0.1), fitted by DINA with every item monotone. Those
  items end with guessing = 1 - slip.

The log-likelihood, the number of parameters, the success probability of every item and class
and the class proportions are compared. Both use the saturated attribute distribution.

GDINA maximizes each item under the order with a general constrained optimizer, which keeps
the inequalities only up to its tolerance: in ``reversed_dina`` it ends with masters 5e-7
below non-masters on the reversed items, a log-likelihood 5e-4 above the constrained maximum,
and never meets its convergence criterion (it stops at ``maxitr``). flexpydcm's M-step is
the exact isotonic regression and its estimates satisfy the order exactly. ``violation`` is
the largest order violation in GDINA's estimates.

The constrained likelihood can have several local maxima. On noisy data (for example DINA
with guessing = slip = 0.45 and 300 persons) flexpydcm and GDINA, starting from different
values, can stop at different maxima, each a fixed point of the other's EM; such data are not
used here.

Run with ``uv run python benchmarks/compare_monotone.py``; ``--write-reference`` saves the
R results for ``tests/test_monotone.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, EM, GDINA, FitResult, Model, fit, simulate  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402
from flexpydcm.datasets import load_ecpe  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(GDINA); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
out <- list()
for (case in cases) {
  X <- as.matrix(read.csv(file.path(dir, paste0(case$name, "_x.csv")), header = FALSE))
  Q <- as.matrix(read.csv(file.path(dir, paste0(case$name, "_q.csv")), header = FALSE))
  f <- GDINA(X, Q, model = case$model, mono.constraint = unlist(case$mono), verbose = 0,
             control = list(conv.crit = 1e-10, maxitr = 5000))
  out[[case$name]] <- list(
    loglik = as.numeric(logLik(f)), npar = extract(f, "npar"),
    patterns = extract(f, "attributepattern"),
    item_class_probs = extract(f, "LCprob.parm"),
    class_probs = c(extract(f, "posterior.prob")), n_iter = extract(f, "nitr"))
}
write(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

CASES = ("ecpe_gdina", "simulated_gdina", "reversed_dina")
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "monotone.json"


@cache
def case(name: str) -> tuple[Model, pd.DataFrame, str]:
    """Model specification, responses and GDINA model name of a case."""
    if name == "ecpe_gdina":
        data = load_ecpe()
        return Model.uniform(GDINA(monotone=True), q_matrix=data.q_matrix), data.responses, "GDINA"
    if name == "simulated_gdina":
        q_matrix = np.array(
            [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 0], [0, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 1],
             [1, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 1, 1, 1],
             [1, 1, 0, 0]]
        )  # fmt: skip
        truth = Model.uniform(DINA(), q_matrix=q_matrix)
        responses = simulate(truth, 2000, guessing=0.2, slip=0.2, seed=1).responses
        n_items = len(q_matrix)
        models = {item: GDINA(monotone=j < n_items - 2) for j, item in enumerate(truth.item_names)}
        return Model.from_items(models, q_matrix=q_matrix), responses, "GDINA"
    q_matrix = np.tile([[1, 0], [0, 1], [1, 1]], (4, 1))
    truth = Model.uniform(DINA(), q_matrix=q_matrix)
    responses = simulate(truth, 1000, guessing=0.2, slip=0.1, seed=1).responses
    responses.iloc[:, [2, 5]] = 1 - responses.iloc[:, [2, 5]]
    return Model.uniform(DINA(monotone=True), q_matrix=q_matrix), responses, "DINA"


@cache
def our_fit(name: str) -> FitResult:
    """flexpydcm's fit of a case."""
    spec, responses, _ = case(name)
    return fit(spec, responses, method=EM(tol=1e-10, max_iter=50000), se=None)


def differences(name: str, r: dict[str, Any]) -> dict[str, float]:
    """Differences from GDINA: signed log-likelihood (flexpydcm minus GDINA), largest absolute
    differences of the item-by-class and class probabilities, and the largest order violation
    in GDINA's estimates (a success probability above that of a class with more of the item's
    attributes)."""
    result = our_fit(name)
    r_patterns = np.asarray(r["patterns"])
    order = [
        int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
        for row in attribute_patterns(result.spec.n_attributes)
    ]
    r_probs = np.asarray(r["item_class_probs"])[:, order]
    patterns = attribute_patterns(result.spec.n_attributes)
    violation = 0.0
    for j, (_, item_model) in enumerate(result.spec.items):
        if item_model.monotone:
            required = patterns[:, result.spec.q_matrix[j] == 1]
            below = (required[:, None, :] <= required[None, :, :]).all(axis=2)
            violation = max(
                violation, float((r_probs[j][:, None] - r_probs[j][None, :])[below].max())
            )
    return {
        "violation": violation,
        "loglik": result.loglik - r["loglik"],
        "item_class_probs": float(np.abs(result.item_class_probs - r_probs).max()),
        "class_probs": float(
            np.abs(result.class_probs - np.asarray(r["class_probs"])[order]).max()
        ),
    }


def run_r() -> tuple[str, dict[str, Any]]:
    """Fit every case with GDINA; return its version and the results."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        arguments = []
        for name in CASES:
            spec, responses, model = case(name)
            np.savetxt(tmp / f"{name}_x.csv", responses.to_numpy(), fmt="%d", delimiter=",")
            np.savetxt(tmp / f"{name}_q.csv", spec.q_matrix, fmt="%d", delimiter=",")
            mono = [bool(item_model.monotone) for _, item_model in spec.items]
            arguments.append({"name": name, "model": model, "mono": mono})
        (tmp / "cases.json").write_text(json.dumps(arguments))
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        ).stdout.split()[-1]
        return f"GDINA {version}", json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Fit every case with flexpydcm and GDINA and print the differences."""
    version, reference = run_r()
    print(version)
    print(
        f"{'case':16s} {'loglik':>12s} {'npar':>7s} {'dLL':>9s} {'items':>8s} {'classes':>8s} "
        f"{'GDINA viol':>10s} {'iter':>5s}"
    )
    for name in CASES:
        r = reference[name]
        result = our_fit(name)
        diff = differences(name, r)
        print(
            f"{name:16s} {result.loglik:12.4f} {result.n_params:>3d}/{r['npar']:<3d} "
            f"{diff['loglik']:+9.1e} {diff['item_class_probs']:8.1e} {diff['class_probs']:8.1e} "
            f"{diff['violation']:10.1e} {r['n_iter']:>5d}"
        )
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps({"versions": version, "cases": reference}))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

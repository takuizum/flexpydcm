"""Compare fixed and equal item parameters with R GDINA and CDM.

Cases on the ECPE data (saturated attribute distribution):

- ``gdina_fixed_item``: G-DINA with all parameters of E1 fixed, against CDM ``gdina()`` with
  ``delta.fixed`` (which fixes whole items only);
- ``gdina_zero_interactions``: G-DINA with the interactions of E1, E3 and E7 fixed at 0,
  against GDINA ``GDINA(model = "UDF")`` with the interaction column removed from those items'
  design matrices;
- ``dina_equal_guessing``: DINA with one guessing parameter (intercept) for all items, and
- ``acdm_equal_lexical``: ACDM with the main effect of ``lexical`` equal across the items that
  require it, both against CDM ``gdina()`` with ``delta.designmatrix``.

For the first two the log-likelihood, the number of parameters, the success probability of
every item and class and the class proportions are compared. For equal parameters across items
neither GDINA nor CDM gives a usable reference: CDM's ``delta.designmatrix`` satisfies the
constraints but stops far below the maximum of the likelihood (its M-step is not a likelihood
maximization over the design-matrix parameters), so only the numbers of parameters and the
log-likelihoods are reported; flexpydcm's is higher. ``tests/test_constraints.py`` checks
those fits instead by the gradient of the marginal log-likelihood at the estimate and by
duplicated items, whose equal parameters reproduce the unconstrained fit.

Run with ``uv run python benchmarks/compare_constraints.py``; ``--write-reference`` saves the
R results for ``tests/test_constraints.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import ACDM, DINA, EM, GDINA, FitResult, Model, fit  # noqa: E402
from flexpydcm._design import attribute_patterns, compile_design  # noqa: E402
from flexpydcm.datasets import load_ecpe  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(GDINA); library(CDM); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
out <- list()
for (case in cases) {
  if (case$engine == "gdina_udf") {
    drop <- lapply(case$drop, function(v) unlist(v) + 1)
    models <- rep("GDINA", ncol(X))
    design <- vector("list", ncol(X))
    for (j in seq_len(ncol(X))) {
      design[[j]] <- designmatrix(sum(Q[j, ]), 0)
      if (length(drop[[j]]) > 0) {
        models[j] <- "UDF"
        design[[j]] <- design[[j]][, -drop[[j]], drop = FALSE]
      }
    }
    f <- GDINA(X, Q, model = models, design.matrix = design,
               linkfunc = rep("identity", ncol(X)), verbose = 0,
               control = list(conv.crit = 1e-10, maxitr = 20000))
    out[[case$name]] <- list(
      loglik = as.numeric(logLik(f)), npar = extract(f, "npar"),
      patterns = extract(f, "attributepattern"),
      item_class_probs = extract(f, "LCprob.parm"),
      class_probs = c(extract(f, "posterior.prob")))
    next
  }
  design <- NULL
  if (!is.null(case$design)) {
    design <- matrix(unlist(case$design), nrow = length(case$design), byrow = TRUE)
  }
  fixed <- NULL
  if (!is.null(case$fixed)) {
    fixed <- lapply(case$fixed, function(v) as.numeric(sapply(v, function(x)
      if (is.null(x)) NA else x)))
  }
  g <- gdina(X, Q, rule = case$rule, delta.designmatrix = design, delta.fixed = fixed,
             conv.crit = 1e-10, dev.crit = 1e-10, maxit = 20000,
             reduced.skillspace = FALSE, progress = FALSE)
  out[[case$name]] <- list(
    loglik = g$loglike, npar = g$Npars,
    patterns = unname(g$attribute.patt.splitted),
    item_class_probs = unname(IRT.irfprob(g)[, 2, ]),
    class_probs = unname(g$attribute.patt$class.prob))
}
write(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), as.character(packageVersion("CDM")), "\n")
"""


def _specs() -> dict[str, tuple[str, str, Callable[[], Model]]]:
    """Case name: (reference engine, CDM rule, model)."""
    q_matrix = load_ecpe().q_matrix
    lexical = list(q_matrix.index[q_matrix["lexical"] == 1])
    return {
        "gdina_fixed_item": (
            "cdm_fixed",
            "GDINA",
            lambda: Model.uniform(GDINA(), q_matrix=q_matrix).fix(
                item="E1",
                intercept=0.7,
                morphosyntactic=0.05,
                cohesive=0.1,
                **{"morphosyntactic:cohesive": 0.1},
            ),
        ),
        "gdina_zero_interactions": (
            "gdina_udf",
            "GDINA",
            lambda: (
                Model.uniform(GDINA(), q_matrix=q_matrix)
                .fix(item="E1", **{"morphosyntactic:cohesive": 0.0})
                .fix(item="E3", **{"morphosyntactic:lexical": 0.0})
                .fix(item="E7", **{"morphosyntactic:lexical": 0.0})
            ),
        ),
        "dina_equal_guessing": (
            "cdm_design",
            "DINA",
            lambda: Model.uniform(DINA(), q_matrix=q_matrix).equal_across_items(
                items=None, params=["intercept"]
            ),
        ),
        "acdm_equal_lexical": (
            "cdm_design",
            "ACDM",
            lambda: Model.uniform(ACDM(), q_matrix=q_matrix).equal_across_items(
                items=lexical, params=["lexical"]
            ),
        ),
    }


CASES = tuple(_specs())
COMPARED = ("gdina_fixed_item", "gdina_zero_interactions")
"""Cases with a reference that reaches the maximum likelihood."""
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "constraints.json"


def spec(name: str) -> Model:
    """Model specification of a case."""
    return _specs()[name][2]()


PROBABILITY_BOUNDS = {"gdina_fixed_item": 1e-10}
"""CDM lets a success probability of E12 reach 0, where flexpydcm (and GDINA) stop at the
default bound 1e-4; the comparison with CDM uses a smaller bound."""


@cache
def our_fit(name: str) -> FitResult:
    """flexpydcm's fit of a case."""
    method = EM(tol=1e-10, max_iter=20000, probability_bound=PROBABILITY_BOUNDS.get(name, 1e-4))
    return fit(spec(name), load_ecpe().responses, method=method)


def r_arguments(name: str) -> dict[str, Any]:
    """Arguments of a case for the R script."""
    engine, rule, _ = _specs()[name]
    design = compile_design(spec(name))
    real = np.flatnonzero(design.mask.ravel())
    arguments: dict[str, Any] = {"name": name, "engine": engine, "rule": rule}
    if engine == "gdina_udf":  # 0-based columns fixed at 0, per item
        assert not design.item_offset.any()
        arguments["drop"] = [
            np.flatnonzero(design.mask[j] & (design.entry_column[j] < 0)).tolist()
            for j in range(design.mask.shape[0])
        ]
    elif engine == "cdm_design":
        arguments["design"] = design.item_map[real].tolist()
    else:  # whole items fixed
        fixed = np.where(design.entry_column >= 0, np.nan, design.item_offset)
        arguments["fixed"] = [
            [None if np.isnan(v) else float(v) for v in fixed[j, design.mask[j]]]
            for j in range(design.mask.shape[0])
        ]
    return arguments


def differences(name: str, r: dict[str, Any]) -> dict[str, float]:
    """Differences between flexpydcm and the reference for one case.

    ``loglik`` is signed (flexpydcm minus the reference); the others are the largest absolute
    differences.
    """
    result = our_fit(name)
    r_patterns = np.asarray(r["patterns"])
    order = [
        int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
        for row in attribute_patterns(result.spec.n_attributes)
    ]
    return {
        "loglik": result.loglik - r["loglik"],
        "item_class_probs": float(
            np.abs(result.item_class_probs - np.asarray(r["item_class_probs"])[:, order]).max()
        ),
        "class_probs": float(
            np.abs(result.class_probs - np.asarray(r["class_probs"])[order]).max()
        ),
    }


def run_r() -> tuple[str, dict[str, Any]]:
    """Fit every case in R; return the package versions and the results."""
    dataset = load_ecpe()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", dataset.responses.to_numpy(), fmt="%d", delimiter=",")
        np.savetxt(tmp / "q.csv", dataset.q_matrix.to_numpy(), fmt="%d", delimiter=",")
        (tmp / "cases.json").write_text(json.dumps([r_arguments(name) for name in CASES]))
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        ).stdout.split()
        return f"GDINA {version[-2]}, CDM {version[-1]}", json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Fit every case with flexpydcm and R and print the differences."""
    versions, reference = run_r()
    print(versions)
    print(f"{'case':24s} {'loglik':>12s} {'npar':>7s} {'dLL':>9s} {'items':>8s} {'classes':>8s}")
    for name in CASES:
        r = reference[name]
        result = our_fit(name)
        diff = differences(name, r)
        print(
            f"{name:24s} {result.loglik:12.4f} {result.n_params:>3d}/{r['npar']:<3d} "
            f"{diff['loglik']:+9.1e} {diff['item_class_probs']:8.1e} {diff['class_probs']:8.1e}"
        )
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps({"versions": versions, "cases": reference}))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

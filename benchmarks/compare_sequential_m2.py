"""Compare the limited-information fit of sequential models with R GDINA ``modelfit()``.

The data are GDINA's ``sim21seqDINA`` (see ``compare_sequential.py``; 21 items with responses
0, 1, 2 or 0, 1; 40 steps, 5 attributes). Cases: the sequential DINA, G-DINA and A-CDM, and
the DINA and the G-DINA with 5% of the responses set missing. For a sequential fit
``modelfit()`` reports the statistic of Maydeu-Olivares & Joe (2014) for polytomous scores
(means and cross-products of the item scores), RMSEA2 and SRMSR.

- at GDINA's estimates: flexpydcm's statistics evaluated at the processing functions
  (``LCpf.parm``) and the class proportions that GDINA estimated;
- end to end: flexpydcm's own fit.

The margins never identify a sequential model locally: the expected score of an item with
two steps is :math:`S_1 (1 + S_2)`, which does not change when :math:`S_1` is multiplied and
:math:`1 + S_2` divided by the same constant, so the rank of the Jacobian is below the number
of parameters :math:`q` by at least one for every item with more than one step (by 16 here,
one for each of the 16 such items). GDINA keeps df = s - q and
uses only s - q columns of the orthogonal complement of its Jacobian, so its M2 and RMSEA2
differ in every case; SRMSR is comparable. To compare M2 nevertheless, the R script takes the
matrices that ``modelfit()`` builds (Jacobian, covariance of the margins, residuals) and
evaluates the same quadratic form with the whole orthogonal complement of GDINA's Jacobian
(``m2_whole_complement``).

Run with ``uv run python benchmarks/compare_sequential_m2.py``; ``--write-reference`` saves
the R results for ``tests/test_sequential_m2.py``, which then runs without R (the data are in
``tests/reference/sequential.json``).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).parent))
from compare_sequential import load, missing_mask  # noqa: E402

from flexpydcm import ACDM, DINA, EM, GDINA, FitResult, ItemModel, Model, fit  # noqa: E402
from flexpydcm._data import prepare_responses  # noqa: E402
from flexpydcm._design import attribute_patterns, compile_design  # noqa: E402
from flexpydcm._m2 import M2Result, m2_statistic, step_rows  # noqa: E402
from flexpydcm._params import FreeParameterization  # noqa: E402
from flexpydcm._problem import build_problem  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(GDINA); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
data <- sim21seqDINA
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
# Keep the matrices modelfit() builds: the Jacobian of the margins (delt), their covariance
# (Xi2), the sample margins (p), the model-implied ones (e) and the part of the orthogonal
# complement of the Jacobian that GDINA uses (deltac).
kept <- new.env()
suppressMessages(trace("modelfit", where = asNamespace("GDINA"), print = FALSE, exit = quote(
  for (name in c("delt", "Xi2", "p", "e", "deltac", "N"))
    assign(name, get(name), envir = get("kept", envir = globalenv())))))
out <- list()
for (case in cases) {
  X <- data$simdat
  if (case$missing) {
    M <- as.matrix(read.csv(file.path(dir, "missing.csv"), header = FALSE))
    X[M == 1] <- NA
  }
  f <- GDINA(X, data$simQ, model = case$model, sequential = TRUE, verbose = 0,
             control = list(conv.crit = 1e-10, maxitr = 20000))
  m <- GDINA::modelfit(f, CI = 0.9)
  # The same quadratic form with the whole orthogonal complement of GDINA's Jacobian.
  s <- svd(kept$delt, nu = nrow(kept$delt))
  rank <- sum(s$d > max(dim(kept$delt)) * .Machine$double.eps * s$d[1])
  complement <- s$u[, (rank + 1):nrow(kept$delt), drop = FALSE]
  r <- kept$p - kept$e
  quadratic <- function(B) c(kept$N * t(r) %*% B %*% solve(t(B) %*% kept$Xi2 %*% B) %*% t(B) %*% r)
  stopifnot(isTRUE(all.equal(quadratic(kept$deltac), c(m$M2))))
  out[[case$name]] <- list(
    patterns = extract(f, "attributepattern"),
    step_probs = unname(extract(f, "LCpf.parm")),
    class_probs = c(extract(f, "posterior.prob")),
    npar = unbox(extract(f, "npar")),
    jacobian_rank = unbox(rank), m2_whole_complement = unbox(quadratic(complement)),
    statistics = list(m2 = unbox(c(m$M2)), df = unbox(m$M2.df), p = unbox(c(m$M2.pvalue)),
                      rmsea = unbox(m$RMSEA2), rmsea_5 = unbox(m$RMSEA2.CI[1]),
                      rmsea_95 = unbox(m$RMSEA2.CI[2]), srmsr = unbox(m$SRMSR)))
}
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

CASES: dict[str, tuple[ItemModel, bool]] = {
    "dina": (DINA(), False),
    "dina_missing": (DINA(), True),
    "gdina": (GDINA(), False),
    "gdina_missing": (GDINA(), True),
    "acdm": (ACDM(), False),
}
"""Case name: (item model, 5% missing responses)."""
STATISTICS = ("m2", "df", "p", "rmsea", "rmsea_5", "rmsea_95", "srmsr")
DATA_PATH = Path(__file__).parents[1] / "tests" / "reference" / "sequential.json"
REFERENCE_PATH = DATA_PATH.with_name("sequential_m2.json")


def case_data(name: str) -> tuple[Model, pd.DataFrame]:
    """Model specification and responses of a case."""
    responses, q_matrix = load(json.loads(DATA_PATH.read_text())["data"])
    item_model, missing = CASES[name]
    if missing:
        responses = responses.mask(missing_mask(responses.shape))
    return Model.sequential(item_model, q_matrix=q_matrix), responses


def at_estimates(name: str, r: dict[str, Any]) -> M2Result:
    """flexpydcm's statistics of a case at GDINA's estimates."""
    spec, responses = case_data(name)
    design = compile_design(spec)
    problem = build_problem(design, *prepare_responses(spec, responses)[:2])
    r_patterns = np.asarray(r["patterns"])
    order = [
        int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
        for row in attribute_patterns(spec.n_attributes)
    ]
    parameterization, theta = FreeParameterization.from_probabilities(
        design, np.asarray(r["step_probs"])[:, order], np.asarray(r["class_probs"])[order]
    )
    return m2_statistic(
        parameterization,
        theta,
        problem,
        level=0.9,
        steps=step_rows(design.item_source, design.item_step),
    )


_fits: dict[str, FitResult] = {}


def our_fit(name: str) -> FitResult:
    """flexpydcm's fit of a case."""
    if name not in _fits:
        spec, responses = case_data(name)
        _fits[name] = fit(spec, responses, method=EM(tol=1e-10, max_iter=20000), se=None)
    return _fits[name]


def run_r() -> tuple[str, dict[str, Any]]:
    """Fit every case with GDINA; return its version and the results."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "cases.json").write_text(
            json.dumps(
                [
                    {"name": name, "model": type(model).__name__, "missing": missing}
                    for name, (model, missing) in CASES.items()
                ]
            )
        )
        np.savetxt(
            tmp / "missing.csv", missing_mask((2000, 21)).astype(int), fmt="%d", delimiter=","
        )
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        ).stdout.split()[-1]
        return f"GDINA {version}", json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Run GDINA and print the statistics side by side."""
    version, reference = run_r()
    print(version)
    for name in CASES:
        r = reference[name]
        at = at_estimates(name, r)
        rows = {
            "GDINA": r["statistics"],
            "flexpydcm at GDINA est.": dict(
                zip(
                    STATISTICS,
                    [at.m2, at.df, at.p, at.rmsea, at.rmsea_lower, at.rmsea_upper, at.srmsr],
                    strict=True,
                )
            ),
            "flexpydcm fit": our_fit(name).m2(case_data(name)[1]).iloc[0].to_dict(),
        }
        print(
            f"{name}: {r['npar']} parameters; rank of the Jacobian: GDINA's "
            f"{r['jacobian_rank']}, flexpydcm's {231 - at.df}; M2 from GDINA's matrices with the "
            f"whole orthogonal complement {r['m2_whole_complement']:.7f} "
            f"(relative difference from flexpydcm at GDINA's estimates "
            f"{abs(at.m2 / r['m2_whole_complement'] - 1):.1e})"
        )
        print("  " + " ".join(f"{s:>12}" for s in STATISTICS))
        for label, values in rows.items():
            print("  " + " ".join(f"{values[s]:12.7f}" for s in STATISTICS) + f"  {label}")
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps({"versions": version, "cases": reference}))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

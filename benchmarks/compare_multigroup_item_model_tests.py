"""Compare the item-level tests of reduced models in multiple-group fits with R GDINA.

The data of ``compare_multigroup.py``: two groups with different attribute distributions, and two
items that work differently in the second group. The saturated G-DINA model is fitted

- ``shared``: with every item shared across groups. GDINA's ``modelcomp()`` has no argument for the
  groups: it tests every item once, from the fit to all persons. ``modelcomp(method = "Wald",
  Wald.args = list(SE.type = 3))`` (the covariance from the scores of the item parameters and of
  the class proportions of every group) is compared with ``test="wald"``, and the deviances of the
  reduced models refitted by ``GDINA(group =)`` with ``test="lr"``.
- ``freed``: with the two items free across groups. In GDINA such an item is one *virtual* item per
  group, missing for the persons of the other group, and ``modelcomp()`` tests every virtual item
  by itself. flexpydcm tests the item once (the reduced model holds in every group). The R script
  computes this joint Wald statistic from GDINA's estimates and their covariance
  (``extract(what = "catprob.cov", SE.type = 3)``), and refits the model with both virtual items
  replaced. The shared items are compared with ``modelcomp()`` as above.

Run with ``uv run python benchmarks/compare_multigroup_item_model_tests.py``; ``--write-reference``
saves the results for ``tests/test_multigroup_item_model_tests.py``, which then runs without R.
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

from compare_multigroup import FREED, GROUPS, Q_MATRIX, simulate_groups  # noqa: E402

from flexpydcm import ACDM, DINA, DINO, EM, GDINA, LLM, RRUM, Model, Saturated, fit  # noqa: E402
from flexpydcm.result import FitResult  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(GDINA))
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
g <- scan(file.path(dir, "g.csv"), quiet = TRUE)
freed <- scan(file.path(dir, "freed.csv"), quiet = TRUE)
control <- list(conv.crit = 1e-9, maxitr = 10000)
models <- c("DINA", "DINO", "ACDM", "LLM", "RRUM")
J <- nrow(Q)
tested <- which(rowSums(Q) > 1)

# Virtual items: a freed item keeps its column for group 1 and has a new one for group 2.
Xv <- cbind(X, X[, freed])
Xv[g == 2, freed] <- NA
Xv[g == 1, J + seq_along(freed)] <- NA
Qv <- rbind(Q, Q[freed, ])

restrictions <- function(K, model) {
  patterns <- attributepattern(K)
  D <- switch(model,
    DINA = cbind(1, rowSums(patterns) == K), DINO = cbind(1, rowSums(patterns) > 0),
    cbind(1, patterns))
  t(MASS::Null(D))
}
joint_wald <- function(f, rows, model) {
  covariance <- extract(f, "catprob.cov", SE.type = 3)
  index <- covariance$index
  loc <- unlist(lapply(rows, function(j) index$loc[index$cat == j]))
  p <- unlist(extract(f, "catprob.parm")[rows])
  estimate <- switch(model, LLM = qlogis(p), RRUM = log(p), p)
  slope <- switch(model, LLM = 1 / (p * (1 - p)), RRUM = 1 / p, rep(1, length(p)))
  V <- diag(slope) %*% as.matrix(covariance$cov)[loc, loc] %*% diag(slope)
  R <- kronecker(diag(length(rows)), restrictions(sum(Qv[rows[1], ]), model))
  b <- R %*% estimate
  c(t(b) %*% MASS::ginv(R %*% V %*% t(R)) %*% b, nrow(R))
}

run <- function(X, Q, rows_of) {
  f <- GDINA(X, Q, group = g, model = "GDINA", verbose = 0, control = control)
  wald <- modelcomp(f, method = "Wald", Wald.args = list(SE.type = 3))
  x2 <- df <- lr <- matrix(NA, length(tested), length(models))
  for (i in seq_along(tested)) {
    rows <- rows_of(tested[i])
    for (m in seq_along(models)) {
      if (length(rows) == 1) {
        x2[i, m] <- wald$stats[i, m]
        df[i, m] <- wald$df[i, m]
      } else {
        joint <- joint_wald(f, rows, models[m])
        x2[i, m] <- joint[1]
        df[i, m] <- joint[2]
      }
      model <- rep("GDINA", nrow(Q))
      model[rows] <- models[m]
      h <- GDINA(X, Q, group = g, model = model, verbose = 0, control = control)
      lr[i, m] <- deviance(h) - deviance(f)
    }
  }
  # The R code of the joint test gives modelcomp()'s statistic for a single row.
  single <- sapply(models, function(m) joint_wald(f, tested[1], m)[1])
  check <- max(abs(single / wald$stats[1, ] - 1))
  list(deviance = unbox(deviance(f)), wald_x2 = x2, wald_df = df, lr_x2 = lr,
       modelcomp_check = unbox(check))
}
out <- list(
  items = tested - 1, models = models,
  shared = run(X, Q, function(j) j),
  freed = run(Xv, Qv, function(j) if (j %in% freed) c(j, J + match(j, freed)) else j))
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

MODELS = [DINA(), DINO(), ACDM(), LLM(), RRUM()]
CASES: dict[str, list[str]] = {"shared": [], "freed": FREED}
REFERENCE_PATH = (
    Path(__file__).parents[1] / "tests" / "reference" / "multigroup_item_model_tests.json"
)


def our_fit(case: str, responses: np.ndarray, labels: np.ndarray) -> FitResult:
    """flexpydcm's G-DINA fit with the items of the case free across groups."""
    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX).with_groups(g1=Saturated(), g2=Saturated())
    spec = spec.free_across_groups(items=CASES[case])
    result = fit(spec, responses, group=labels, method=EM(tol=1e-10, max_iter=20000), se="opg")
    assert isinstance(result, FitResult)
    return result


def as_matrix(table: pd.DataFrame, column: str) -> np.ndarray:
    """Values of a table of tests, shape (items, models)."""
    return table[column].to_numpy(dtype=float).reshape(-1, len(MODELS))


def main(*, write_reference: bool = False) -> None:
    """Run GDINA and print the largest differences from flexpydcm."""
    responses, labels = simulate_groups()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", responses, fmt="%d", delimiter=",")
        np.savetxt(tmp / "q.csv", Q_MATRIX, fmt="%d", delimiter=",")
        np.savetxt(tmp / "g.csv", [GROUPS.index(label) + 1 for label in labels], fmt="%d")
        np.savetxt(tmp / "freed.csv", [int(name.removeprefix("item")) for name in FREED], fmt="%d")
        (tmp / "fit.R").write_text(R_SCRIPT)
        run = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        )
        r: dict[str, Any] = json.loads((tmp / "out.json").read_text())
    version = run.stdout.strip().splitlines()[-1].strip()

    print(f"GDINA {version}, N={len(responses)}")
    for case in CASES:
        result = our_fit(case, responses, labels)
        wald = result.item_model_tests(models=MODELS)
        lr = result.item_model_tests(responses, group=labels, test="lr", models=MODELS)
        expected = {key: np.asarray(value) for key, value in r[case].items()}
        same_df = all(np.array_equal(as_matrix(t, "df"), expected["wald_df"]) for t in (wald, lr))
        print(
            f"{case}: deviance {result.deviance - expected['deviance']:+.1e}, Wald max relative "
            f"difference {np.abs(as_matrix(wald, 'x2') / expected['wald_x2'] - 1).max():.1e}, "
            f"LR max |difference| {np.abs(as_matrix(lr, 'x2') - expected['lr_x2']).max():.1e}, "
            f"df equal: {same_df}, R code of the joint test against modelcomp() "
            f"{expected['modelcomp_check']:.1e}"
        )

    if write_reference:
        REFERENCE_PATH.write_text(json.dumps({"gdina_version": version, **r}, indent=1) + "\n")
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

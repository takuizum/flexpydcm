"""Compare group-specific items and DIF tests of sequential models with R GDINA.

The data are GDINA's ``sim21seqDINA`` (see ``compare_sequential.py``; 21 items, 40 steps, 5
attributes), split at random into two groups; in the second group the score of item 14 (three
steps) is lowered by one for 30% of the persons, so that this item works differently. For the
sequential DINA and G-DINA every item is freed across groups in turn, with all its steps and
with the other items shared.

- Fit: the log-likelihood of ``GDINA(group =, sequential = TRUE)`` with the item of the second
  group moved to a column of its own (a virtual item), minus that of the fit with all items
  shared, against flexpydcm's likelihood ratio.
- Wald: GDINA's ``dif(sequential = TRUE, method = "wald", dif.items = <the steps of the item>,
  anchor.items = <the other steps>, SE.type = 3)`` tests every step by itself and leaves out
  the covariances between the groups' parameters; flexpydcm's statistic of a step with
  ``block_diagonal=True`` reproduces it.
- flexpydcm tests an item once, with all its steps and the whole covariance. This statistic is
  compared with the same quadratic form computed in R from the estimates and the covariance
  (``SE.type = 3``) of the model that ``dif()`` fits.

Run with ``uv run python benchmarks/compare_sequential_dif.py``; ``--write-reference`` saves
the R results for ``tests/test_sequential_dif.py``, which then runs without R (the data are in
``tests/reference/sequential.json``).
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

sys.path.insert(0, str(Path(__file__).parent))
from compare_sequential import load  # noqa: E402

from flexpydcm import DINA, EM, GDINA, FitResult, ItemModel, Model, Saturated, fit  # noqa: E402
from flexpydcm._dif import group_wald_test  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(GDINA); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
g <- scan(file.path(dir, "g.csv"), quiet = TRUE)
Q <- unname(as.matrix(sim21seqDINA$simQ))
control <- list(conv.crit = 1e-9, maxitr = 20000)
n_items <- ncol(X)
# Keep the model that dif() fits.
kept <- new.env()
suppressMessages(trace("WaldDIF", where = asNamespace("GDINA"), print = FALSE, exit = quote(
  assign("est", est, envir = get("kept", envir = globalenv())))))
out <- list()
for (model in c("DINA", "GDINA")) {
  shared <- GDINA(X, Q, group = g, model = model, sequential = TRUE, verbose = 0,
                  control = control)
  items <- list()
  for (j in seq_len(n_items)) {
    rows <- which(Q[, 1] == j)
    d <- GDINA::dif(X, Q, group = g, model = model, sequential = TRUE, method = "wald",
                    anchor.items = setdiff(seq_len(nrow(Q)), rows), dif.items = rows,
                    SE.type = 3, control = control)
    # All steps together with the whole covariance: the steps of group 1, then of group 2.
    delta <- extract(kept$est, "delta.parm")
    dcov <- extract(kept$est, "delta.cov", SE.type = 3)
    virtual <- seq_len(2 * length(rows))
    x <- unlist(delta[virtual], use.names = FALSE)
    loc <- unlist(lapply(virtual, function(i) dcov$index$loc[dcov$index$item == i]))
    v <- dcov$cov[loc, loc]
    p <- length(x) / 2
    R <- cbind(-diag(p), diag(p))
    joint <- c(t(R %*% x) %*% MASS::ginv(R %*% v %*% t(R)) %*% (R %*% x))
    # The item of group 2 as a virtual item of its own.
    X2 <- cbind(X, NA)
    X2[g == 2, n_items + 1] <- X2[g == 2, j]
    X2[g == 2, j] <- NA
    Q2 <- rbind(Q, cbind(n_items + 1, Q[rows, 2], Q[rows, -(1:2), drop = FALSE]))
    freed <- GDINA(X2, Q2, group = g, model = model, sequential = TRUE, verbose = 0,
                   control = control)
    items[[j]] <- list(step_x2 = d$test[["Wald stat."]], step_df = d$test$df,
                       joint_x2 = unbox(joint), loglik_freed = unbox(as.numeric(logLik(freed))),
                       npar_freed = unbox(extract(freed, "npar")))
  }
  out[[model]] <- list(loglik_shared = unbox(as.numeric(logLik(shared))),
                       npar_shared = unbox(extract(shared, "npar")), items = items)
}
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

MODELS: dict[str, ItemModel] = {"DINA": DINA(), "GDINA": GDINA()}
GROUPS = ("first", "second")
GROUP_SEED = 2027
DIF_ITEM = "item14"
DATA_PATH = Path(__file__).parents[1] / "tests" / "reference" / "sequential.json"
REFERENCE_PATH = DATA_PATH.with_name("sequential_dif.json")
METHOD = EM(tol=1e-10, max_iter=20000)


@cache
def grouped_data() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Responses (item 14 lowered in the second group), the Q-matrix and the group labels."""
    responses, q_matrix = load(json.loads(DATA_PATH.read_text())["data"])
    rng = np.random.default_rng(GROUP_SEED)
    second = rng.random(len(responses)) < 0.5
    lowered = second & (rng.random(len(responses)) < 0.3)
    responses = responses.copy()
    responses.loc[lowered, DIF_ITEM] = np.maximum(responses.loc[lowered, DIF_ITEM] - 1, 0)
    return responses, q_matrix, np.where(second, GROUPS[1], GROUPS[0])


def model_of(name: str) -> Model:
    """The two-group sequential model with all items shared."""
    _, q_matrix, _ = grouped_data()
    return Model.sequential(MODELS[name], q_matrix=q_matrix).with_groups(
        first=Saturated(), second=Saturated()
    )


@cache
def shared_fit(name: str) -> FitResult:
    """flexpydcm's fit with all items shared."""
    responses, _, labels = grouped_data()
    return fit(model_of(name), responses, group=labels, method=METHOD, se="opg")


@cache
def freed_fit(name: str, item: str) -> FitResult:
    """flexpydcm's fit with one item freed across groups."""
    responses, _, labels = grouped_data()
    spec = model_of(name).free_across_groups(items=[item])
    return fit(spec, responses, group=labels, method=METHOD, se="opg")


def step_statistics(name: str, item: str) -> np.ndarray:
    """Wald statistic and df of every step by itself, without the covariances between groups."""
    refit = freed_fit(name, item)
    steps = sorted(set(refit.parameters.loc[refit.parameters["item"] == item, "step"]))
    return np.array(
        [group_wald_test(refit, item, block_diagonal=True, step=int(h))[:2] for h in steps]
    )


def run_r() -> tuple[str, dict[str, Any]]:
    """Run GDINA; return its version and the results."""
    responses, _, labels = grouped_data()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", responses.to_numpy(), fmt="%d", delimiter=",")
        np.savetxt(tmp / "g.csv", [GROUPS.index(label) + 1 for label in labels], fmt="%d")
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        ).stdout.split()[-1]
        return f"GDINA {version}", json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Run GDINA and print the largest differences from flexpydcm."""
    version, reference = run_r()
    print(version)
    responses, _, labels = grouped_data()
    items = list(responses.columns)
    for name in MODELS:
        r = reference[name]
        base = shared_fit(name)
        step, joint, lr, df = [], [], [], []
        for item, r_item in zip(items, r["items"], strict=True):
            ours = step_statistics(name, item)
            step.append(np.abs(ours[:, 0] / np.asarray(r_item["step_x2"]) - 1).max())
            assert np.array_equal(ours[:, 1], r_item["step_df"])
            refit = freed_fit(name, item)
            joint.append(abs(group_wald_test(refit, item)[0] / r_item["joint_x2"] - 1))
            lr.append(
                abs(
                    2 * (refit.loglik - base.loglik)
                    - 2 * (r_item["loglik_freed"] - r["loglik_shared"])
                )
            )
            df.append(refit.n_params - base.n_params == r_item["npar_freed"] - r["npar_shared"])
        table = base.dif(responses, group=labels, test="lr")
        print(
            f"{name}: log-likelihood (all items shared) differs by "
            f"{abs(base.loglik - r['loglik_shared']):.1e}; LR max |difference| {max(lr):.1e}, "
            f"df equal {all(df)}; Wald of the steps (block diagonal) max relative difference "
            f"{max(step):.1e}; Wald of the items (whole covariance) {max(joint):.1e}"
        )
        print("  items with DIF (LR adj_p < 0.05):", list(table.loc[table["adj_p"] < 0.05, "item"]))
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps({"versions": version, "cases": reference}))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

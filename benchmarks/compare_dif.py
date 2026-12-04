"""Compare DIF tests with R GDINA and CDM.

The data of ``compare_multigroup.py``: two groups, and items 7 and 13 work differently in the
second group. For every item the model is fitted with that item freed across groups and the
others shared.

- Wald: GDINA's ``dif(method = "wald", anchor.items = <the other items>, dif.items = <item>,
  SE.type = 3)``. GDINA leaves out the covariances between the groups' parameters; flexpydcm's
  statistic with ``block_diagonal=True`` reproduces it, and its default (full covariance) is
  printed alongside.
- LR: the log-likelihoods of CDM's ``gdina(group =, invariance = <the other items>)``, with a
  tight convergence criterion, minus that of the fit with all items shared.

Run with ``uv run python benchmarks/compare_dif.py``; ``--write-reference`` saves the results
for ``tests/test_dif.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from compare_multigroup import GROUPS, Q_MATRIX, our_fit, simulate_groups  # noqa: E402

from flexpydcm import EM, fit  # noqa: E402
from flexpydcm._dif import group_wald_test  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(CDM))
suppressMessages(library(GDINA))
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
g <- scan(file.path(dir, "g.csv"), quiet = TRUE)
colnames(X) <- paste0("item", seq_len(ncol(X)))
J <- ncol(X)
out <- list()
for (model in c("DINA", "GDINA")) {
  wald <- matrix(NA, J, 2)
  loglik <- rep(NA, J)
  for (j in seq_len(J)) {
    d <- dif(X, Q, group = g, model = model, method = "wald", anchor.items = setdiff(1:J, j),
             dif.items = j, SE.type = 3, control = list(conv.crit = 1e-9, maxitr = 10000))
    wald[j, ] <- c(d$test[["Wald stat."]], d$test$df)
    f <- gdina(X, Q, group = g, invariance = colnames(X)[-j], rule = model,
               conv.crit = 1e-9, dev.crit = 1e-9, maxit = 10000, progress = FALSE)
    loglik[j] <- as.numeric(logLik(f))
  }
  base <- gdina(X, Q, group = g, rule = model, conv.crit = 1e-9, dev.crit = 1e-9,
                maxit = 10000, progress = FALSE)
  out[[model]] <- list(wald_x2 = wald[, 1], wald_df = wald[, 2], loglik_freed = loglik,
                       loglik_shared = unbox(as.numeric(logLik(base))))
}
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("CDM")), as.character(packageVersion("GDINA")), "\n")
"""

MODELS = ("DINA", "GDINA")
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "dif.json"
METHOD = EM(tol=1e-10, max_iter=20000)


def wald_statistics(model: str, responses: np.ndarray, labels: np.ndarray, items: list[str]):  # type: ignore[no-untyped-def]
    """flexpydcm's Wald statistics per item: (full covariance, block diagonal) x (x2, df, p)."""
    base = our_fit(model, "all", responses, labels)
    out = []
    for name in items:
        refit = fit(
            base.spec.free_across_groups(items=[name]),
            responses,
            group=labels,
            method=METHOD,
            se="opg",
        )
        out.append(
            [group_wald_test(refit, name), group_wald_test(refit, name, block_diagonal=True)]
        )
    return np.array(out)


def main(*, write_reference: bool = False) -> None:
    """Run GDINA and CDM and print the largest differences from flexpydcm."""
    responses, labels = simulate_groups()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", responses, fmt="%d", delimiter=",")
        np.savetxt(tmp / "q.csv", Q_MATRIX, fmt="%d", delimiter=",")
        np.savetxt(tmp / "g.csv", [GROUPS.index(label) + 1 for label in labels], fmt="%d")
        (tmp / "fit.R").write_text(R_SCRIPT)
        versions = (
            subprocess.run(
                ["Rscript", str(tmp / "fit.R"), str(tmp)],
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()[-1]
            .split()
        )
        r_out = json.loads((tmp / "out.json").read_text())

    items = [f"item{j + 1}" for j in range(len(Q_MATRIX))]
    print(f"CDM {versions[0]}, GDINA {versions[1]}, N={len(responses)}")
    for model in MODELS:
        r = r_out[model]
        wald = wald_statistics(model, responses, labels, items)
        full, block = wald[:, 0], wald[:, 1]
        base = our_fit(model, "all", responses, labels)
        lr = base.dif(responses, group=labels, test="lr")
        r_lr = 2 * (np.asarray(r["loglik_freed"]) - r["loglik_shared"])
        print(
            f"{model}: Wald (block diagonal) max relative difference "
            f"{np.abs(block[:, 0] / np.asarray(r['wald_x2']) - 1).max():.1e}, "
            f"df equal {np.array_equal(block[:, 1], r['wald_df'])}; "
            f"full covariance / GDINA in "
            f"[{(full[:, 0] / r['wald_x2']).min():.3f}, {(full[:, 0] / r['wald_x2']).max():.3f}]; "
            f"LR max |difference| {np.abs(lr['x2'].to_numpy() - r_lr).max():.1e}"
        )
        print("  items with DIF (LR adj_p < 0.05):", list(lr.loc[lr["adj_p"] < 0.05, "item"]))

    if write_reference:
        saved = {
            "cdm_version": versions[0],
            "gdina_version": versions[1],
            **{model: r_out[model] for model in MODELS},
        }
        REFERENCE_PATH.parent.mkdir(exist_ok=True)
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

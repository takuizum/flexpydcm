"""Compare the discrete factor loading method with R cdmTools ``estQ()``.

Responses are simulated from the DINA model with 20 items and 3 attributes. For 2, 3 and 4
factors, cdmTools' ``estQ()`` gives the tetrachoric correlations (sirt ``tetrachoric2()``), the
rotated loadings of the unweighted least squares factor analysis (psych ``fa(fm = "uls", rotate =
"oblimin")``) and the Q-matrix for the criteria ``"row"`` and ``"col"``. The eigenvalues of the
Pearson and tetrachoric correlation matrices are the data side of the parallel analysis.

Run with ``uv run python benchmarks/compare_q_factor.py``; ``--write-reference`` saves the
results for ``tests/test_q_factor.py``, which then runs without R. Without an installed cdmTools
(its dependencies need Rust and GMP), set ``CDMTOOLS_SOURCE`` to the unpacked source package from
CRAN: its R files are then sourced, which needs R psych, sirt and GPArotation.
"""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import (  # noqa: E402
    DINA,
    FactorLoading,
    Model,
    _factor,
    estimate_q_matrix,
    simulate,
)

R_SCRIPT = r"""
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
src <- Sys.getenv("CDMTOOLS_SOURCE")
if (src == "") {
  ct <- asNamespace("cdmTools")
  version <- as.character(packageVersion("cdmTools"))
} else {
  ct <- new.env()
  for (f in c("helper.R", "orderQ.R", "estQ.R")) sys.source(file.path(src, "R", f), envir = ct)
  ct$is.Qid <- function(...) NULL  # the identifiability check of estQ() needs fungible
  version <- paste(read.dcf(file.path(src, "DESCRIPTION"))[, "Version"], "(source)")
}
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
rho <- sirt::tetrachoric2(X, progress = FALSE)$rho
out <- list(tetrachoric = unname(rho),
            eigen_pearson = eigen(cor(X))$values, eigen_tetrachoric = eigen(rho)$values)
for (K in 2:4) {
  row <- ct$estQ(X, K = K, criterion = "row")
  col <- ct$estQ(X, K = K, criterion = "col")
  full <- psych::fa(rho, nfactors = K, rotate = "oblimin", fm = "uls")
  out[[paste0("K", K)]] <- list(loadings = unname(unclass(full$loadings)), phi = unname(full$Phi),
                                communality = unname(row$efa.comm),
                                q_row = unname(row$est.Q), q_column = unname(col$est.Q))
}
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(version, as.character(packageVersion("psych")), as.character(packageVersion("sirt")), "\n")
"""

IDENTITY = np.eye(3, dtype=int)
TRUE_Q = np.vstack(
    [IDENTITY, IDENTITY, IDENTITY, [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 3, [[1, 1, 1]] * 2]
)
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "q_factor.json"


def simulate_responses(n_persons: int = 2000) -> np.ndarray:
    """Responses of the DINA model with the true Q-matrix."""
    spec = Model.uniform(DINA(), q_matrix=TRUE_Q)
    return simulate(spec, n_persons, seed=1).responses.to_numpy(dtype=float)


def match_factors(ours: np.ndarray, theirs: np.ndarray) -> tuple[int, ...]:
    """Order of their factors that is closest to ours."""
    orders = itertools.permutations(range(ours.shape[1]))
    return min(orders, key=lambda order: np.abs(theirs[:, list(order)] - ours).max())


def main(*, write_reference: bool = False) -> None:
    """Run cdmTools and print the largest differences from flexpydcm."""
    responses = simulate_responses()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", responses, fmt="%d", delimiter=",")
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
        )
        r = json.loads((tmp / "out.json").read_text())

    observed = np.ones_like(responses)
    tetrachoric = _factor.tetrachoric(responses, observed)
    print(f"cdmTools, psych, sirt: {versions}; N={len(responses)}")
    eigenvalues = np.linalg.eigvalsh(_factor.pearson(responses, observed))[::-1]
    print(
        "max difference of the tetrachoric correlations "
        f"{np.abs(tetrachoric - np.asarray(r['tetrachoric'])).max():.1e}, of the eigenvalues "
        f"(Pearson) {np.abs(eigenvalues - r['eigen_pearson']).max():.1e}"
    )
    for n_attributes in (2, 3, 4):
        theirs = r[f"K{n_attributes}"]
        estimate = estimate_q_matrix(responses, n_attributes=n_attributes, method=FactorLoading())
        column = estimate_q_matrix(
            responses, n_attributes=n_attributes, method=FactorLoading(criterion="column_mean")
        )
        loadings = estimate.loadings.to_numpy()
        order = list(match_factors(loadings, np.asarray(theirs["loadings"])))
        print(
            f"K={n_attributes}: max difference of the loadings "
            f"{np.abs(np.asarray(theirs['loadings'])[:, order] - loadings).max():.1e}, of the "
            "communalities "
            f"{np.abs(estimate.communalities.to_numpy() - theirs['communality']).max():.1e}; "
            "same Q-matrix (row) "
            f"{np.array_equal(np.asarray(theirs['q_row'])[:, order], estimate.q_matrix)}, (column) "
            f"{np.array_equal(np.asarray(theirs['q_column'])[:, order], column.q_matrix)}"
        )

    if write_reference:
        saved = {"versions": versions, "responses": responses.astype(int).tolist(), **r}
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

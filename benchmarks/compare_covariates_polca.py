"""Compare a whole DCM with covariates with R poLCA's latent class regression.

When every item requires every attribute, the G-DINA model with the identity link gives every
item a free success probability in every class: it is the unrestricted latent class model with
:math:`2^K` classes. With ``Saturated`` and covariates (``Model.with_covariates``) the class
membership is a multinomial logit, which is the latent class regression of
``poLCA(cbind(...) ~ x1 + x2, nclass = 2^K)`` (Linzer & Lewis, 2011; EM with Newton-Raphson
for the coefficients). poLCA's first class is its reference, as the pattern ``00`` is
flexpydcm's.

The classes of a latent class model are labelled only up to permutation, so poLCA starts from
flexpydcm's item probabilities (``probs.start``), which fixes its labels to flexpydcm's. The
log-likelihood, the item probabilities, the coefficients and their standard errors are
compared; poLCA's standard errors are from the outer product of the per-person scores
(``poLCA.se``), flexpydcm's with ``se="opg"``.

Run with ``uv run python benchmarks/compare_covariates_polca.py``; ``--write-reference`` saves
the results for ``tests/test_covariates.py``, which then runs without R.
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

from flexpydcm import EM, GDINA, Model, fit  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(poLCA))
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
y <- as.matrix(read.csv(file.path(dir, "y.csv"), header = FALSE))
x <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
start <- as.matrix(read.csv(file.path(dir, "start.csv"), header = FALSE))  # J x L
J <- ncol(y)
data <- data.frame(y + 1, x)
names(data) <- c(paste0("I", seq_len(J)), "x1", "x2")
f <- as.formula(paste0("cbind(", paste0("I", seq_len(J), collapse = ","), ") ~ x1 + x2"))
probs.start <- lapply(seq_len(J), function(j) cbind(1 - start[j, ], start[j, ]))
set.seed(1)
m <- poLCA(f, data, nclass = ncol(start), probs.start = probs.start, maxiter = 100000,
           tol = 1e-13, verbose = FALSE, calc.se = TRUE)
out <- list(
  loglik = unbox(m$llik),
  item_class_probs = t(sapply(m$probs, function(p) p[, 2])),
  coefficients = as.vector(m$coeff), se = as.vector(m$coeff.se),
  numiter = unbox(m$numiter))
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("poLCA")), "\n")
"""

Q_MATRIX = np.ones((8, 2), dtype=int)
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "covariates_polca.json"


def simulate_lca(n_persons: int = 2000, seed: int = 11) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Responses of a 4-class latent class model whose classes follow a multinomial logit."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"x1": rng.normal(size=n_persons), "x2": rng.integers(0, 2, n_persons)})
    beta = np.array([[0.0, 0.0, 0.0], [0.4, 0.8, -0.6], [-0.3, -0.5, 0.9], [0.2, 1.0, 0.5]])
    logits = np.column_stack([np.ones(n_persons), x.to_numpy()]) @ beta.T
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    classes = (rng.random((n_persons, 1)) > np.cumsum(probs, axis=1)).sum(axis=1)
    item_probs = np.array(
        [
            [0.15, 0.80, 0.20, 0.85],
            [0.20, 0.75, 0.25, 0.80],
            [0.10, 0.20, 0.80, 0.85],
            [0.25, 0.15, 0.75, 0.90],
            [0.20, 0.70, 0.70, 0.85],
            [0.15, 0.25, 0.30, 0.80],
            [0.30, 0.60, 0.40, 0.90],
            [0.10, 0.40, 0.60, 0.75],
        ]
    )
    responses = (rng.random((n_persons, len(item_probs))) < item_probs[:, classes].T).astype(float)
    columns = [f"item{j + 1}" for j in range(len(item_probs))]
    return pd.DataFrame(responses, columns=columns), x


def our_fit(responses: pd.DataFrame, covariates: pd.DataFrame):  # type: ignore[no-untyped-def]
    """flexpydcm's unrestricted latent class regression (G-DINA, every attribute required)."""
    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX).with_covariates(["x1", "x2"])
    return fit(
        spec,
        responses,
        covariates=covariates,
        method=EM(tol=1e-11, max_iter=100000, probability_bound=1e-10),
        se="opg",
    )


def main(*, write_reference: bool = False) -> None:
    """Run poLCA from flexpydcm's estimates and print the largest differences."""
    responses, covariates = simulate_lca()
    result = our_fit(responses, covariates)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "y.csv", responses.to_numpy(), fmt="%d", delimiter=",")
        np.savetxt(tmp / "x.csv", covariates.to_numpy(), fmt="%.17g", delimiter=",")
        np.savetxt(tmp / "start.csv", result.item_class_probs, fmt="%.17g", delimiter=",")
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = (
            subprocess.run(
                ["Rscript", str(tmp / "fit.R"), str(tmp)],
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()[-1]
            .strip()
        )
        r = json.loads((tmp / "out.json").read_text())

    ours = result.latent
    print(f"poLCA {version}, N={len(responses)}, {r['numiter']} poLCA iterations")
    print(
        f"loglik {result.loglik:.8f} vs {r['loglik']:.8f}; max |item prob diff| "
        f"{np.abs(result.item_class_probs - np.array(r['item_class_probs'])).max():.1e}; "
        f"max |coefficient diff| {np.abs(ours['estimate'] - r['coefficients']).max():.1e}; "
        f"max |se diff| {np.abs(ours['se'] - r['se']).max():.1e} "
        f"(relative {np.abs(ours['se'] / np.array(r['se']) - 1).max():.1e})"
    )
    if write_reference:
        REFERENCE_PATH.write_text(
            json.dumps(
                {
                    "polca_version": version,
                    "loglik": r["loglik"],
                    "item_class_probs": r["item_class_probs"],
                    "coefficients": r["coefficients"],
                    "se": r["se"],
                }
            )
        )
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

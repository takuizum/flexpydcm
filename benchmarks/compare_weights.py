"""Compare fits with sampling weights with R CDM, and their standard errors with R survey.

A sample drawn with unequal probabilities (the weights depend on the responses) is fitted with
DINA and G-DINA items, one population and two groups, by ``fit(..., weights=...)`` and by R CDM's
``gdina(..., weights =)``. CDM rescales the weights to sum to the number of persons, so the
weights given to both do. The log-likelihoods, item success probabilities and class proportions
are compared.

CDM has no design-based standard errors. For the DINA model of one population R writes the
log-likelihood of every person, numDeriv differentiates it at CDM's estimates (scores and
Hessian), and R survey gives the design-based covariance (Binder, 1983) as the covariance of the
estimated total of the influence values :math:`H^{-1} s_i`. survey multiplies it by
:math:`n / (n - 1)`, which is divided out. The covariance of the item parameters is compared
with ``se="sandwich"``.

Run with ``uv run python benchmarks/compare_weights.py``; ``--write-reference`` saves the
results for ``tests/test_weights.py``, which then runs without R.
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

from flexpydcm import DINA, EM, GDINA, Model, Saturated, fit, simulate  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(CDM); library(jsonlite); library(numDeriv); library(survey)})
dir <- commandArgs(trailingOnly = TRUE)[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
g <- scan(file.path(dir, "g.csv"), quiet = TRUE)
w <- scan(file.path(dir, "w.csv"), quiet = TRUE)
colnames(X) <- paste0("item", seq_len(ncol(X)))
out <- list()
for (model in c("DINA", "GDINA")) for (case in c("single", "groups")) {
  f <- gdina(X, Q, group = if (case == "groups") g else NULL, weights = w, rule = model,
             conv.crit = 1e-10, dev.crit = 1e-10, maxit = 20000, progress = FALSE)
  irf <- IRT.irfprob(f)
  probs <- attr(irf, "prob.theta")
  out[[paste(model, case)]] <- list(
    loglik = unbox(as.numeric(logLik(f))), n_params = unbox(f$Npars),
    patterns = attr(irf, "theta"), item_class_probs = irf[, 2, ],
    class_probs = if (case == "groups") t(probs) else matrix(probs, nrow = 1))
}

# Design-based covariance of the DINA model: (intercept, effect) per item, then log-odds.
r <- out[["DINA single"]]
patterns <- as.matrix(r$patterns)
eta <- 1 * (patterns %*% t(Q) == matrix(rowSums(Q), nrow(patterns), nrow(Q), byrow = TRUE))
J <- nrow(Q); L <- nrow(patterns)
intercept <- apply(r$item_class_probs, 1, min)
effect <- apply(r$item_class_probs, 1, max) - intercept
class_probs <- c(r$class_probs)
theta <- c(rbind(intercept, effect), log(class_probs[-1] / class_probs[1]))
person_loglik <- function(theta) {
  item <- matrix(theta[1:(2 * J)], nrow = 2)
  P <- t(t(eta * rep(item[2, ], each = L)) + item[1, ])          # classes x items
  prior <- exp(c(0, theta[-(1:(2 * J))])); prior <- prior / sum(prior)
  joint <- X %*% t(log(P)) + (1 - X) %*% t(log(1 - P))
  log(exp(joint) %*% prior)[, 1]
}
scores <- jacobian(person_loglik, theta)
information <- -hessian(function(t) sum(w * person_loglik(t)), theta)
influence <- scores %*% solve(information)
design <- svydesign(ids = ~1, weights = ~w, data = data.frame(w = w))
n <- length(w)
V <- vcov(svytotal(influence, design)) * (n - 1) / n
out$sandwich <- unname(V[1:(2 * J), 1:(2 * J)])
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("CDM")), as.character(packageVersion("survey")), "\n")
"""

Q_MATRIX = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 2)
ITEM_MODELS = {"DINA": DINA(), "GDINA": GDINA()}
CASES = ("single", "groups")
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "weights.json"


def simulate_sample(n_persons: int = 1200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Responses, group labels and informative weights that sum to the number of persons."""
    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX)
    responses = simulate(spec, n_persons, guessing=0.2, slip=0.15, seed=31).responses.to_numpy()
    rng = np.random.default_rng(32)
    labels = np.repeat(["g1", "g2"], [n_persons // 2, n_persons - n_persons // 2])
    weights = np.exp(0.12 * (responses.sum(axis=1) - 7)) * rng.uniform(0.5, 1.5, n_persons)
    return responses, labels, np.round(weights * n_persons / weights.sum(), 6)


def our_fit(model: str, case: str, responses, labels, weights, se=None):  # type: ignore[no-untyped-def]
    """flexpydcm's weighted fit of a model."""
    spec = Model.uniform(ITEM_MODELS[model], q_matrix=Q_MATRIX)
    if case == "groups":
        spec = spec.with_groups(g1=Saturated(), g2=Saturated())
    return fit(
        spec,
        responses,
        group=labels if case == "groups" else None,
        weights=np.asarray(weights),
        method=EM(tol=1e-11, max_iter=20000),
        se=se,
    )


def differences(result, r: dict) -> dict[str, float]:  # type: ignore[no-untyped-def, type-arg]
    """Largest absolute differences between a fit and R CDM's results."""
    r_patterns = np.asarray(r["patterns"])
    order = [
        int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
        for row in attribute_patterns(Q_MATRIX.shape[1])
    ]
    probs = np.asarray(r["item_class_probs"])[:, order]
    proportions = np.asarray(r["class_probs"])[:, order]
    return {
        "loglik": abs(result.loglik - r["loglik"]),
        "item_class_probs": float(np.abs(result.item_class_probs - probs).max()),
        "class_probs": float(np.abs(np.atleast_2d(result.class_probs) - proportions).max()),
    }


def sandwich_item_block(result) -> np.ndarray:  # type: ignore[no-untyped-def, type-arg]
    """Covariance of the item parameters of a fit."""
    n_items = int((result.free_parameters["block"] == "item").sum())
    return np.asarray(result.vcov[:n_items, :n_items])


def main(*, write_reference: bool = False) -> None:
    """Fit with CDM and print the largest differences."""
    responses, labels, weights = simulate_sample()
    # CDM rescales the weights; ours are rounded, so pass what it uses.
    weights = weights * len(weights) / weights.sum()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", responses, fmt="%d", delimiter=",")
        np.savetxt(tmp / "q.csv", Q_MATRIX, fmt="%d", delimiter=",")
        np.savetxt(tmp / "g.csv", (labels == "g2") + 1, fmt="%d")
        np.savetxt(tmp / "w.csv", weights, fmt="%.17g")
        (tmp / "fit.R").write_text(R_SCRIPT)
        run = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True
        )
        if run.returncode:
            raise RuntimeError(run.stderr)
        r_out = json.loads((tmp / "out.json").read_text())
    versions = run.stdout.split()[-2:]
    print(f"CDM {versions[0]}, survey {versions[1]}, N={len(weights)}")
    for model in ITEM_MODELS:
        for case in CASES:
            result = our_fit(model, case, responses, labels, weights)
            found = differences(result, r_out[f"{model} {case}"])
            print(f"{model} {case}: " + ", ".join(f"{k} {v:.1e}" for k, v in found.items()))
    ours = sandwich_item_block(our_fit("DINA", "single", responses, labels, weights, "sandwich"))
    theirs = np.asarray(r_out["sandwich"])
    ratio = np.sqrt(np.diag(ours) / np.diag(theirs))
    print(
        f"sandwich: SE ratio in [{ratio.min():.7f}, {ratio.max():.7f}], max |covariance "
        f"difference| / max |covariance| {np.abs(ours - theirs).max() / np.abs(theirs).max():.1e}"
    )
    if write_reference:
        saved = {
            "cdm_version": versions[0],
            "survey_version": versions[1],
            "responses": responses.astype(int).tolist(),
            "labels": labels.tolist(),
            "weights": weights.tolist(),
            **r_out,
        }
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

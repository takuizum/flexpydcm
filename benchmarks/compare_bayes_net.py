"""Compare the Bayesian-network structural model with a direct maximum of the likelihood in R.

No R package fits a DCM with a Bayesian-network structural model by maximum likelihood. CDM's
``gdina(reduced.skillspace = TRUE, Z.skillspace = Z)`` takes a log-linear design (which covers
the DAGs without v-structures), but it fits the coefficients by weighted least squares on the
log of the expected class counts (``gdina_reduced_skillspace``, ``lm(log(n) ~ 0 + Z, weights =
n)``), so its fixed point is not the maximum likelihood estimate.

The R side therefore writes the marginal likelihood of a DINA model with a Bayesian-network
distribution of the attributes from the edges itself, with no flexpydcm design, and maximises
it with ``optim`` (BFGS, analytic gradient) over the logits of the two success probabilities of
every item and of the conditional probabilities. Its standard errors come from the inverse of
the numerical Hessian (``optimHess``), by the delta method for the probabilities. flexpydcm
fits the same data by EM (closed-form structural M-step) with Hessian standard errors.

Cases (DINA items, simulated by flexpydcm):

* ``chain``: A1 -> A2 -> A3.
* ``v_structure``: A1 -> A3 <- A2 (no log-linear model is the same).
* ``hierarchy``: A1 -> A2 -> A3 and A1 -> A3 with the hard hierarchy A1 before A2
  (the probability of A2 without A1 fixed at 0, and the entry of A3 given A1 = 0, A2 = 1 not
  identified).
* ``tree_4``: A1 -> A2, A1 -> A3, A3 -> A4.

Compared: the log-likelihood, the item success probabilities, the conditional probabilities and
their standard errors.

Run with ``uv run python benchmarks/compare_bayes_net.py``; ``--write-reference`` saves the
inputs and the R results for ``tests/test_bayes_net.py``, which then runs without R.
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

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, EM, BayesNet, Model, fit, simulate  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402

REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "bayes_net.json"

R_SCRIPT = r"""
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "input.json"), simplifyVector = FALSE)
mat <- function(x) do.call(rbind, lapply(x, function(r) as.numeric(unlist(r))))
out <- list()
for (case in cases) {
  X <- mat(case$X); Q <- mat(case$Q); J <- ncol(X); K <- ncol(Q)
  names <- paste0("A", 1:K)
  # All patterns, A1 varying slowest (as in flexpydcm).
  A <- as.matrix(expand.grid(rep(list(0:1), K))[, K:1]); colnames(A) <- NULL
  edges <- lapply(case$edges, unlist); pre <- lapply(case$prerequisites, unlist)
  idx <- function(name) match(name, names)
  permitted <- rep(TRUE, nrow(A))
  for (e in pre) permitted <- permitted & A[, idx(e[2])] <= A[, idx(e[1])]
  # Conditional probability entries: (attribute, parent pattern), first parent slowest.
  entries <- list()
  for (k in 1:K) {
    pa <- sort(as.integer(unlist(lapply(Filter(function(e) e[2] == names[k], edges),
                                         function(e) idx(e[1])))))
    grid <- if (length(pa)) as.matrix(expand.grid(rep(list(0:1), length(pa)))[, length(pa):1,
                                       drop = FALSE]) else matrix(0, 1, 0)
    for (r in seq_len(nrow(grid))) {
      u <- grid[r, ]
      fixed <- FALSE
      for (i in seq_along(pa)) for (e in pre)
        if (u[i] == 0 && idx(e[1]) == pa[i] && idx(e[2]) == k) fixed <- TRUE
      has <- if (length(pa)) apply(A[, pa, drop = FALSE], 1, function(a) all(a == u)) else
        rep(TRUE, nrow(A))
      label <- if (length(pa)) paste0(names[k], "|", paste0(names[pa], "=", u, collapse = ","))
        else names[k]
      entries[[length(entries) + 1]] <- list(k = k, has = has, fixed = fixed,
                                             used = any(has & permitted), label = label)
    }
  }
  free <- Filter(function(e) !e$fixed && e$used, entries)
  fixed <- Filter(function(e) e$fixed, entries)
  nE <- length(free)
  # Item success probabilities: DINA, all required attributes mastered.
  eta <- t(apply(Q, 1, function(q) apply(A, 1, function(a) all(a[q == 1] == 1))))  # J x L
  loglik_parts <- function(theta) {
    p0 <- plogis(theta[1:J]); p1 <- plogis(theta[J + 1:J]); b <- theta[2 * J + seq_len(nE)]
    P <- ifelse(eta, p1, p0)  # J x L (p0, p1 recycled by row)
    logpi <- rep(0, nrow(A))
    for (i in seq_len(nE)) {
      e <- free[[i]]; s <- ifelse(A[, e$k] == 1, 1, -1)
      logpi <- logpi + ifelse(e$has, plogis(s * b[i], log.p = TRUE), 0)
    }
    for (e in fixed) logpi <- logpi + ifelse(e$has & A[, e$k] == 1, -Inf, 0)
    logpi[!permitted] <- -Inf
    ll <- X %*% log(P) + (1 - X) %*% log(1 - P)  # N x L
    joint <- sweep(ll, 2, logpi, "+")
    m <- apply(joint, 1, max)
    lse <- m + log(rowSums(exp(joint - m)))
    list(value = sum(lse), post = exp(joint - lse), P = P, logpi = logpi)
  }
  negll <- function(theta) -loglik_parts(theta)$value
  gradient <- function(theta) {
    parts <- loglik_parts(theta); post <- parts$post; P <- parts$P
    b <- theta[2 * J + seq_len(nE)]
    # d/d logit P_jc: sum_i post_ic (x_ij - P_jc)
    G <- t(X) %*% post - P * matrix(colSums(post), J, ncol(post), byrow = TRUE)  # J x L
    g0 <- rowSums(G * !eta); g1 <- rowSums(G * eta)
    n <- colSums(post); gb <- numeric(nE)
    for (i in seq_len(nE)) {
      e <- free[[i]]; s <- ifelse(A[, e$k] == 1, 1, -1)
      gb[i] <- sum(n * ifelse(e$has, s * (1 - plogis(s * b[i])), 0))
    }
    -c(g0, g1, gb)
  }
  start <- c(rep(qlogis(0.2), J), rep(qlogis(0.8), J), rep(0, nE))
  fit <- optim(start, negll, gradient, method = "BFGS",
               control = list(reltol = 1e-15, maxit = 10000))
  H <- optimHess(fit$par, negll, gradient)
  se_logit <- sqrt(diag(solve(H)))
  b <- fit$par[2 * J + seq_len(nE)]; p <- plogis(b)
  out[[case$name]] <- list(
    loglik = -fit$value, convergence = fit$convergence,
    max_gradient = max(abs(gradient(fit$par))),
    p0 = plogis(fit$par[1:J]), p1 = plogis(fit$par[J + 1:J]),
    labels = sapply(free, function(e) e$label), cpt = p,
    cpt_se = p * (1 - p) * se_logit[2 * J + seq_len(nE)])
}
write(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(dir, "out.json"))
"""


def _q(K: int) -> np.ndarray:
    single = np.eye(K, dtype=int)
    pairs = [np.eye(K, dtype=int)[k] + np.eye(K, dtype=int)[(k + 1) % K] for k in range(K)]
    return np.vstack([single, single, single, single, np.array(pairs)])


def _class_probs(K: int, edges: list[tuple[str, str]], cpt: dict[str, float]) -> np.ndarray:
    """Class proportions of a Bayesian network from its probabilities, keyed like the rows."""
    names = [f"A{k + 1}" for k in range(K)]
    probs = []
    for pattern in attribute_patterns(K).astype(int):
        value = 1.0
        for k, name in enumerate(names):
            parents = sorted(names.index(p) for p, c in edges if c == name)
            label = (
                f"{name}|" + ",".join(f"{names[p]}={pattern[p]}" for p in parents)
                if parents
                else name
            )
            p = cpt[label]
            value *= p if pattern[k] else 1 - p
        probs.append(value)
    return np.array(probs)


CASES: list[dict[str, Any]] = [
    {
        "name": "chain",
        "K": 3,
        "edges": [("A1", "A2"), ("A2", "A3")],
        "prerequisites": [],
        "cpt": {"A1": 0.6, "A2|A1=0": 0.15, "A2|A1=1": 0.8, "A3|A2=0": 0.2, "A3|A2=1": 0.7},
    },
    {
        "name": "v_structure",
        "K": 3,
        "edges": [("A1", "A3"), ("A2", "A3")],
        "prerequisites": [],
        "cpt": {
            "A1": 0.5,
            "A2": 0.6,
            "A3|A1=0,A2=0": 0.1,
            "A3|A1=0,A2=1": 0.4,
            "A3|A1=1,A2=0": 0.5,
            "A3|A1=1,A2=1": 0.85,
        },
    },
    {
        "name": "hierarchy",
        "K": 3,
        "edges": [("A1", "A2"), ("A1", "A3"), ("A2", "A3")],
        "prerequisites": [("A1", "A2")],
        "cpt": {
            "A1": 0.55,
            "A2|A1=0": 0.0,
            "A2|A1=1": 0.7,
            "A3|A1=0,A2=0": 0.15,
            "A3|A1=0,A2=1": 0.5,
            "A3|A1=1,A2=0": 0.3,
            "A3|A1=1,A2=1": 0.75,
        },
    },
    {
        "name": "tree_4",
        "K": 4,
        "edges": [("A1", "A2"), ("A1", "A3"), ("A3", "A4")],
        "prerequisites": [],
        "cpt": {
            "A1": 0.6,
            "A2|A1=0": 0.2,
            "A2|A1=1": 0.75,
            "A3|A1=0": 0.25,
            "A3|A1=1": 0.65,
            "A4|A3=0": 0.15,
            "A4|A3=1": 0.7,
        },
    },
]


def case_spec(case: dict[str, Any]) -> Model:
    spec = Model.uniform(DINA(), q_matrix=_q(case["K"])).with_latent(BayesNet(case["edges"]))
    return spec.with_hierarchy(case["prerequisites"]) if case["prerequisites"] else spec


def case_data(case: dict[str, Any]) -> np.ndarray:
    spec = Model.uniform(DINA(), q_matrix=_q(case["K"]))
    probs = _class_probs(case["K"], case["edges"], case["cpt"])
    data = simulate(spec, 2000, guessing=0.2, slip=0.15, class_probs=probs, seed=7)
    return data.responses.to_numpy()


def ours(case: dict[str, Any], X: np.ndarray) -> dict[str, Any]:
    result = fit(case_spec(case), X, method=EM(tol=1e-12, max_iter=20000))
    assert result.converged
    items = result.parameters
    p0 = items[items["param"] == "intercept"]["estimate"].to_numpy()
    p1 = p0 + items[items["param"] != "intercept"]["estimate"].to_numpy()
    return {
        "loglik": result.loglik,
        "p0": p0.tolist(),
        "p1": p1.tolist(),
        "labels": result.latent["param"].tolist(),
        "cpt": result.latent["estimate"].tolist(),
        "cpt_se": result.latent["se"].tolist(),
    }


def differences(ours: dict[str, Any], theirs: dict[str, Any]) -> dict[str, float]:
    order = [theirs["labels"].index(label) for label in ours["labels"]]

    def gap(key: str, reorder: bool = False) -> float:
        other = np.asarray(theirs[key])[order] if reorder else np.asarray(theirs[key])
        return float(np.abs(np.asarray(ours[key]) - other).max())

    return {
        "loglik": abs(ours["loglik"] - theirs["loglik"]),
        "items": max(gap("p0"), gap("p1")),
        "cpt": gap("cpt", reorder=True),
        "cpt_se": gap("cpt_se", reorder=True),
    }


def run_r(payload: list[dict[str, Any]]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "input.json").write_text(json.dumps(payload))
        (tmp / "fit.R").write_text(R_SCRIPT)
        run = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True
        )
        if run.returncode:
            raise RuntimeError(run.stderr)
        result: dict[str, Any] = json.loads((tmp / "out.json").read_text())
        return result


def main(*, write_reference: bool = False) -> None:
    payload = []
    for case in CASES:
        X = case_data(case)
        payload.append(
            {
                "name": case["name"],
                "X": X.astype(int).tolist(),
                "Q": _q(case["K"]).tolist(),
                "edges": case["edges"],
                "prerequisites": case["prerequisites"],
            }
        )
    theirs = run_r(payload)
    for case, data in zip(CASES, payload, strict=True):
        mine = ours(case, np.asarray(data["X"]))
        r = theirs[case["name"]]
        diff = differences(mine, r)
        print(
            f"{case['name']:<12} LL {mine['loglik']:.4f}  dLL {diff['loglik']:.1e}  "
            f"items {diff['items']:.1e}  cpt {diff['cpt']:.1e}  se {diff['cpt_se']:.1e}  "
            f"(optim convergence {r['convergence']}, max |gradient| {r['max_gradient']:.1e})"
        )
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps({"cases": payload, "results": theirs}))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

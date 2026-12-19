"""Compare the structural M-step of models with covariates with R.

With the posterior class probabilities :math:`r_{ic}` held fixed, the structural part of the
EM of a model with covariates (``Model.with_covariates``) maximises
:math:`\\sum_i\\sum_c r_{ic}\\log\\pi_{ic}(B)`, a multinomial logit with fractional responses.
This script draws covariates and posterior probabilities and solves that problem

- for ``Saturated`` (multinomial logit against the pattern ``000``) with
  ``nnet::multinom`` on the persons x classes table weighted by :math:`r_{ic}`, and
- for ``Independent`` and ``LogLinear(max_order=2)`` (covariates on the main effects) with
  ``glm(family = poisson)`` and one intercept per person, which has the same estimates and
  standard errors for :math:`B` (the multinomial-Poisson transformation; Palmgren, 1981;
  Baker, 1994), and
- for ``HigherOrder`` (slopes free and fixed; the ability regressed on the covariates,
  :math:`\\theta_i \\sim N(x_i^\\top\\gamma, 1)`) with ``optim`` (BFGS) on the same objective,
  whose integral over the ability is a trapezoid rule on a grid of step 0.02 over
  :math:`[-8, 8]` (flexpydcm uses 41 points over :math:`[-6, 6]`), and ``optimHess``. Its
  posterior probabilities come from a higher-order latent regression mixed with noise
  (:func:`higher_order_weights`): with arbitrary ones the maximum can lie at infinity, the
  slopes going to 0 and :math:`\\gamma` to infinity.

The estimates and the standard errors from the inverse of the negative Hessian of the
objective are compared with flexpydcm's M-step (``_core._m_step_regression``).

Run with ``uv run python benchmarks/compare_covariates.py``; ``--write-reference`` saves the
results for ``tests/test_covariates.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, HigherOrder, Independent, LogLinear, Model, Saturated  # noqa: E402
from flexpydcm._core import Problem, _m_step_regression, covariate_log_priors  # noqa: E402
from flexpydcm._covariates import covariate_design  # noqa: E402
from flexpydcm._design import compile_design, pattern_labels  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(nnet))
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
x <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
r <- as.matrix(read.csv(file.path(dir, "r.csv"), header = FALSE))
r_higher_order <- as.matrix(read.csv(file.path(dir, "r_higher_order.csv"), header = FALSE))
labels <- scan(file.path(dir, "labels.csv"), what = "", quiet = TRUE)
N <- nrow(r); L <- ncol(r)
long <- data.frame(
  id = factor(rep(seq_len(N), each = L)),
  class = factor(rep(labels, N), levels = labels),
  w = as.vector(t(r)),
  x1 = rep(x[, 1], each = L), x2 = rep(x[, 2], each = L))
out <- list()
m <- multinom(class ~ x1 + x2, data = long, weights = w, Hessian = TRUE,
              maxit = 10000, abstol = 1e-14, reltol = 1e-14, trace = FALSE)
out$saturated <- list(estimate = as.vector(t(coef(m))), se = unname(sqrt(diag(vcov(m)))))
for (case in c("independent", "loglinear")) {
  design <- as.matrix(read.csv(file.path(dir, paste0(case, ".csv")), header = FALSE))
  g <- suppressWarnings(glm(long$w ~ 0 + long$id + design, family = poisson(),
                            control = glm.control(epsilon = 1e-14, maxit = 1000)))
  keep <- seq(N + 1, length(coef(g)))
  out[[case]] <- list(estimate = unname(coef(g)[keep]),
                      se = unname(sqrt(diag(vcov(g)))[keep]))
}
patterns <- as.matrix(read.csv(file.path(dir, "patterns.csv"), header = FALSE))
K <- ncol(patterns)
u <- seq(-8, 8, by = 0.02)
w <- dnorm(u) * 0.02
log_pi <- function(par, slopes) {
  d <- par[1:K]
  a <- if (slopes == "free") par[K + 1:K] else rep(1, K)
  mu <- as.vector(x %*% tail(par, ncol(x)))
  theta <- outer(mu, u, "+")
  p <- lapply(1:K, function(k) plogis(a[k] * theta + d[k]))
  sapply(1:L, function(c) {
    joint <- Reduce(`*`, lapply(1:K, function(k)
      if (patterns[c, k] == 1) p[[k]] else 1 - p[[k]]))
    log(as.vector(joint %*% w))
  })
}
for (slopes in c("free", "fixed")) {
  n_par <- K + (if (slopes == "free") K else 0) + ncol(x)
  start <- c(rep(0, K), if (slopes == "free") rep(1, K), rep(0, ncol(x)))
  objective <- function(par) -sum(r_higher_order * log_pi(par, slopes))
  fit <- optim(start, objective, method = "BFGS",
               control = list(reltol = 1e-15, maxit = 10000, ndeps = rep(1e-6, n_par)))
  hessian <- optimHess(fit$par, objective, control = list(ndeps = rep(1e-4, n_par)))
  out[[paste0("higher_order_", slopes)]] <- list(
    estimate = fit$par, se = sqrt(diag(solve(hessian))), convergence = unbox(fit$convergence))
}
write(toJSON(out, digits = NA), file.path(dir, "out.json"))
cat(as.character(packageVersion("nnet")), as.character(R.version$major),
    as.character(R.version$minor), "\n")
"""

Q_MATRIX = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]])
LATENTS = {
    "saturated": Saturated(),
    "independent": Independent(),
    "loglinear": LogLinear(2),
    "higher_order_free": HigherOrder(slopes="free"),
    "higher_order_fixed": HigherOrder(slopes="fixed"),
}
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "covariates.json"


def draw_problem(n_persons: int = 400, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Covariates (a normal and a binary one) and posterior probabilities of 8 classes.

    The posterior probabilities are Dirichlet(0.7) draws tilted by the covariates, so that the
    coefficients are not all near 0.
    """
    rng = np.random.default_rng(seed)
    x = np.column_stack([rng.normal(size=n_persons), rng.integers(0, 2, n_persons)])
    tilt = np.exp(np.column_stack([np.ones(n_persons), x]) @ rng.normal(0, 0.6, (3, 8)))
    r = rng.dirichlet(np.full(8, 0.7), n_persons) * tilt
    return x, r / r.sum(axis=1, keepdims=True)


def higher_order_weights(x: np.ndarray, seed: int = 8) -> np.ndarray:
    r"""Posterior probabilities for the higher-order cases, shape (N, 8).

    80% the class proportions of a higher-order latent regression (:math:`d = (0.3, -0.2,
    0.4)`, :math:`a = (1.2, 0.8, 1.6)`, :math:`\gamma = (0.7, -0.4)`), computed with a fine
    trapezoid rule, and 20% Dirichlet(1) noise.
    """
    rng = np.random.default_rng(seed)
    intercepts, slopes, gamma = (
        np.array([0.3, -0.2, 0.4]),
        np.array([1.2, 0.8, 1.6]),
        np.array([0.7, -0.4]),
    )
    u = np.linspace(-8, 8, 1601)
    weights = np.exp(-0.5 * u**2)
    weights /= weights.sum()
    theta = (x @ gamma)[:, None] + u[None, :]  # (N, U)
    mastery = 1 / (1 + np.exp(-(theta[:, :, None] * slopes + intercepts)))  # (N, U, K)
    patterns = compile_design(spec("saturated")).patterns
    joint = np.prod(
        np.where(patterns[None, None] == 1, mastery[:, :, None], 1 - mastery[:, :, None]), axis=3
    )  # (N, U, L)
    proportions = np.einsum("nul,u->nl", joint, weights)
    noise = rng.dirichlet(np.ones(8), len(x))
    return 0.8 * proportions + 0.2 * noise


def spec(case: str) -> Model:
    """The model of a case (the items do not enter the structural M-step)."""
    return (
        Model.uniform(DINA(), q_matrix=Q_MATRIX)
        .with_latent(LATENTS[case])
        .with_covariates(["x1", "x2"])
    )


def our_m_step(case: str, x: np.ndarray, r: np.ndarray) -> dict[str, np.ndarray]:
    """flexpydcm's structural M-step from 0, and the inverse of the negative Hessian."""
    model = spec(case)
    design = compile_design(model)
    covariate = covariate_design(model, design)
    regression = covariate.regression(np.column_stack([np.ones(len(x)), x]))
    fields: dict[str, object] = dict.fromkeys(Problem._fields, jnp.zeros(()))
    fields.update(
        class_mask=jnp.asarray(design.class_mask),
        regression=regression,
        nodes=jnp.asarray(design.nodes),
        log_weights=jnp.asarray(design.log_weights),
        patterns=jnp.asarray(design.patterns),
    )
    problem = Problem(**fields)  # type: ignore[arg-type]
    posterior = jnp.asarray(r)
    free = jnp.asarray(
        covariate.start(design.latent_start)
        if covariate.higher_order
        else np.zeros(covariate.n_free)
    )
    for _ in range(10):
        free = _m_step_regression(free, posterior, problem, n_newton=10, kind=covariate.kind)

    def objective(values: jax.Array) -> jax.Array:
        return jnp.sum(posterior * covariate_log_priors(covariate.kind, values, problem))

    information = -np.asarray(jax.hessian(objective)(free))
    gradient = np.asarray(jax.grad(objective)(free))
    return {
        "estimate": np.asarray(free),
        "se": np.sqrt(np.diag(np.linalg.inv(information))),
        "gradient": gradient,
        "labels": np.array(covariate.parameter_names),
    }


def log_linear_design(case: str, x: np.ndarray) -> np.ndarray:
    """Columns of the Poisson regression of a log-linear case, in flexpydcm's order.

    Row (i, c) of the persons x classes table holds :math:`D_{ce} z_{iq}` for every free
    coefficient :math:`B_{eq}`.
    """
    model = spec(case)
    design = compile_design(model)
    covariate = covariate_design(model, design)
    z = np.column_stack([np.ones(len(x)), x])
    rows, columns = np.nonzero(covariate.free)
    return np.stack(
        [
            (covariate.effects[:, e][None, :] * z[:, q][:, None]).ravel()
            for e, q in zip(rows, columns, strict=True)
        ],
        axis=1,
    )


def main(*, write_reference: bool = False) -> None:
    """Run R and print the largest differences from flexpydcm."""
    x, r = draw_problem()
    r_higher_order = higher_order_weights(x)
    labels = pattern_labels(compile_design(spec("saturated")).patterns)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", x, delimiter=",", fmt="%.17g")
        np.savetxt(tmp / "r.csv", r, delimiter=",", fmt="%.17g")
        np.savetxt(tmp / "r_higher_order.csv", r_higher_order, delimiter=",", fmt="%.17g")
        (tmp / "labels.csv").write_text("\n".join(labels) + "\n")
        patterns = compile_design(spec("saturated")).patterns
        np.savetxt(tmp / "patterns.csv", patterns, delimiter=",", fmt="%d")
        for case in ("independent", "loglinear"):
            np.savetxt(tmp / f"{case}.csv", log_linear_design(case, x), delimiter=",", fmt="%.17g")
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

    saved: dict[str, object] = {
        "nnet_version": versions[0],
        "r_version": f"{versions[1]}.{versions[2]}",
        "x": x.tolist(),
        "r": r.tolist(),
        "r_higher_order": r_higher_order.tolist(),
    }
    print(f"nnet {versions[0]}, R {versions[1]}.{versions[2]}, N={len(x)}")
    for case in LATENTS:
        ours = our_m_step(case, x, r_higher_order if case.startswith("higher_order") else r)
        reference = r_out[case]
        print(
            f"{case:18s}: {len(ours['estimate'])} coefficients, max |estimate diff| "
            f"{np.abs(ours['estimate'] - reference['estimate']).max():.1e}, max |se diff| "
            f"{np.abs(ours['se'] - reference['se']).max():.1e}, max |gradient| "
            f"{np.abs(ours['gradient']).max():.1e}"
        )
        saved[case] = {"estimate": reference["estimate"], "se": reference["se"]}

    if write_reference:
        REFERENCE_PATH.parent.mkdir(exist_ok=True)
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

"""Compare the common ability of several groups (``Model.with_common_ability``) with R mirt.

At the maximum of the likelihood the structural parameters maximise
:math:`\\sum_g \\sum_c \\bar n_{gc} \\log \\pi_{gc}`, where :math:`\\bar n_{gc}` are the expected
numbers of persons of every group in every class, given the responses. This is the marginal
likelihood of a multiple-group item response model whose "items" are the attributes and whose
"response patterns" are the attribute patterns: the 2PL model, or the generalised partial credit
model for attributes of three or more levels. R mirt estimates it with ``multipleGroup()`` from the
counts as frequency weights (``survey.weights``), with the intercepts and slopes equal in all groups
and the mean and variance of the ability free in all groups but the reference.

Every case simulates three groups, fits the whole diagnostic model with flexpydcm and gives its
posterior class counts to mirt, which starts from its own values. So the structural part of the
model is compared; the item parameters of the diagnostic model are not.

Compared: the structural log-likelihood, the intercepts and slopes, and the means and standard
deviations of the ability.

Run with ``uv run python benchmarks/compare_common_ability.py``; ``--write-reference`` saves the
counts and the R results for ``tests/test_common_ability.py``, which then runs without R.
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

from flexpydcm import DINA, EM, HigherOrder, Model, fit  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402

REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "common_ability.json"

GROUPS = {"g1": (0.0, 1.0), "g2": (0.5, 0.8), "g3": (-0.4, 1.3)}
"""Mean and standard deviation of the ability in the groups; g1 is the reference."""

ATTRIBUTES: dict[str, tuple[tuple[int, ...], list[list[float]], list[float]]] = {
    "binary": ((2, 2, 2, 2), [[0.6], [-0.4], [0.2], [1.0]], [1.5, 1.0, 2.0, 1.2]),
    "polytomous": ((3, 2, 3), [[0.6, -0.7], [0.1], [0.4, -0.3]], [1.4, 1.0, 1.2]),
}
"""Levels, intercepts and slopes of the attributes."""

CASES = {
    "free": ("binary", "free"),
    "equal": ("binary", "equal"),
    "fixed": ("binary", "fixed"),
    "polytomous": ("polytomous", "free"),
}
N_POINTS = 81

R_SCRIPT = r"""
suppressMessages({library(mirt); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
out <- list()
for (case in cases) {
  patterns <- do.call(rbind, lapply(case$patterns, unlist))
  colnames(patterns) <- paste0("A", seq_len(ncol(patterns)))
  G <- length(case$counts)
  dat <- as.data.frame(patterns[rep(seq_len(nrow(patterns)), G), ])
  group <- rep(names(case$counts), each = nrow(patterns))
  itemtype <- ifelse(apply(patterns, 2, max) == 1, "2PL", "gpcm")
  args <- list(data = dat, model = 1, group = group, itemtype = itemtype, quadpts = 161,
               survey.weights = unlist(case$counts), TOL = 1e-10, verbose = FALSE, SE = FALSE,
               technical = list(theta_lim = c(-8, 8), NCYCLES = 100000, message = FALSE))
  pars <- suppressMessages(do.call(multipleGroup, c(args, list(pars = "values"))))
  others <- pars$group != names(case$counts)[1]
  pars$est[others & pars$name == "MEAN_1"] <- TRUE
  pars$est[others & pars$name == "COV_11"] <- case$slopes != "fixed"
  slope <- pars$name == "a1"
  intercept <- pars$est & grepl("^d[0-9]*$", pars$name)
  constrain <- unname(split(pars$parnum[intercept], paste(pars$item, pars$name)[intercept]))
  if (case$slopes == "fixed") {
    pars$value[slope] <- 1
    pars$est[slope] <- FALSE
  } else if (case$slopes == "equal") {
    constrain <- c(constrain, list(pars$parnum[slope]))
  } else {
    constrain <- c(constrain, unname(split(pars$parnum[slope], pars$item[slope])))
  }
  mod <- suppressMessages(do.call(multipleGroup, c(args, list(pars = pars, constrain = constrain))))
  coefs <- coef(mod)
  intercepts <- c()
  slopes <- c()
  for (k in seq_len(ncol(patterns))) {
    cf <- coefs[[1]][[k]][1, ]
    slopes <- c(slopes, cf[["a1"]])
    if (itemtype[k] == "2PL") {
      intercepts <- c(intercepts, cf[["d"]])
    } else {
      intercepts <- c(intercepts, diff(cf[grep("^d[0-9]+$", names(cf))]))
    }
  }
  pops <- lapply(coefs, function(x) x$GroupPars[1, ])
  out[[case$name]] <- list(
    loglik = as.numeric(logLik(mod)), intercepts = unname(intercepts), slopes = unname(slopes),
    means = unname(sapply(pops, function(x) x[["MEAN_1"]])),
    sds = unname(sqrt(sapply(pops, function(x) x[["COV_11"]]))),
    converged = extract.mirt(mod, "converged"))
}
write(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("mirt")), "\n")
"""


def model(levels: tuple[int, ...], slopes: str) -> Model:
    """Four DINA items per level of every attribute, in three groups with a common ability."""
    rows = [
        [m if k == j else 0 for j in range(len(levels))]
        for k, n_levels in enumerate(levels)
        for m in range(1, n_levels)
        for _ in range(4)
    ]
    latent = HigherOrder(slopes=slopes, n_points=N_POINTS)  # type: ignore[arg-type]
    base = Model.uniform(DINA(), q_matrix=rows, attribute_levels=levels)
    return base.with_groups(**dict.fromkeys(GROUPS, latent)).with_common_ability()


def simulate_groups(
    spec: Model, steps: list[list[float]], slopes: list[float], n_persons: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Draw abilities, attributes and responses (guessing and slip 0.15); no flexpydcm code."""
    rng = np.random.default_rng(seed)
    blocks = []
    for mean, sd in GROUPS.values():
        theta = rng.normal(mean, sd, n_persons)
        alpha = np.empty((n_persons, len(slopes)))
        for k, (d, a) in enumerate(zip(steps, slopes, strict=True)):
            m = np.arange(len(d) + 1)
            logits = np.outer(theta, a * m) + np.concatenate([[0.0], np.cumsum(d)])
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            cumulative = np.cumsum(p / p.sum(axis=1, keepdims=True), axis=1)
            alpha[:, k] = (rng.random((n_persons, 1)) > cumulative[:, :-1]).sum(axis=1)
        mastered = (alpha[:, None, :] >= spec.q_matrix[None]).all(axis=2)
        blocks.append((rng.random(mastered.shape) < np.where(mastered, 0.85, 0.15)).astype(float))
    return np.vstack(blocks), np.repeat(list(GROUPS), n_persons)


def our_case(name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit a case; return the input of mirt and our estimates."""
    attributes, slopes = CASES[name]
    levels, steps, true_slopes = ATTRIBUTES[attributes]
    if slopes != "free":
        true_slopes = [1.0] * len(levels)
    spec = model(levels, slopes)
    x, group = simulate_groups(spec, steps, true_slopes, 2000, seed=5)
    result = fit(spec, x, group=group, method=EM(tol=1e-11, max_iter=50000, squarem=True), se=None)
    assert result.converged
    counts = pd.DataFrame(result.posterior).groupby(group).sum().loc[list(GROUPS)].to_numpy()
    estimates = result.latent["estimate"].to_numpy()
    n_steps = sum(len(d) for d in steps)
    free = estimates[n_steps:] if slopes != "fixed" else np.ones(1)
    ours = {
        "loglik": float((counts * np.log(result.class_probs)).sum()),
        "intercepts": estimates[:n_steps].tolist(),
        "slopes": np.broadcast_to(free, (len(levels),)).tolist(),
        "means": result.ability["mean"].tolist(),
        "sds": result.ability["sd"].tolist(),
    }
    case = {
        "name": name,
        "slopes": slopes,
        "levels": list(levels),
        "patterns": attribute_patterns(levels).astype(int).tolist(),
        "counts": dict(zip(GROUPS, counts.tolist(), strict=True)),
    }
    return case, ours


def run_r(cases: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """Return the version of mirt and its results."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "cases.json").write_text(json.dumps(cases))
        (tmp / "fit.R").write_text(R_SCRIPT)
        run = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=False
        )
        if run.returncode:
            raise RuntimeError(run.stderr)
        return run.stdout.split()[-1], json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Print the largest differences of every case."""
    cases, ours = zip(*(our_case(name) for name in CASES), strict=True)
    version, theirs = run_r(list(cases))
    print(f"mirt {version}; largest absolute differences")
    columns = ("loglik", "intercepts", "slopes", "means", "sds")
    print(f"{'case':<12}" + "".join(f"{column:>12}" for column in columns))
    for name, estimates in zip(CASES, ours, strict=True):
        diff = [np.abs(np.subtract(estimates[c], theirs[name][c])).max() for c in columns]
        print(f"{name:<12}" + "".join(f"{value:>12.1e}" for value in diff))
    if write_reference:
        reference = {"mirt": version, "cases": cases, "results": theirs}
        REFERENCE_PATH.write_text(json.dumps(reference))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

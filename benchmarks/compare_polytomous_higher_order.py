"""Compare the structural part of the higher-order model of polytomous attributes with R mirt.

Given expected class counts :math:`\\bar n_c`, the M-step of the higher-order model maximises
:math:`\\sum_c \\bar n_c \\log \\pi_c`, the marginal likelihood of a unidimensional IRT model
whose "items" are the attributes and whose "response patterns" are the attribute patterns,
weighted by the counts. With adjacent-category logits this is the generalised partial credit
model (two levels: the 2PL), which R mirt fits by EM with ``survey.weights`` (frequency
weights) on the same equally spaced quadrature grid (``quadpts``, ``theta_lim = c(-6, 6)``) and
a standard normal ability. In mirt's parameterisation
:math:`P(X = m) \\propto \\exp(m a\\theta + d_m)` with :math:`d_0 = 0`, so flexpydcm's
intercepts are :math:`d_{km} = d_m - d_{m-1}`.

Cases (3 attributes with 3, 2 and 4 levels):

* ``counts_free`` / ``counts_equal`` / ``counts_fixed``: class counts from the generating
  distribution plus noise; flexpydcm's structural M-step iterated to convergence, with free,
  equal (mirt ``constrain``) and fixed (slopes 1) slopes.
* ``fixed_point``: flexpydcm's EM fit of a G-DINA model with the free higher-order model to
  6000 simulated persons. At convergence its structural parameters maximise the structural
  likelihood of the posterior class counts, which are given to mirt; this checks the
  estimates of a whole fit.

Compared: the structural log-likelihood :math:`\\sum_c \\bar n_c \\log \\pi_c` (mirt's
``logLik``) and the intercepts and slopes.

Run with ``uv run python benchmarks/compare_polytomous_higher_order.py``;
``--write-reference`` saves the counts and the R results for
``tests/test_polytomous_higher_order.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import EM, GDINA, HigherOrder, Model, _core, fit, simulate  # noqa: E402
from flexpydcm._design import attribute_patterns, compile_design  # noqa: E402
from flexpydcm._problem import build_problem  # noqa: E402

REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "polytomous_higher_order.json"

LEVELS = (3, 2, 4)
Q = [
    [1, 0, 0], [2, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0],
    [0, 0, 1], [0, 0, 2], [0, 0, 3], [0, 0, 1], [0, 0, 2], [0, 0, 3], [1, 1, 0],
    [2, 0, 2], [0, 1, 3], [2, 1, 0], [1, 0, 1], [0, 1, 2], [2, 0, 3],
]  # fmt: skip
STEPS = [[0.6, -0.7], [0.1], [0.8, 0.0, -0.9]]
SLOPES = [1.4, 1.0, 1.2]
N_POINTS = 41

R_SCRIPT = r"""
suppressMessages({library(mirt); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
out <- list()
for (case in cases) {
  patterns <- do.call(rbind, lapply(case$patterns, unlist))
  colnames(patterns) <- paste0("A", seq_len(ncol(patterns)))
  dat <- as.data.frame(patterns)
  w <- unlist(case$counts)
  itemtype <- ifelse(apply(patterns, 2, max) == 1, "2PL", "gpcm")
  args <- list(data = dat, model = 1, itemtype = itemtype, quadpts = case$n_points,
               survey.weights = w, TOL = 1e-12, verbose = FALSE, SE = FALSE,
               technical = list(theta_lim = c(-6, 6), NCYCLES = 100000, message = FALSE))
  pars <- suppressMessages(do.call(mirt, c(args, list(pars = "values"))))
  constrain <- NULL
  if (case$slopes == "fixed") {
    pars$value[pars$name == "a1"] <- 1
    pars$est[pars$name == "a1"] <- FALSE
  } else if (case$slopes == "equal") {
    constrain <- list(pars$parnum[pars$name == "a1"])
  }
  mod <- suppressMessages(do.call(mirt, c(args, list(pars = pars, constrain = constrain))))
  coefs <- coef(mod, IRTpars = FALSE)
  intercepts <- c()
  slopes <- c()
  for (k in seq_len(ncol(patterns))) {
    cf <- coefs[[k]][1, ]
    slopes <- c(slopes, cf[["a1"]])
    if (itemtype[k] == "2PL") {
      intercepts <- c(intercepts, cf[["d"]])
    } else {
      d <- cf[grep("^d[0-9]+$", names(cf))]
      intercepts <- c(intercepts, diff(d))
    }
  }
  out[[case$name]] <- list(loglik = as.numeric(logLik(mod)), intercepts = unname(intercepts),
                           slopes = unname(slopes), n_iter = extract.mirt(mod, "iterations"),
                           converged = extract.mirt(mod, "converged"))
}
write(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("mirt")), "\n")
"""


def direct_class_probs(levels: tuple[int, ...], steps: list[list[float]], slopes: Any) -> Any:
    """Class proportions with every attribute normalised on its own at every node."""
    nodes = np.linspace(-6, 6, N_POINTS)
    weights = np.exp(-0.5 * nodes**2)
    weights /= weights.sum()
    patterns = attribute_patterns(levels).astype(int)
    probs = np.zeros(len(patterns))
    for node, weight in zip(nodes, weights, strict=True):
        factors = []
        for k, m_k in enumerate(levels):
            logits = np.array([m * slopes[k] * node + sum(steps[k][:m]) for m in range(m_k)])
            p = np.exp(logits - logits.max())
            factors.append((p / p.sum())[patterns[:, k]])
        probs += weight * np.prod(factors, axis=0)
    return probs


def spec_for(slopes: str) -> Model:
    return Model.uniform(GDINA(), q_matrix=Q, attribute_levels=LEVELS).with_latent(
        HigherOrder(slopes=slopes, n_points=N_POINTS)  # type: ignore[arg-type]
    )


def structural_mle(slopes: str, counts: np.ndarray) -> dict[str, Any]:
    """Iterate flexpydcm's structural M-step on fixed class counts to convergence."""
    design = compile_design(spec_for(slopes))
    x = np.zeros((1, len(Q)))
    problem = build_problem(design, x, np.ones_like(x))
    means = jnp.asarray(counts / counts.sum())
    params = jnp.asarray(design.latent_start)
    for _ in range(200):
        new = _core._m_step_latent(design.latent_kind, params, means, problem, n_newton=5)
        if float(jnp.max(jnp.abs(new - params))) < 1e-13:
            params = new
            break
        params = new
    log_probs = _core.latent_log_probs(design.latent_kind, params, problem)
    return split(design.latent_param_names, np.asarray(params), counts, np.asarray(log_probs))


def split(
    names: tuple[str, ...], params: np.ndarray, counts: np.ndarray, log_probs: np.ndarray
) -> dict[str, Any]:
    n_steps = sum(name.startswith("intercept") for name in names)
    slopes = params[n_steps:]
    return {
        "loglik": float(counts @ log_probs),
        "intercepts": params[:n_steps].tolist(),
        "slopes": np.broadcast_to(slopes if len(slopes) else 1.0, (len(LEVELS),)).tolist(),
    }


def fixed_point_case() -> tuple[np.ndarray, dict[str, Any]]:
    """Fit a whole model; return its posterior class counts and structural estimates."""
    base = Model.uniform(GDINA(), q_matrix=Q, attribute_levels=LEVELS)
    truth = direct_class_probs(LEVELS, STEPS, SLOPES)
    data = simulate(base, 6000, guessing=0.1, slip=0.1, class_probs=truth, seed=11)
    result = fit(spec_for("free"), data.responses, method=EM(tol=1e-12, max_iter=100000), se=None)
    assert result.converged
    x = data.responses.to_numpy()
    counts = result._posterior(x, np.ones_like(x), uniform_prior=False).sum(axis=0)
    log_probs = np.log(np.asarray(result.class_probs))
    params = result.latent["estimate"].to_numpy()
    return counts, split(result._design.latent_param_names, params, counts, log_probs)


def build_cases() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    patterns = attribute_patterns(LEVELS).astype(int)
    rng = np.random.default_rng(7)
    base_counts = direct_class_probs(LEVELS, STEPS, SLOPES) * 2000 + rng.uniform(
        0, 20, len(patterns)
    )
    cases, ours = [], {}
    for slopes in ("free", "equal", "fixed"):
        name = f"counts_{slopes}"
        cases.append({"name": name, "slopes": slopes, "counts": base_counts.tolist()})
        ours[name] = structural_mle(slopes, base_counts)
    counts, fixed_point = fixed_point_case()
    cases.append({"name": "fixed_point", "slopes": "free", "counts": counts.tolist()})
    ours["fixed_point"] = fixed_point
    for case in cases:
        case["patterns"] = patterns.tolist()
        case["n_points"] = N_POINTS
    return cases, ours


def differences(ours: dict[str, Any], theirs: dict[str, Any]) -> dict[str, float]:
    return {
        "loglik": abs(ours["loglik"] - theirs["loglik"]),
        "intercepts": float(np.abs(np.subtract(ours["intercepts"], theirs["intercepts"])).max()),
        "slopes": float(np.abs(np.subtract(ours["slopes"], theirs["slopes"])).max()),
    }


def run_r(cases: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "cases.json").write_text(json.dumps(cases))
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
        )
        return version, json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    cases, ours = build_cases()
    version, theirs = run_r(cases)
    print(f"mirt {version}")
    print(f"{'case':<14}{'loglik':>12}{'dLL':>10}{'intercepts':>12}{'slopes':>10}{'R iter':>8}")
    for case in cases:
        name = case["name"]
        diff = differences(ours[name], theirs[name])
        print(
            f"{name:<14}{ours[name]['loglik']:>12.3f}{diff['loglik']:>10.1e}"
            f"{diff['intercepts']:>12.1e}{diff['slopes']:>10.1e}{theirs[name]['n_iter']:>8}"
        )
    if write_reference:
        REFERENCE_PATH.write_text(
            json.dumps({"mirt": version, "cases": cases, "results": theirs}, indent=None)
        )
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

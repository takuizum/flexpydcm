"""Compare the tetrachoric structural models with R mvtnorm.

No DCM package fits the tetrachoric structural model by maximum likelihood: CDM's
``gdina(HOGDINA = 1)`` is the one-factor (probit higher-order) model, but estimated by pairwise
tetrachoric correlations of the expected attribute patterns and a least-squares factor
analysis with the loadings capped at 0.99 (``cdm_tetrachoric``, ``cdm_fa1``,
``gdina_attr_rpf_hogdina``), and R GDINA's higher-order model is logistic. The structural part
is therefore checked with R mvtnorm's ``pmvnorm(algorithm = Miwa())``, a deterministic
algorithm for normal orthant probabilities:

* ``probs``: the class proportions :math:`\\pi_c` for thresholds and correlation matrices with
  2 to 5 attributes (correlations up to 0.99), and for one-factor correlation matrices
  :math:`\\lambda\\lambda^\\top + \\operatorname{diag}(1 - \\lambda_k^2)`. Miwa's grid
  (``steps = 4096``, its maximum) is not always fine enough: on ``K5_0.3`` it differs by 9e-6
  from mvtnorm's Genz-Bretz quasi-Monte Carlo with ``abseps = 1e-12`` (seeded), which
  flexpydcm matches to 9e-9 for 24 to 64 points. Both are therefore reported.
* ``mle``: given class counts, the structural M-step maximises
  :math:`\\sum_c \\bar n_c \\log \\pi_c`. R maximises the same function with ``optim``
  (BFGS) over the thresholds and the same Cholesky parameterisation of the correlations, with
  Miwa's probabilities; flexpydcm iterates its M-step to convergence. Cases: unstructured with
  3 and 4 attributes, one factor with 4 attributes (free and equal loadings), and
  ``fixed_point``: the posterior class counts of a whole EM fit of the unstructured model
  (DINA, 4 attributes, 4000 simulated persons), whose structural estimates are compared.

Compared: :math:`\\pi_c`, the structural log-likelihood and the reported thresholds,
correlations and loadings.

Run with ``uv run python benchmarks/compare_tetrachoric.py``; ``--write-reference`` saves the
inputs and the R results for ``tests/test_tetrachoric.py``, which then runs without R.
"""

from __future__ import annotations

import itertools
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

from flexpydcm import DINA, EM, Model, Tetrachoric, _core, fit, simulate  # noqa: E402
from flexpydcm._design import attribute_patterns, compile_design  # noqa: E402
from flexpydcm._problem import build_problem  # noqa: E402

REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "tetrachoric.json"

R_SCRIPT = r"""
suppressMessages({library(mvtnorm); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
input <- fromJSON(file.path(dir, "input.json"), simplifyVector = FALSE)
mat <- function(x) do.call(rbind, lapply(x, unlist))
orthant <- function(kappa, R, patterns, algorithm = Miwa(steps = 4096)) {
  apply(patterns, 1, function(a) {
    lower <- ifelse(a == 1, kappa, -Inf); upper <- ifelse(a == 1, Inf, kappa)
    tryCatch(
      as.numeric(pmvnorm(lower = lower, upper = upper, corr = R, algorithm = algorithm)),
      error = function(e) NA_real_)
  })
}
chol_corr <- function(v, K) {
  L <- diag(K); pairs <- t(combn(K, 2)); L[pairs[, 2:1, drop = FALSE]] <- v
  L <- L / sqrt(rowSums(L^2)); L %*% t(L)
}
out <- list(probs = list(), mle = list())
for (case in input$probs) {
  set.seed(1)
  out$probs[[case$name]] <- list(
    miwa = orthant(unlist(case$kappa), mat(case$R), mat(case$patterns)),
    genz = orthant(unlist(case$kappa), mat(case$R), mat(case$patterns),
                   GenzBretz(maxpts = 2e7, abseps = 1e-12, releps = 0)))
}
for (case in input$mle) {
  patterns <- mat(case$patterns); n <- unlist(case$counts); K <- ncol(patterns)
  if (case$structure == "unstructured") {
    corr <- function(p) chol_corr(p[-(1:K)], K)
    start <- c(rep(0, K), rep(0, K * (K - 1) / 2))
  } else {
    corr <- function(p) {
      l <- tanh(if (case$loadings == "equal") rep(p[K + 1], K) else p[-(1:K)])
      R <- tcrossprod(l); diag(R) <- 1; R
    }
    start <- c(rep(0, K), rep(0.5, if (case$loadings == "equal") 1 else K))
  }
  negll <- function(p) {
    probs <- pmax(orthant(p[1:K], corr(p), patterns), 1e-300)
    value <- -sum(n * log(probs / sum(probs)))
    if (is.finite(value)) value else 1e10
  }
  fit <- optim(start, negll, method = "BFGS",
               control = list(reltol = 1e-14, maxit = 2000, ndeps = rep(1e-5, length(start))))
  R <- corr(fit$par)
  report <- if (case$structure == "unstructured") R[upper.tri(R)][order(
    row(R)[upper.tri(R)], col(R)[upper.tri(R)])] else {
    l <- tanh(fit$par[-(1:K)]); l }
  out$mle[[case$name]] <- list(loglik = -fit$value, thresholds = fit$par[1:K],
                               report = report, convergence = fit$convergence)
}
write(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("mvtnorm")), "\n")
"""


def one_factor_corr(loadings: np.ndarray) -> np.ndarray:
    corr = np.outer(loadings, loadings)
    np.fill_diagonal(corr, 1.0)
    return corr


def prob_cases() -> list[dict[str, Any]]:
    rng = np.random.default_rng(3)
    cases = []
    for K in (2, 3, 4, 5):
        for strength in (0.3, 0.85):
            A = rng.normal(size=(K, K))
            S = A @ A.T * (1 - strength) + strength * K * np.ones((K, K))
            d = np.sqrt(np.diag(S))
            cases.append(
                {
                    "name": f"K{K}_{strength}",
                    "kappa": rng.normal(0, 0.8, K).tolist(),
                    "R": (S / np.outer(d, d)).tolist(),
                }
            )
    cases.append(
        {
            "name": "near_one",
            "kappa": [0.2, -0.4, 0.6],
            "R": [[1, 0.99, 0.5], [0.99, 1, 0.45], [0.5, 0.45, 1]],
        }
    )
    loadings = np.array([0.8, 0.6, 0.7, 0.5])
    cases.append(
        {
            "name": "one_factor",
            "kappa": [-0.3, 0.1, 0.4, 0.0],
            "R": one_factor_corr(loadings).tolist(),
            "loadings": loadings.tolist(),
        }
    )
    for case in cases:
        case["patterns"] = attribute_patterns(len(case["kappa"])).astype(int).tolist()
    return cases


def ours_probs(case: dict[str, Any]) -> np.ndarray:
    """flexpydcm's class proportions (the one-factor kernel for the one-factor case)."""
    K = len(case["kappa"])
    q = np.eye(K, dtype=int)
    if "loadings" in case:
        spec = Model.uniform(DINA(), q_matrix=q).with_latent(Tetrachoric(structure="one_factor"))
        loadings = np.asarray(case["loadings"])
        scale = np.sqrt(1 - loadings**2)
        params = np.concatenate([-np.asarray(case["kappa"]) / scale, loadings / scale])
    else:
        spec = Model.uniform(DINA(), q_matrix=q).with_latent(Tetrachoric())
        lower = np.linalg.cholesky(np.asarray(case["R"]))
        lower = lower / np.diag(lower)[:, None]
        params = np.concatenate(
            [case["kappa"], [lower[j, i] for i, j in itertools.combinations(range(K), 2)]]
        )
    return np.exp(np.asarray(log_probs(spec, params)))


def log_probs(spec: Model, params: np.ndarray) -> Any:
    design = compile_design(spec)
    x = np.zeros((1, len(spec.item_names)))
    problem = build_problem(design, x, np.ones_like(x))
    return _core.latent_log_probs(design.latent_kind, jnp.asarray(params), problem)


def structural_mle(spec: Model, counts: np.ndarray) -> dict[str, Any]:
    """Iterate flexpydcm's structural M-step on fixed class counts to convergence."""
    design = compile_design(spec)
    x = np.zeros((1, len(spec.item_names)))
    problem = build_problem(design, x, np.ones_like(x))
    means = jnp.asarray(counts / counts.sum())
    params = jnp.asarray(design.latent_start)
    for _ in range(100):
        new = _core._m_step_latent(design.latent_kind, params, means, problem, n_newton=5)
        if float(jnp.max(jnp.abs(new - params))) < 1e-12:
            params = new
            break
        params = new
    return summary(design, np.asarray(params), counts, problem)


def summary(design: Any, params: np.ndarray, counts: np.ndarray, problem: Any) -> dict[str, Any]:
    K = design.patterns.shape[1]
    log_class_probs = np.asarray(_core.latent_log_probs(design.latent_kind, params, problem))
    report = np.asarray(_core.latent_report(design.latent_kind, jnp.asarray(params), K))
    return {
        "loglik": float(counts @ log_class_probs),
        "thresholds": report[:K].tolist(),
        "report": report[K:].tolist(),
    }


def mle_spec(K: int, structure: str, loadings: str = "free") -> Model:
    return Model.uniform(DINA(), q_matrix=np.eye(K, dtype=int)).with_latent(
        Tetrachoric(structure=structure, loadings=loadings)  # type: ignore[arg-type]
    )


FIT_Q = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]] * 4
    + [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]]
)
FIT_R = np.array([[1, 0.6, 0.4, 0.3], [0.6, 1, 0.5, 0.4], [0.4, 0.5, 1, 0.6], [0.3, 0.4, 0.6, 1]])
FIT_KAPPA = np.array([-0.3, 0.0, 0.3, 0.5])


def fixed_point_case() -> tuple[np.ndarray, dict[str, Any]]:
    """Fit the unstructured model; return its posterior class counts and estimates."""
    spec = Model.uniform(DINA(), q_matrix=FIT_Q)
    probs = ours_probs({"kappa": FIT_KAPPA.tolist(), "R": FIT_R.tolist()})
    data = simulate(spec, 4000, guessing=0.15, slip=0.15, class_probs=probs, seed=2)
    result = fit(spec.with_latent(Tetrachoric()), data.responses, method=EM(tol=1e-12), se=None)
    assert result.converged
    x = data.responses.to_numpy()
    counts = result._posterior(x, np.ones_like(x), uniform_prior=False).sum(axis=0)
    log_class_probs = np.log(np.asarray(result.class_probs))
    estimates = result.latent["estimate"].to_numpy()
    return counts, {
        "loglik": float(counts @ log_class_probs),
        "thresholds": estimates[:4].tolist(),
        "report": estimates[4:].tolist(),
    }


def mle_cases() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rng = np.random.default_rng(5)
    cases, ours = [], {}
    settings = [
        ("unstructured_3", 3, "unstructured", "free"),
        ("unstructured_4", 4, "unstructured", "free"),
        ("one_factor_4", 4, "one_factor", "free"),
        ("one_factor_equal_4", 4, "one_factor", "equal"),
    ]
    for name, K, structure, loadings in settings:
        kappa = FIT_KAPPA[:K]
        probs = ours_probs({"kappa": kappa.tolist(), "R": FIT_R[:K, :K].tolist()})
        counts = probs * 3000 + rng.uniform(0, 15, len(probs))
        cases.append(
            {"name": name, "structure": structure, "loadings": loadings, "counts": counts.tolist()}
        )
        ours[name] = structural_mle(mle_spec(K, structure, loadings), counts)
    counts, fixed_point = fixed_point_case()
    cases.append(
        {
            "name": "fixed_point",
            "structure": "unstructured",
            "loadings": "free",
            "counts": counts.tolist(),
        }
    )
    ours["fixed_point"] = fixed_point
    for case in cases:
        K = int(np.log2(len(case["counts"])))
        case["patterns"] = attribute_patterns(K).astype(int).tolist()
    return cases, ours


def differences(ours: dict[str, Any], theirs: dict[str, Any]) -> dict[str, float]:
    def gap(key: str) -> float:
        return float(np.abs(np.subtract(ours[key], theirs[key])).max())

    return {
        "loglik": abs(ours["loglik"] - theirs["loglik"]),
        "thresholds": gap("thresholds"),
        "report": gap("report"),
    }


def run_r(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "input.json").write_text(json.dumps(payload))
        (tmp / "fit.R").write_text(R_SCRIPT)
        run = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True
        )
        if run.returncode:
            raise RuntimeError(run.stderr)
        return run.stdout.strip().splitlines()[-1], json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    probs = prob_cases()
    mle, ours = mle_cases()
    version, theirs = run_r({"probs": probs, "mle": mle})
    print(f"mvtnorm {version}")
    for case in probs:
        ours_p = ours_probs(case)
        r = theirs["probs"][case["name"]]
        print(
            f"probs {case['name']:<12} max |dπ| Miwa {np.abs(ours_p - r['miwa']).max():.1e}, "
            f"Genz-Bretz {np.abs(ours_p - r['genz']).max():.1e}; "
            f"Miwa - Genz-Bretz {np.abs(np.subtract(r['miwa'], r['genz'])).max():.1e}"
        )
    for case in mle:
        name = case["name"]
        diff = differences(ours[name], theirs["mle"][name])
        print(
            f"mle {name:<20} LL {ours[name]['loglik']:.4f}  dLL {diff['loglik']:.1e}  "
            f"thresholds {diff['thresholds']:.1e}  corr/loadings {diff['report']:.1e}  "
            f"(optim convergence {theirs['mle'][name]['convergence']})"
        )
    if write_reference:
        REFERENCE_PATH.write_text(
            json.dumps({"mvtnorm": version, "probs": probs, "mle": mle, "results": theirs})
        )
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

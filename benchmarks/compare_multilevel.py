"""Compare multilevel DCMs with R glca's nonparametric multilevel latent class model.

``glca(..., group =, nclass = C, ncluster = W)`` fits Vermunt's (2003) model with unrestricted
item response probabilities :math:`\\rho_{jc}` in every class. A G-DINA model in which every
item requires every one of K attributes has a free success probability in each of its
:math:`2^K` classes, so with the saturated distribution within the cluster classes it is the
same model with :math:`C = 2^K`, up to the labels of the classes and of the cluster classes.

Cases (simulated by flexpydcm):

* ``k1_w2``: one attribute (C = 2), 2 cluster classes, 8 items, 40 clusters of 20.
* ``k2_w3``: two attributes (C = 4), 3 cluster classes, 10 items, 60 clusters of 8 to 25.

glca runs from its default random starts and from flexpydcm's estimates (``init.param``).
Compared, after matching the labels: the log-likelihood, the number of parameters, the BIC,
the cluster class proportions, the class proportions within the cluster classes and the item
probabilities.

Run with ``uv run python benchmarks/compare_multilevel.py``; ``--write-reference`` saves the
inputs and the R results for ``tests/test_multilevel.py``, which then runs without R.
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

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

from flexpydcm import EM, GDINA, Model, fit  # noqa: E402

REFERENCE = Path(__file__).parents[1] / "tests" / "reference" / "multilevel.json"
METHOD = EM(tol=1e-10, max_iter=20000, n_starts=20, seed=1)

R_SCRIPT = r"""
suppressMessages({library(glca); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
cases <- fromJSON(file.path(args[1], "input.json"), simplifyVector = FALSE)
out <- list()
for (case in cases) {
  X <- do.call(rbind, lapply(case$X, unlist))
  J <- ncol(X)
  d <- data.frame(X + 1)
  names(d) <- paste0("item", seq_len(J))
  d$cl <- unlist(case$cluster)
  f <- as.formula(paste0("item(", paste(names(d)[1:J], collapse = ", "), ") ~ 1"))
  summarise <- function(fit) {
    list(loglik = fit$gof$loglik, bic = fit$gof$BIC, n_params = fit$model$npar,
         omega = unname(fit$param$delta),
         gamma = unname(fit$param$gamma),
         rho = lapply(fit$param$rho, function(r) unname(r[, 2])))
  }
  default <- glca(f, group = cl, data = d, nclass = case$C, ncluster = case$W,
                  std.err = FALSE, n.init = 20, seed = 1, eps = 1e-10, maxiter = 20000,
                  verbose = FALSE)
  init <- list(delta = unlist(case$omega),
               gamma = do.call(rbind, lapply(case$gamma, unlist)),
               rho = lapply(case$rho, function(p) cbind(1 - unlist(p), unlist(p))))
  names(init$rho) <- paste0("item", seq_len(J))
  ours <- glca(f, group = cl, data = d, nclass = case$C, ncluster = case$W,
               std.err = FALSE, init.param = init, n.init = 1, eps = 1e-10,
               maxiter = 20000, verbose = FALSE)
  out[[case$name]] <- list(default = summarise(default), from_flexpydcm = summarise(ours))
}
write_json(out, file.path(args[1], "out.json"), digits = NA, auto_unbox = TRUE)
cat(as.character(packageVersion("glca")), "\n")
"""


def _simulate(
    rng: np.random.Generator,
    n_items: int,
    sizes: np.ndarray,
    class_probs: np.ndarray,
    omega: np.ndarray,
    item_probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw responses: cluster class, then class, then items (latent class model)."""
    rows, cluster = [], []
    for s, size in enumerate(sizes):
        w = rng.choice(len(omega), p=omega)
        c = rng.choice(class_probs.shape[1], size=size, p=class_probs[w])
        rows.append((rng.random((size, n_items)) < item_probs[:, c].T).astype(int))
        cluster += [s] * size
    return np.vstack(rows), np.asarray(cluster)


def build_cases() -> list[dict[str, Any]]:
    rng = np.random.default_rng(2026)
    k1_probs = np.tile([[0.25], [0.8]], 8).T  # (J, C)
    k1_x, k1_cluster = _simulate(
        rng,
        8,
        np.full(40, 20),
        np.array([[0.75, 0.25], [0.2, 0.8]]),
        np.array([0.6, 0.4]),
        k1_probs,
    )
    low, high = 0.2, 0.85
    k2_probs = np.array(
        [[low, high if j % 2 else low, low if j % 2 else high, high] for j in range(10)]
    )
    k2_x, k2_cluster = _simulate(
        rng,
        10,
        rng.integers(8, 26, 60),
        np.array([[0.6, 0.15, 0.15, 0.1], [0.15, 0.3, 0.3, 0.25], [0.05, 0.1, 0.15, 0.7]]),
        np.array([0.45, 0.35, 0.2]),
        k2_probs,
    )
    return [
        {"name": "k1_w2", "K": 1, "W": 2, "X": k1_x.tolist(), "cluster": k1_cluster.tolist()},
        {"name": "k2_w3", "K": 2, "W": 3, "X": k2_x.tolist(), "cluster": k2_cluster.tolist()},
    ]


def model_of(case: dict[str, Any]) -> Model:
    J = len(case["X"][0])
    spec = Model.uniform(GDINA(), q_matrix=np.ones((J, case["K"]), dtype=int))
    return spec.with_clusters(case["W"])


def ours(case: dict[str, Any]) -> dict[str, Any]:
    result = fit(
        model_of(case), np.asarray(case["X"]), cluster=case["cluster"], method=METHOD, se=None
    )
    return {
        "loglik": result.loglik,
        "bic": result.bic,
        "n_params": result.n_params,
        "omega": result.cluster_class_probs.tolist(),
        "gamma": result.class_probs.tolist(),
        "rho": result.item_class_probs.tolist(),
    }


def differences(mine: dict[str, Any], theirs: dict[str, Any]) -> dict[str, float]:
    """Largest absolute differences, over the relabellings of classes and cluster classes."""
    gamma, rho = np.asarray(mine["gamma"]), np.asarray(mine["rho"])
    omega = np.asarray(mine["omega"])
    their_rho = theirs["rho"]
    their_rho = np.asarray(list(their_rho.values()) if isinstance(their_rho, dict) else their_rho)
    their_gamma = np.asarray(theirs["gamma"])
    their_omega = np.asarray(theirs["omega"])
    best: dict[str, float] | None = None
    for classes in itertools.permutations(range(gamma.shape[1])):
        c = list(classes)
        rho_diff = float(np.abs(rho[:, c] - their_rho).max())
        for clusters in itertools.permutations(range(gamma.shape[0])):
            w = list(clusters)
            candidate = {
                "loglik": abs(mine["loglik"] - theirs["loglik"]),
                "bic": abs(mine["bic"] - theirs["bic"]),
                "omega": float(np.abs(omega[w] - their_omega).max()),
                "gamma": float(np.abs(gamma[np.ix_(w, c)] - their_gamma).max()),
                "rho": rho_diff,
            }
            if best is None or sum(candidate.values()) < sum(best.values()):
                best = candidate
    assert best is not None
    return best


def run_r(payload: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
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
    cases = build_cases()
    mine = {case["name"]: ours(case) for case in cases}
    payload = [
        {**case, **{k: mine[case["name"]][k] for k in ("omega", "gamma", "rho")}} for case in cases
    ]
    payload = [{**case, "C": 2 ** case["K"]} for case in payload]
    version, theirs = run_r(payload)
    print(f"glca {version}")
    for case in cases:
        name = case["name"]
        for start, r in theirs[name].items():
            diff = differences(mine[name], r)
            print(
                f"{name:<6} {start:<15} LL {mine[name]['loglik']:.4f} glca {r['loglik']:.4f}  "
                f"dLL {diff['loglik']:.1e}  dBIC {diff['bic']:.1e}  omega {diff['omega']:.1e}  "
                f"gamma {diff['gamma']:.1e}  rho {diff['rho']:.1e}  "
                f"n_params {mine[name]['n_params']}/{r['n_params']}"
            )
    if write_reference:
        REFERENCE.write_text(
            json.dumps({"glca": version, "cases": cases, "results": theirs}, indent=1) + "\n"
        )
        print(f"wrote {REFERENCE}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

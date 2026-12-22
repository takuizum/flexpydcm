"""Compare two-component mixture DCMs with R CDM's ``gdina`` on an augmented attribute.

A mixture of two components with the saturated distribution over (component, pattern) is a DCM
with one more binary attribute :math:`Z` (the component) and the saturated distribution over
:math:`(\\alpha, Z)`. An item freed across the components requires :math:`Z` too:

* a G-DINA item freed across the components is the G-DINA item on its attributes and
  :math:`Z` (all interactions with :math:`Z`);
* a DINA item freed across the components succeeds with :math:`\\delta_0 + \\delta_Z z +
  \\delta_\\eta\\eta + \\delta_{\\eta Z}\\eta z`, :math:`\\eta` the product of its attributes:
  a user-defined design matrix (``gdina(Mj = ...)``) with the identity link.

Items shared by the components do not require :math:`Z`. CDM fits these models by EM with the
item M-step ``method = "ML"``.

Cases (simulated by flexpydcm):

* ``gdina_all_free``: G-DINA, all items freed, 2 attributes.
* ``dina_partial``: DINA, 6 of 15 items freed, 3 attributes.

CDM runs from its default start and from flexpydcm's estimates (the class proportions and the
item parameters), which also aligns the labels. CDM's skill space is saturated
(``reduced.skillspace = FALSE``; with four attributes it would otherwise be log-linear).

Compared: the log-likelihood, the number of parameters, the mixing proportions, the item
success probabilities of every component and the class proportions.

Run with ``uv run python benchmarks/compare_mixture.py``; ``--write-reference`` saves the
inputs and the R results for ``tests/test_mixture.py``, which then runs without R.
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

from flexpydcm import DINA, EM, GDINA, FitResult, Model, fit, simulate  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402

REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "mixture.json"

R_SCRIPT = r"""
suppressMessages({library(CDM); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "input.json"), simplifyVector = FALSE)
mat <- function(x) do.call(rbind, lapply(x, function(r) as.numeric(unlist(r))))
out <- list()
for (case in cases) {
  X <- mat(case$X); Q <- mat(case$Q); K <- ncol(Q) - 1; J <- nrow(Q)
  free <- unlist(case$free) == 1
  ctrl <- list(conv.crit = 1e-10, dev.crit = 1e-10, maxit = 20000, progress = FALSE,
               method = "ML", linkfct = "identity", reduced.skillspace = FALSE)
  # Item design matrices over CDM's reduced patterns (rows of Aj; Z is the last attribute).
  base <- do.call(gdina, c(list(data = X, q.matrix = Q, maxit = 1), ctrl[-c(1:3)]))
  Mj <- base$Mj
  if (case$items == "DINA") {
    for (j in 1:J) {
      A <- base$Aj[[j]]; req <- which(Q[j, ] > 0)
      if (free[j]) {
        own <- A[, seq_len(ncol(A) - 1), drop = FALSE]; z <- A[, ncol(A)]
        eta <- apply(own, 1, prod)
        Mj[[j]] <- list(cbind(1, z, eta, eta * z), c("0", "Z", "eta", "eta-Z"))
      } else {
        Mj[[j]] <- list(cbind(1, apply(A, 1, prod)), c("0", "eta"))
      }
    }
  }
  fit_cdm <- function(init) {
    args <- c(list(data = X, q.matrix = Q, Mj = Mj), ctrl)
    if (!is.null(init)) {
      # Item parameters from flexpydcm's success probabilities of every (component, pattern).
      patterns <- mat(init$patterns)
      args$delta.init <- lapply(1:J, function(j) {
        A <- base$Aj[[j]]; req <- which(Q[j, ] > 0); own <- req[req <= K]
        p <- apply(A, 1, function(a) {
          z <- if (Q[j, K + 1] > 0) a[length(a)] else 0
          k <- which(apply(patterns[, own, drop = FALSE], 1, function(r)
            all(r == a[seq_along(own)])))[1]
          init$item_probs[[j]][[z + 1]][[k]]
        })
        as.vector(qr.solve(Mj[[j]][[1]], p))
      })
      args$attr.prob.init <- unlist(init$class_probs)
    }
    m <- do.call(gdina, args)
    P <- t(sapply(1:J, function(j) {
      A <- m$Aj[[j]]; d <- m$delta[[j]]; M <- Mj[[j]][[1]]
      z <- if (Q[j, K + 1] > 0) A[, ncol(A)] else rep(NA, nrow(A))
      p <- as.vector(M %*% d)
      # success probabilities (component Z = 0, Z = 1) x (none, all own attributes)
      own <- if (Q[j, K + 1] > 0) A[, seq_len(ncol(A) - 1), drop = FALSE] else A
      all <- apply(own, 1, prod) == 1; none <- rowSums(own) == 0
      if (Q[j, K + 1] > 0) c(p[none & z == 0], p[all & z == 0], p[none & z == 1], p[all & z == 1])
      else c(p[none], p[all], p[none], p[all])
    }))
    list(loglik = m$loglike, n_params = m$Npars, converged = m$converged, iter = m$iter,
         attribute_patt = m$attribute.patt.splitted, class_probs = m$attribute.patt$class.prob,
         item_probs = P)
  }
  res <- list(default = fit_cdm(NULL))
  if (!is.null(case$init)) res$from_flexpydcm <- fit_cdm(case$init)
  out[[case$name]] <- res
}
write(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("CDM")), "\n")
"""

METHOD = EM(tol=1e-10, max_iter=20000, n_starts=10, seed=1)


def _data(spec: Model, sizes: tuple[int, int], noise: tuple[float, float]) -> pd.DataFrame:
    parts = [
        simulate(spec, n, guessing=g, slip=g, seed=10 + k).responses
        for k, (n, g) in enumerate(zip(sizes, noise, strict=True))
    ]
    return pd.concat(parts, ignore_index=True)


def gdina_case() -> tuple[Model, pd.DataFrame, np.ndarray]:
    q = np.array([[1, 0], [0, 1]] * 5 + [[1, 1]] * 4)
    spec = Model.uniform(GDINA(), q_matrix=q)
    data = _data(spec, (900, 600), (0.1, 0.3))
    return spec.with_mixture(2).free_across_groups(items=spec.item_names), data, np.ones(len(q))


def dina_case() -> tuple[Model, pd.DataFrame, np.ndarray]:
    q = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 4 + [[1, 1, 0], [0, 1, 1], [1, 0, 1]])
    spec = Model.uniform(DINA(), q_matrix=q)
    data = _data(spec, (1200, 800), (0.1, 0.3))
    free = np.zeros(len(q))
    free[:6] = 1
    chosen = [name for name, f in zip(spec.item_names, free, strict=True) if f]
    return spec.with_mixture(2).free_across_groups(items=chosen), data, free


def item_probs(result: FitResult) -> np.ndarray:
    """(J, 4): success probabilities (c1 none, c1 all, c2 none, c2 all) of every item."""
    table = result.parameters
    rows = []
    for item in result.spec.item_names:
        sub = table[table["item"] == item]
        values = []
        for component in ("c1", "c2"):
            part = sub[sub["component"].isin([component, None])]
            if part["component"].isna().all():
                part = sub
            estimates = part["estimate"].to_numpy()
            values += [estimates[0], estimates.sum()]
        rows.append(values)
    return np.array(rows)


def ours(spec: Model, data: pd.DataFrame) -> tuple[FitResult, dict[str, Any]]:
    result = fit(spec, data, method=METHOD, se=None)
    assert result.converged
    omega = result.mixture_probs["proportion"].to_numpy()
    return result, {
        "loglik": result.loglik,
        "n_params": result.n_params,
        "omega": omega.tolist(),
        "item_probs": item_probs(result).tolist(),
        "class_probs": np.asarray(result.class_probs).tolist(),
    }


def cdm_init(result: FitResult, free: np.ndarray, K: int) -> dict[str, Any]:
    """CDM starting values from flexpydcm's estimates, with Z = 1 for component c2.

    ``item_probs[j][g][c]``: success probability of item ``j`` in component ``g`` and pattern
    ``c`` (``patterns`` order); R turns them into item parameters by least squares on its
    design matrices.
    """
    design = result._design
    P = np.asarray(result.item_class_probs).reshape(design.M.shape[0], 2, -1)
    item_probs = []
    for j in range(len(free)):
        rows = np.flatnonzero(design.item_source == j)
        if free[j]:  # the virtual item of component g, in the classes of g
            item_probs.append([P[rows[g], g].tolist() for g in range(2)])
        else:
            item_probs.append([P[rows[0], 0].tolist()] * 2)
    # CDM's classes: attribute patterns of K + 1 attributes, the first varying fastest.
    patterns = attribute_patterns(K + 1)[:, ::-1]
    class_probs = np.asarray(result.class_probs).reshape(2, -1)
    lookup = {tuple(p): k for k, p in enumerate(attribute_patterns(K).astype(int))}
    init = [class_probs[int(p[K]), lookup[tuple(p[:K].astype(int))]] for p in patterns]
    return {
        "patterns": attribute_patterns(K).astype(int).tolist(),
        "item_probs": item_probs,
        "class_probs": init,
    }


def to_ours_order(theirs: dict[str, Any], K: int) -> dict[str, Any]:
    """Map CDM's (Z, pattern) class proportions to flexpydcm's (component, pattern) order."""
    patterns = np.asarray(theirs["attribute_patt"]).astype(int)
    probs = np.asarray(theirs["class_probs"])
    lookup = {tuple(p): k for k, p in enumerate(attribute_patterns(K).astype(int))}
    ordered = np.zeros((2, 2**K))
    for p, value in zip(patterns, probs, strict=True):
        ordered[p[K], lookup[tuple(p[:K])]] = value
    omega = ordered.sum(axis=1)
    item = np.asarray(theirs["item_probs"])
    if omega[1] > omega[0]:  # flexpydcm orders the components by decreasing omega
        ordered, omega, item = ordered[::-1], omega[::-1], item[:, [2, 3, 0, 1]]
    return {
        "loglik": theirs["loglik"],
        "n_params": theirs["n_params"],
        "omega": omega.tolist(),
        "item_probs": item.tolist(),
        "class_probs": ordered.ravel().tolist(),
    }


def differences(mine: dict[str, Any], theirs: dict[str, Any]) -> dict[str, float]:
    def gap(key: str) -> float:
        return float(np.abs(np.subtract(mine[key], theirs[key])).max())

    return {
        "loglik": abs(mine["loglik"] - theirs["loglik"]),
        "omega": gap("omega"),
        "items": gap("item_probs"),
        "classes": gap("class_probs"),
    }


def build_cases() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    payload, mine = [], {}
    for name, items, build in (
        ("gdina_all_free", "GDINA", gdina_case),
        ("dina_partial", "DINA", dina_case),
    ):
        spec, data, free = build()
        result, summary = ours(spec, data)
        K = spec.q_matrix.shape[1]
        q = np.column_stack([spec.q_matrix, free.astype(int)])
        case = {
            "name": name,
            "items": items,
            "X": data.to_numpy().astype(int).tolist(),
            "Q": q.tolist(),
            "free": free.astype(int).tolist(),
            "K": K,
        }
        case["init"] = cdm_init(result, free, K)
        payload.append(case)
        mine[name] = summary
    return payload, mine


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
    payload, mine = build_cases()
    version, theirs = run_r(payload)
    print(f"CDM {version}")
    for case in payload:
        for start, r in theirs[case["name"]].items():
            mapped = to_ours_order(r, case["K"])
            diff = differences(mine[case["name"]], mapped)
            print(
                f"{case['name']:<16} {start:<15} LL {mine[case['name']]['loglik']:.4f} "
                f"CDM {r['loglik']:.4f}  dLL {diff['loglik']:.1e}  omega {diff['omega']:.1e}  "
                f"items {diff['items']:.1e}  classes {diff['classes']:.1e}  "
                f"n_params {mine[case['name']]['n_params']}/{r['n_params']}  "
                f"(converged {r['converged']}, {r['iter']} iterations)"
            )
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps({"cdm": version, "cases": payload, "results": theirs}))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

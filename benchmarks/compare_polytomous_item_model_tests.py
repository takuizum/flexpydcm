"""Compare the item-level tests of reduced models on polytomous attributes with R GDINA.

* ``pgdina``: the pG-DINA model (Chen & de la Torre, 2013), 3 attributes with 3, 3 and 2 levels.
  GDINA's ``modelcomp()`` replaces the Q-matrix by the indicators of the required levels
  (``Q > 0.5``), so it tests DINA, DINO, ACDM, LLM and RRUM of those indicators. The Wald tests
  are compared with ``modelcomp(method = "Wald", Wald.args = list(SE.type = 3))`` and the
  likelihood ratios with the deviances of ``GDINA()`` fits in which one item has the reduced
  model (``modelcomp(method = "LR")`` stops refitting at GDINA's default criterion).
* ``pgdina_groups``: the same for two groups that share the items (``GDINA(group = )``).
* ``spcdm``: the sp-CDM, 2 attributes with 3 levels. R has no sp-CDM; GDINA fits the same model
  as a G-DINA model on the dummy attributes ``1{A >= m}`` with a linear hierarchy (``att.str``).
  Its ``modelcomp()`` refuses hierarchies, so the reduced models are fitted by ``GDINA()``: the
  pG-DINA is the G-DINA model on the dummies of the required levels only, and the fA-M with the
  three links are ACDM, LLM and RRUM on all the dummies. The Wald statistics are computed in the
  R script from GDINA's estimates and covariance (``extract(what = "catprob.cov", SE.type = 3)``).
  GDINA stops with an error ("problem with matrix inverse") in one of the 40 refits, the RRUM of
  item 12, which has no reference.

Run with ``uv run python benchmarks/compare_polytomous_item_model_tests.py``;
``--write-reference`` saves the data and the R results for
``tests/test_polytomous_item_model_tests.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import (  # noqa: E402
    ACDM,
    DINA,
    DINO,
    EM,
    FAM,
    GDINA,
    SPCDM,
    FitResult,
    Model,
    Saturated,
    fit,
    simulate,
)

R_SCRIPT = r"""
suppressMessages({library(GDINA); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
links <- list(identity = list(h = identity, d = function(p) 1 + 0 * p),
              logit = list(h = qlogis, d = function(p) 1 / (p * (1 - p))),
              log = list(h = log, d = function(p) 1 / p))
wald_by_hand <- function(p, V, D, link) {
  s <- svd(D, nu = nrow(D))
  R <- t(s$u[, (sum(s$d > 1e-10) + 1):nrow(D), drop = FALSE])
  V <- diag(link$d(p)) %*% V %*% diag(link$d(p))
  x <- R %*% link$h(p)
  c(t(x) %*% MASS::ginv(R %*% V %*% t(R)) %*% x, nrow(R))
}
out <- list()
for (name in names(cases)) {
  case <- cases[[name]]
  X <- do.call(rbind, lapply(strsplit(unlist(case$responses), ""), as.numeric))
  Q <- do.call(rbind, lapply(case$r_q, unlist))
  att.str <- if (length(case$pairs)) lapply(case$pairs, unlist)
  group <- if (case$groups > 1) rep(seq_len(case$groups), each = nrow(X) / case$groups)
  J <- ncol(X)
  estimate <- function(Q, model) GDINA(
    X, Q, model = model, group = group, att.str = att.str, verbose = 0,
    conv.type = c("ip", "mp"), control = list(conv.crit = 1e-9, maxitr = 20000))
  f <- estimate(Q, "GDINA")
  tested <- unlist(case$tested) + 1
  if (is.null(att.str)) {
    models <- c("DINA", "DINO", "ACDM", "LLM", "RRUM")
    w <- modelcomp(f, method = "Wald", Wald.args = list(SE.type = 3))
    x2 <- unname(w$stats)
    df <- unname(w$df)
  } else {
    models <- c("GDINA", "ACDM", "LLM", "RRUM")
    cov <- extract(f, "catprob.cov", SE.type = 3)
    x2 <- df <- matrix(NA, length(tested), 4)
    for (i in seq_along(tested)) {
      j <- tested[i]
      p <- extract(f, "catprob.parm")[[j]]
      at <- cov$index[cov$index$cat == j, 5]
      bits <- do.call(rbind, lapply(strsplit(gsub("[P()]", "", names(p)), ""), as.numeric))
      reached <- bits[, unlist(case$r_required[[j]])[Q[j, ] > 0] > 0, drop = FALSE]
      designs <- list(cbind(1, reached, apply(reached, 1, prod)), cbind(1, bits),
                      cbind(1, bits), cbind(1, bits))
      for (m in seq_len(4)) {
        if (m > 1 && ncol(bits) == 2) next  # one attribute: the fA-M is the sp-CDM
        w <- wald_by_hand(p, cov$cov[at, at], designs[[m]],
                          links[[c("identity", "identity", "logit", "log")[m]]])
        x2[i, m] <- w[1]
        df[i, m] <- w[2]
      }
    }
  }
  lr <- parallel::mclapply(seq_along(x2), function(at) {
    if (is.na(x2[at])) return(NA)
    j <- tested[(at - 1) %% nrow(x2) + 1]
    model <- replace(rep("GDINA", J), j, models[(at - 1) %/% nrow(x2) + 1])
    if (!is.null(att.str) && model[j] == "GDINA") Q[j, ] <- unlist(case$r_required[[j]])
    deviance(estimate(Q, model)) - deviance(f)
  }, mc.cores = 4, mc.preschedule = FALSE)
  out[[name]] <- list(loglik = as.numeric(logLik(f)), models = models, x2 = x2, df = df,
                      lr = matrix(sapply(lr, function(x) if (is.numeric(x)) x else NA), nrow(x2)))
}
write(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE, na = "null"),
      file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

PGDINA_Q = [
    [1, 0, 0], [2, 0, 0], [0, 1, 0], [0, 2, 0], [0, 0, 1], [0, 0, 1], [1, 0, 0], [0, 2, 0],
    [2, 1, 0], [1, 2, 0], [2, 0, 1], [0, 1, 1], [0, 2, 1], [2, 2, 0], [1, 1, 1],
]  # fmt: skip
SPCDM_Q = [
    row
    for row in ([1, 0], [2, 0], [0, 1], [0, 2], [1, 1], [2, 1], [1, 2], [2, 2])
    for _ in range(2)
]
SETTINGS: dict[str, dict[str, Any]] = {
    "pgdina": {"q": PGDINA_Q, "levels": [3, 3, 2], "model": "GDINA", "groups": 1, "n": 3000},
    "pgdina_groups": {"q": PGDINA_Q, "levels": [3, 3, 2], "model": "GDINA", "groups": 2, "n": 1500},
    "spcdm": {"q": SPCDM_Q, "levels": [3, 3], "model": "SPCDM", "groups": 1, "n": 3000},
}
GENERATING = {"GDINA": (DINA(), DINO(), ACDM()), "SPCDM": (DINA(), FAM())}
"""Models the items are simulated from, in turn."""
ITEM_MODELS: dict[str, Any] = {"GDINA": GDINA, "SPCDM": SPCDM}
LABELS = {
    "GDINA": ("DINA", "DINO", "ACDM", "LLM", "RRUM"),
    "SPCDM": ("GDINA", "FAM", "FAM(link='logit')", "FAM(link='log')"),
}
"""flexpydcm's names of the reduced models, in the order of the columns of the R results."""
METHOD = EM(tol=1e-10, max_iter=50000)
REFERENCE_PATH = (
    Path(__file__).parents[1] / "tests" / "reference" / "polytomous_item_model_tests.json"
)


def simulate_cases() -> dict[str, dict[str, Any]]:
    """Simulate every case and add GDINA's Q-matrix, attribute structure and tested items."""
    cases = {}
    for seed, (name, settings) in enumerate(SETTINGS.items(), start=1):
        rng = np.random.default_rng(seed)
        q, levels = np.asarray(settings["q"]), settings["levels"]
        generating = GENERATING[settings["model"]]
        truth = Model.from_items(
            {f"item{j + 1}": generating[j % len(generating)] for j in range(len(q))},
            q_matrix=q,
            attribute_levels=tuple(levels),
        )
        responses = np.vstack(
            [
                simulate(truth, settings["n"], guessing=0.2, slip=0.15, seed=rng).responses
                for _ in range(settings["groups"])
            ]
        )
        case = {**settings, "r_q": settings["q"], "pairs": []}
        case["tested"] = np.flatnonzero((q > 0).sum(axis=1) > 1).tolist()
        if settings["model"] == "SPCDM":  # the G-DINA model on the dummy attributes
            columns = [(k, m) for k, m_k in enumerate(levels) for m in range(1, m_k)]
            case["r_q"] = [[int(row[k] > 0) for k, _ in columns] for row in settings["q"]]
            case["r_required"] = [[int(row[k] == m) for k, m in columns] for row in settings["q"]]
            case["pairs"] = [
                [e + 1, e + 2] for e, (k, m) in enumerate(columns) if (k, m + 1) in columns
            ]
            case["tested"] = list(range(len(q)))  # one polytomous attribute is enough
        case["responses"] = ["".join(str(int(x)) for x in row) for row in responses]
        cases[name] = case
    return cases


def case_data(case: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Responses and group labels of a case."""
    values = np.array([[int(c) for c in row] for row in case["responses"]])
    responses = pd.DataFrame(values, columns=[f"item{j + 1}" for j in range(values.shape[1])])
    if case["groups"] == 1:
        return responses, None
    return responses, np.repeat(["g1", "g2"], len(values) // 2)


@cache
def _fit(text: str) -> FitResult:
    case = json.loads(text)
    responses, group = case_data(case)
    spec = Model.uniform(
        ITEM_MODELS[case["model"]](),
        q_matrix=np.asarray(case["q"]),
        attribute_levels=tuple(case["levels"]),
    )
    if group is not None:
        spec = spec.with_groups(g1=Saturated(), g2=Saturated())
    return fit(spec, responses, group=group, method=METHOD, se="opg")


def our_fit(case: dict[str, Any]) -> FitResult:
    """flexpydcm's fit of a case."""
    return _fit(json.dumps(case))


def reference_table(case: dict[str, Any], r: dict[str, Any]) -> pd.DataFrame:
    """The R results by item and model: ``wald``, ``df`` and ``lr`` (NaN if GDINA fails)."""
    rows = [
        (f"item{j + 1}", label, r["x2"][i][m], r["df"][i][m], r["lr"][i][m])
        for i, j in enumerate(case["tested"])
        for m, label in enumerate(LABELS[case["model"]])
        if r["x2"][i][m] is not None
    ]
    table = pd.DataFrame(rows, columns=["item", "model", "wald", "df", "lr"])
    return table.set_index(["item", "model"]).astype({"lr": float})


def run_r(cases: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """Run GDINA on every case; return its version and the results."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "cases.json").write_text(json.dumps(cases))
        (tmp / "fit.R").write_text(R_SCRIPT)
        done = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True
        )
        if done.returncode:
            raise RuntimeError(done.stderr[-2000:])
        return f"GDINA {done.stdout.split()[-1]}", json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Run GDINA and print the largest differences from flexpydcm."""
    cases = simulate_cases()
    version, reference = run_r(cases)
    if write_reference:
        REFERENCE_PATH.write_text(
            json.dumps({"versions": version, "data": cases, "results": reference})
        )
        print(f"wrote {REFERENCE_PATH}")
    print(version)
    for name, case in cases.items():
        result = our_fit(case)
        responses, group = case_data(case)
        r = reference_table(case, reference[name])
        wald = result.item_model_tests().set_index(["item", "model"])
        lr = result.item_model_tests(responses, group=group, test="lr")
        lr = lr.set_index(["item", "model"])
        relative = (wald["x2"] / r["wald"] - 1).abs()
        print(
            f"{name}: {len(r)} tests, same rows {set(wald.index) == set(r.index)}, "
            f"loglik {result.loglik - reference[name]['loglik']:+.1e}; "
            f"Wald max relative difference {relative.max():.1e}, "
            f"LR max |difference| {(lr['x2'] - r['lr']).abs().max():.1e} "
            f"(R fails for {r['lr'].isna().sum()}), df equal "
            f"{(wald['df'] == r['df']).all()} and {(lr['df'] == r['df']).all()}; "
            f"rejected (Wald) {(wald['adj_p'] < 0.05).sum()}"
        )


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

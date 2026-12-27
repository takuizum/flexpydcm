"""Compare item fit and DIF tests on polytomous attributes with R GDINA.

``itemfit()`` and ``dif()`` of GDINA take a Q-matrix of required levels (the pG-DINA model;
Chen & de la Torre, 2013) and compute what they compute for binary attributes. R has no sp-CDM;
GDINA fits the same model as a G-DINA model on the dummy attributes ``1{A >= m}`` with a linear
hierarchy (``att.str``), and its ``itemfit()`` and likelihood ratios are compared with it.

* Item fit (``itemfit(N.resampling = 4e6)``): GDINA simulates the expected values, flexpydcm
  computes them exactly at its own estimates; the observed values agree exactly.
* DIF: two groups; items 6 and 9 have a lower success probability in the second group. For every
  item the model is fitted with that item freed across groups and the others shared. Wald:
  ``dif(method = "wald", SE.type = 3)``, which leaves out the covariances between the groups;
  flexpydcm's statistic with ``block_diagonal=True`` reproduces it. Likelihood ratio:
  the deviances of ``GDINA(group = )`` fits in which the item of the second group is an item of
  its own, as in ``dif(method = "LR")``. That function is not called: its ``control`` argument
  does not reach the fits (R matches it to ``control.maxitr``), so they stop early.

Run with ``uv run python benchmarks/compare_polytomous_diagnostics.py``; ``--write-reference``
saves the data and the R results for ``tests/test_polytomous_diagnostics.py``, which then runs
without R.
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
    DINA,
    EM,
    GDINA,
    SPCDM,
    FitResult,
    Model,
    Saturated,
    fit,
    simulate,
)
from flexpydcm._design import attribute_patterns  # noqa: E402
from flexpydcm._dif import group_wald_test  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(GDINA); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
control <- list(conv.crit = 1e-9, maxitr = 20000)
type <- c("ip", "mp")
each_item <- function(J, test)
  simplify2array(parallel::mclapply(seq_len(J), test, mc.cores = 4))
out <- list()
for (name in names(cases)) {
  message(Sys.time(), " ", name)
  case <- cases[[name]]
  X <- do.call(rbind, lapply(strsplit(unlist(case$responses), ""), as.numeric))
  Q <- do.call(rbind, lapply(case$r_q, unlist))
  att.str <- if (length(case$pairs)) lapply(case$pairs, unlist)
  J <- ncol(X)
  one <- GDINA(X, Q, model = case$r_model, att.str = att.str, verbose = 0, conv.type = type,
               control = control)
  it <- itemfit(one, N.resampling = 4e6, digits = 12)
  g <- rep(1:2, each = nrow(X) / 2)
  grouped <- function(X, Q) GDINA(X, Q, model = case$r_model, group = g, att.str = att.str,
                                  verbose = 0, conv.type = type, control = control)
  shared <- grouped(X, Q)
  lr <- each_item(J, function(j) {  # item j of the second group is an item of its own
    freed <- grouped(cbind(replace(X, cbind(which(g == 2), j), NA),
                           ifelse(g == 2, X[, j], NA)), rbind(Q, Q[j, ]))
    c(deviance(shared) - deviance(freed),
      npar(freed)$`No. of parameters` - npar(shared)$`No. of parameters`)
  })
  result <- list(loglik = unbox(as.numeric(logLik(one))), p = it$p, r = it$r, logOR = it$logOR,
                 max = unname(it$max.itemlevel.fit), lr_x2 = lr[1, ], lr_df = lr[2, ])
  if (is.null(att.str)) {
    wald <- each_item(J, function(j) {
      d <- dif(X, Q, group = g, model = case$r_model, method = "wald",
               anchor.items = setdiff(seq_len(J), j), dif.items = j, SE.type = 3,
               conv.type = type, control = control)
      c(d$test[["Wald stat."]], d$test$df)
    })
    result$wald_x2 <- wald[1, ]
    result$wald_df <- wald[2, ]
  }
  out[[name]] <- result
}
write(toJSON(out, digits = NA, matrix = "rowmajor", dataframe = "columns"),
      file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

Q = [
    [1, 0], [2, 0], [0, 1], [0, 2], [1, 1], [2, 1],
    [1, 2], [2, 2], [1, 0], [0, 1], [2, 0], [0, 2],
]  # fmt: skip
PAIRED_Q = [row for row in Q[:8] for _ in range(2)]
Q_MATRICES = {"GDINA": Q, "DINA": Q, "SPCDM": PAIRED_Q}  # the sp-CDM needs more items
LEVELS = (3, 3)
CASES = ("GDINA", "DINA", "SPCDM")
ITEM_MODELS: dict[str, Any] = {"GDINA": GDINA, "DINA": DINA, "SPCDM": SPCDM}
DIF_ITEMS = ("item6", "item9")
METHOD = EM(tol=1e-10, max_iter=50000)
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "polytomous_diagnostics.json"


def specification(name: str) -> Model:
    """Model of a case, for one population."""
    return Model.uniform(
        ITEM_MODELS[name](), q_matrix=np.asarray(Q_MATRICES[name]), attribute_levels=LEVELS
    )


def simulate_cases(n_persons: int = 1500) -> dict[str, dict[str, Any]]:
    """Simulate two groups per case and add GDINA's Q-matrix, model and attribute structure."""
    cases = {}
    total = attribute_patterns(LEVELS).sum(axis=1)
    for seed, name in enumerate(CASES, start=1):
        rng = np.random.default_rng(seed)
        q = Q_MATRICES[name]
        truth = DINA() if name == "SPCDM" else ITEM_MODELS[name]()
        spec = Model.uniform(truth, q_matrix=np.asarray(q), attribute_levels=LEVELS)
        guessing = rng.uniform(0.1, 0.25, spec.n_items)
        slip = rng.uniform(0.1, 0.25, spec.n_items)
        rows = []
        for tilt, shift in ((-0.2, 0.0), (0.2, 0.15)):
            weights = np.exp(tilt * total)
            changed = np.isin(spec.item_names, DIF_ITEMS)
            rows.append(
                simulate(
                    spec,
                    n_persons,
                    guessing=guessing,
                    slip=slip + shift * changed,
                    class_probs=weights / weights.sum(),
                    seed=rng,
                ).responses.to_numpy()
            )
        case: dict[str, Any] = {"r_q": q, "r_model": name, "pairs": []}
        if name == "SPCDM":  # the G-DINA model on the dummy attributes
            columns = [(k, m) for k, m_k in enumerate(LEVELS) for m in range(1, m_k)]
            case["r_model"] = "GDINA"
            case["r_q"] = [[int(row[k] > 0) for k, _ in columns] for row in q]
            case["pairs"] = [
                [e + 1, e + 2] for e, (k, m) in enumerate(columns) if (k, m + 1) in columns
            ]
        case["responses"] = ["".join(str(int(x)) for x in row) for row in np.vstack(rows)]
        cases[name] = case
    return cases


def case_data(case: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray]:
    """Responses and group labels of a case."""
    values = np.array([[int(c) for c in row] for row in case["responses"]])
    names = [f"item{j + 1}" for j in range(values.shape[1])]
    return pd.DataFrame(values, columns=names), np.repeat(["g1", "g2"], len(values) // 2)


@cache
def _fits(name: str, text: str) -> tuple[FitResult, FitResult]:
    responses, labels = case_data(json.loads(text))
    spec = specification(name)
    groups = spec.with_groups(g1=Saturated(), g2=Saturated())
    return (
        fit(spec, responses, method=METHOD, se=None),
        fit(groups, responses, group=labels, method=METHOD, se=None),
    )


def our_fits(name: str, case: dict[str, Any]) -> tuple[FitResult, FitResult]:
    """flexpydcm's fits of a case: one population and two groups."""
    return _fits(name, json.dumps(case))


def item_fit_differences(name: str, case: dict[str, Any], r: dict[str, Any]) -> dict[str, float]:
    """Largest differences of the item fit statistics from ``itemfit()``."""
    result, _ = our_fits(name, case)
    responses, _ = case_data(case)
    items, pairs = result.item_fit(responses), result.item_pair_fit(responses)
    largest = np.asarray(r["max"], dtype=float)
    comparisons = {
        "observed": [
            (items["proportion"], r["p"]["observed.p"]),
            (pairs["correlation"], r["r"]["observed.r"]),
            (pairs["log_odds_ratio"], r["logOR"]["observed.logOR"]),
        ],
        "expected p": [(items["expected_proportion"], r["p"]["expected.p"])],
        "expected r": [(pairs["expected_correlation"], r["r"]["expected.r"])],
        "expected logOR": [(pairs["expected_log_odds_ratio"], r["logOR"]["expected.logOR"])],
        "|z|": [
            (items["z_proportion"].abs(), r["p"]["zstat"]),
            (pairs["z_correlation"].abs(), r["r"]["zstat"]),
            (pairs["z_log_odds_ratio"].abs(), r["logOR"]["zstat"]),
            (items["max_z_correlation"], largest[:, 2]),
            (items["max_z_log_odds_ratio"], largest[:, 5]),
        ],
    }
    return {
        label: max(
            float(np.abs(np.asarray(mine) - np.asarray(theirs, dtype=float)).max())
            for mine, theirs in both
        )
        for label, both in comparisons.items()
    }


def block_wald(name: str, case: dict[str, Any], item: str) -> tuple[float, int, float]:
    """Wald test of one item without the covariances between the groups, as GDINA."""
    _, shared = our_fits(name, case)
    responses, labels = case_data(case)
    freed = fit(
        shared.spec.free_across_groups(items=[item]),
        responses,
        group=labels,
        method=METHOD,
        se="opg",
    )
    return group_wald_test(freed, item, block_diagonal=True)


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
        r = reference[name]
        one, shared = our_fits(name, case)
        responses, labels = case_data(case)
        print(f"{name}: loglik {one.loglik - r['loglik']:+.1e}")
        for label, value in item_fit_differences(name, case, r).items():
            print(f"  {label:>16}: max |difference| {value:.1e}")
        lr = shared.dif(responses, group=labels, test="lr")
        print(
            f"  LR max |difference| {np.abs(lr['x2'] - r['lr_x2']).max():.1e}, "
            f"df equal {list(lr['df']) == r['lr_df']}; "
            f"adj_p < 0.05: {list(lr.loc[lr['adj_p'] < 0.05, 'item'])}"
        )
        if "wald_x2" in r:
            wald = np.array([block_wald(name, case, item) for item in shared.spec.item_names])
            print(
                "  Wald (block diagonal) max relative difference "
                f"{np.abs(wald[:, 0] / r['wald_x2'] - 1).max():.1e}, "
                f"df equal {list(wald[:, 1]) == r['wald_df']}"
            )


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

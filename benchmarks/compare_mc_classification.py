"""Compare classification accuracy and model comparison of MC-DINA fits with R CDM.

The cases are those of ``compare_mcdina.py`` where CDM's ``mcdina`` reaches the maximum. Each
package is evaluated at its own fit.

- **Accuracy and consistency**: CDM's ``cdm.est.class.accuracy()`` stops with an error for an
  ``mcdina`` fit, in the part that simulates new responses (columns ``Pa_sim`` and ``Pc_sim``).
  The columns ``Pa_est`` and ``Pc_est``, which flexpydcm computes, need the posterior and the
  likelihood only, so CDM's own function is evaluated without the statements that simulate.
  CDM adds 1e-7 in the consistency, hence the differences of about 1e-6 there.
- **Likelihood ratio test**: the same model with all distractors uncoded (a special case: the
  groups of a distractor are merged) against the coded model, by CDM's ``anova()``, with the
  AIC and BIC of both.

Run with ``uv run python benchmarks/compare_mc_classification.py``; ``--write-reference`` saves
the R results for ``tests/test_mc_classification.py``, which then runs without R. The data are
those of ``tests/reference/mcdina.json``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compare_mcdina import EXACT_CASES, build_cases, case_data, our_fit, q_frame

from flexpydcm import EM, FitResult, Model, compare_fits, fit, lr_test

R_SCRIPT = r"""
suppressMessages({library(CDM); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
estimates <- CDM:::cdm_est_calc_accuracy_version2
statements <- as.list(body(estimates))
simulates <- grepl("sizes|theta_index|sim_model|class[12]", sapply(statements, function(s)
  paste(deparse(s), collapse = " ")))
stopifnot(sum(simulates) == 8)
body(estimates) <- as.call(statements[!simulates])
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
out <- list()
for (case in cases) {
  X <- do.call(rbind, lapply(case$responses, function(row)
    sapply(row, function(x) if (is.null(x)) NA else x)))
  colnames(X) <- paste0("I", seq_len(ncol(X)))
  run <- function(q) {
    q <- do.call(rbind, lapply(q, unlist))
    colnames(q) <- c("item", "categ", paste0("A", seq_len(ncol(q) - 2)))
    mcdina(X, as.data.frame(q), reduced.skillspace = FALSE, conv.crit = 1e-10,
           dev.crit = 1e-10, maxit = 20000, progress = FALSE)
  }
  full <- run(case$q)
  restricted <- run(case$q_uncoded)
  s <- estimates(full)
  test <- anova(restricted, full)
  row <- which(!is.na(test$Chisq))
  out[[case$name]] <- list(
    statistic = rownames(s), pa = s$Pa_est, pc = s$Pc_est,
    x2 = test$Chisq[row], df = test$df[row], p = test$p[row],
    loglik = c(restricted$loglike, full$loglike), n_params = c(restricted$ic$np, full$ic$np),
    aic = c(restricted$AIC, full$AIC), bic = c(restricted$BIC, full$BIC))
}
write(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(dir, "out.json"))
write(as.character(packageVersion("CDM")), file.path(dir, "version.txt"))
"""

REFERENCE = Path(__file__).parents[1] / "tests" / "reference"
REFERENCE_PATH = REFERENCE / "mc_classification.json"


def load_cases() -> dict[str, dict[str, Any]]:
    """Q-matrix rows and responses of the cases, from the reference file of the MC-DINA fits."""
    cases = build_cases(json.loads((REFERENCE / "mcdina.json").read_text())["data"])
    return {name: cases[name] for name in EXACT_CASES}


def uncoded_rows(rows: list[list[int]]) -> list[list[int]]:
    """Q-matrix rows with the first option of the largest q-vector coded only (the key)."""
    keys: dict[int, tuple[int, int]] = {}
    for item, option, *vector in rows:
        if item not in keys or sum(vector) > keys[item][1]:
            keys[item] = (option, sum(vector))
    return [
        [item, option, *(vector if keys[item][0] == option else [0] * len(vector))]
        for item, option, *vector in rows
    ]


@cache
def uncoded_fit(name: str) -> FitResult:
    """flexpydcm's fit of a case with uncoded distractors.

    With the default start the ``simulated`` case stops at a local maximum 141 below CDM's.
    """
    case = load_cases()[name]
    _, responses = case_data(case)
    return fit(
        Model.mc_dina(q_matrix=q_frame(uncoded_rows(case["q"]))),
        responses,
        method=EM(tol=1e-10, max_iter=20000, probability_bound=1e-10, n_starts=5),
        se=None,
    )


def classification_differences(name: str, r: dict[str, Any]) -> tuple[float, float]:
    """Largest differences from CDM's ``Pa_est`` and ``Pc_est`` (MAP and MLE)."""
    case = load_cases()[name]
    _, responses = case_data(case)
    accuracy = consistency = 0.0
    for method in ("MAP", "MLE"):
        table = our_fit(name, case).classification_accuracy(responses, method=method)
        rows = [i for i, label in enumerate(r["statistic"]) if label.startswith(method)]
        ours = np.vstack(
            [
                table.patterns[["accuracy", "consistency"]].to_numpy(),
                table.attributes[["accuracy", "consistency"]].to_numpy(),
            ]
        )
        accuracy = max(accuracy, np.abs(ours[:, 0] - np.array(r["pa"])[rows]).max())
        consistency = max(consistency, np.abs(ours[:, 1] - np.array(r["pc"])[rows]).max())
    return float(accuracy), float(consistency)


def comparison_differences(name: str, r: dict[str, Any]) -> dict[str, float]:
    """Largest differences from CDM's ``anova()``, log-likelihoods, AIC and BIC."""
    restricted, full = uncoded_fit(name), our_fit(name, load_cases()[name])
    table, test = compare_fits(restricted, full), lr_test(restricted, full)
    return {
        "x2": max(abs(t["x2"].iloc[1] - r["x2"]) for t in (table, test)),
        "p": max(abs(t["p"].iloc[1] - r["p"]) for t in (table, test)),
        "df": max(abs(t["df"].iloc[1] - r["df"]) for t in (table, test)),
        **{
            column: float(np.abs(table[column].to_numpy() - np.array(r[column])).max())
            for column in ("n_params", "loglik", "aic", "bic")
        },
    }


def main(*, write_reference: bool = False) -> None:
    """Run CDM and print the largest differences from flexpydcm."""
    cases = load_cases()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        payload = [
            {"name": name, **case, "q_uncoded": uncoded_rows(case["q"])}
            for name, case in cases.items()
        ]
        (tmp / "cases.json").write_text(json.dumps(payload))
        (tmp / "fit.R").write_text(R_SCRIPT)
        run = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True
        )
        if run.returncode:
            raise RuntimeError(run.stderr[-2000:])
        reference = json.loads((tmp / "out.json").read_text())
        version = f"CDM {(tmp / 'version.txt').read_text().strip()}"
    print(version)
    for name, r in reference.items():
        accuracy, consistency = classification_differences(name, r)
        print(f"{name}: accuracy {accuracy:.1e}, consistency {consistency:.1e}")
        print(f"  x2 = {r['x2']:.3f}, df = {r['df']}, p = {r['p']:.3g}; differences:")
        print("  " + ", ".join(f"{k} {v:.1e}" for k, v in comparison_differences(name, r).items()))
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps({"versions": version, "results": reference}) + "\n")
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

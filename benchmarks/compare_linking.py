"""Compare the estimation of forms with common items with R CDM and GDINA.

Two forms with 5 common and 5 new items each are answered by two populations with different
distributions of the attributes. Compared are

- both forms together: a two-group model in which the items of the other form are missing, against
  CDM's ``gdina(group =)`` and GDINA's ``GDINA(group =)``;
- the second form with the common items fixed at the estimates of the first form
  (``fix_common_items()``), against CDM's ``gdina(delta.fixed =)``.

Run with ``uv run python benchmarks/compare_linking.py``; ``--write-reference`` saves the results
for ``tests/test_linking.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import (  # noqa: E402
    DINA,
    EM,
    GDINA,
    FitResult,
    Model,
    Saturated,
    fit,
    fix_common_items,
    simulate,
)

R_SCRIPT = r"""
suppressMessages({library(CDM); library(GDINA); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv")))
Q <- as.matrix(read.csv(file.path(dir, "q.csv")))
g <- scan(file.path(dir, "g.csv"), quiet = TRUE)
bank <- fromJSON(file.path(dir, "bank.json"), simplifyVector = FALSE)
summarize <- function(f, n) {
  irf <- IRT.irfprob(f)
  prob <- attr(irf, "prob.theta")
  list(loglik = unbox(as.numeric(logLik(f))), n_params = unbox(f$Npars),
       patterns = attr(irf, "theta"), item_class_probs = irf[, 2, ],
       class_probs = if (n > 1) t(prob) else matrix(prob, 1))
}
out <- list()
for (model in c("DINA", "GDINA")) {
  settings <- list(rule = model, conv.crit = 1e-10, dev.crit = 1e-10, maxit = 20000,
                   progress = FALSE)
  out[[paste(model, "together cdm")]] <- summarize(
    do.call(gdina, c(list(X, Q, group = g), settings)), 2)
  h <- GDINA(X, Q, group = g, model = model, verbose = 0,
             control = list(conv.crit = 1e-10, maxitr = 20000))
  out[[paste(model, "together gdina")]] <- list(
    loglik = unbox(as.numeric(logLik(h))), n_params = unbox(npar(h)$`No. of parameters`),
    patterns = extract(h, "attributepattern"), item_class_probs = extract(h, "LCprob.parm"),
    class_probs = extract(h, "posterior.prob"))
  second <- c(1:5, 11:15)
  fixed <- lapply(1:10, function(j) if (j <= 5) unlist(bank[[model]][[j]]) else NA)
  out[[paste(model, "fixed cdm")]] <- summarize(
    do.call(gdina, c(list(X[g == 2, second], Q[second, ], delta.fixed = fixed), settings)), 1)
}
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("CDM")), as.character(packageVersion("GDINA")), "\n")
"""

COMMON = [f"c{j + 1}" for j in range(5)]
FORMS = {"a": [*COMMON, *(f"a{j + 1}" for j in range(5))]}
FORMS["b"] = [*COMMON, *(f"b{j + 1}" for j in range(5))]
REQUIRED = [[1, 0], [0, 1], [1, 1], [1, 0], [0, 1]]
Q_MATRIX = pd.DataFrame(REQUIRED * 3, index=[*FORMS["a"], *FORMS["b"][5:]], columns=["A1", "A2"])
ITEM_MODELS = {"DINA": DINA(), "GDINA": GDINA()}
CLASS_PROBS = {"a": [0.4, 0.2, 0.2, 0.2], "b": [0.1, 0.2, 0.2, 0.5]}
METHOD = EM(tol=1e-11, max_iter=50000)
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "linking.json"


def simulate_forms(n_per_form: int = 600) -> tuple[pd.DataFrame, np.ndarray]:
    """Responses to both forms, NaN for the items of the other form, and the forms."""
    parts = [
        simulate(
            Model.uniform(GDINA(), q_matrix=Q_MATRIX.loc[items]),
            n_per_form,
            class_probs=CLASS_PROBS[form],
            seed=40 + g,
        ).responses
        for g, (form, items) in enumerate(FORMS.items())
    ]
    data = pd.concat(parts, ignore_index=True)[list(Q_MATRIX.index)]
    return data, np.repeat(list(FORMS), n_per_form)


def fit_form(model: str, form: str, data: pd.DataFrame, labels: np.ndarray) -> FitResult:
    """Fit one form by itself."""
    items = FORMS[form]
    spec = Model.uniform(ITEM_MODELS[model], q_matrix=Q_MATRIX.loc[items])
    return fit(spec, data.loc[labels == form, items], method=METHOD, se=None)


def fit_together(model: str, data: pd.DataFrame, labels: np.ndarray) -> FitResult:
    """Fit both forms with one group per form and shared items."""
    spec = Model.uniform(ITEM_MODELS[model], q_matrix=Q_MATRIX)
    spec = spec.with_groups(a=Saturated(), b=Saturated())
    return fit(spec, data, group=labels, method=METHOD, se=None)


def fit_fixed(model: str, data: pd.DataFrame, labels: np.ndarray) -> FitResult:
    """Fit the second form with the common items fixed at the estimates of the first."""
    bank = fit_form(model, "a", data, labels)
    items = FORMS["b"]
    spec = Model.uniform(ITEM_MODELS[model], q_matrix=Q_MATRIX.loc[items])
    return fit(fix_common_items(spec, bank), data.loc[labels == "b", items], method=METHOD, se=None)


def main(*, write_reference: bool = False) -> None:
    """Run CDM and GDINA and print the largest differences from flexpydcm."""
    data, labels = simulate_forms()
    bank = {
        model: [
            table["estimate"].tolist()
            for _, table in fit_form(model, "a", data, labels)
            .parameters.query("item in @COMMON")
            .groupby("item", sort=False)
        ]
        for model in ITEM_MODELS
    }
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        data.to_csv(tmp / "x.csv", index=False, na_rep="NA")
        Q_MATRIX.to_csv(tmp / "q.csv", index=False)
        np.savetxt(tmp / "g.csv", np.where(labels == "a", 1, 2), fmt="%d")
        (tmp / "bank.json").write_text(json.dumps(bank))
        (tmp / "fit.R").write_text(R_SCRIPT)
        run = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=False
        )
        if run.returncode:
            raise RuntimeError(run.stderr)
        versions = run.stdout.strip().splitlines()[-1].split()
        r_out = json.loads((tmp / "out.json").read_text())

    saved: dict[str, object] = {
        "cdm_version": versions[0],
        "gdina_version": versions[1],
        "responses": data.astype(object).where(data.notna(), None).to_numpy().tolist(),
        "groups": labels.tolist(),
    }
    print(f"CDM {versions[0]}, GDINA {versions[1]}, N={len(data)}")
    for model in ITEM_MODELS:
        for case in ("together cdm", "together gdina", "fixed cdm"):
            r = r_out[f"{model} {case}"]
            ours = (fit_fixed if case == "fixed cdm" else fit_together)(model, data, labels)
            patterns = np.asarray(r["patterns"])
            order = [
                int(np.flatnonzero((patterns == row).all(axis=1))[0])
                for row in ours._design.patterns
            ]
            item_class_probs = np.asarray(r["item_class_probs"])[:, order]
            class_probs = np.atleast_2d(r["class_probs"])[:, order]
            print(
                f"{model} {case}: loglik {ours.loglik - r['loglik']:+.1e}, "
                f"n_params {ours.n_params} vs {r['n_params']}, max |item prob diff| "
                f"{np.abs(ours.item_class_probs - item_class_probs).max():.1e}, "
                f"max |class prob diff| {np.abs(ours.class_probs - class_probs).max():.1e}"
            )
            saved[f"{model} {case}"] = {
                "loglik": r["loglik"],
                "n_params": r["n_params"],
                "item_class_probs": item_class_probs.tolist(),
                "class_probs": class_probs.tolist(),
            }
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

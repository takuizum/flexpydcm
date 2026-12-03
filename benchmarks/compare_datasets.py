"""Compare flexpydcm with R GDINA and CDM on the bundled real data sets.

The ECPE data (2922 persons, 28 items, 3 attributes) are fitted with every item model and the
fraction subtraction data (536 persons, 20 items, 8 attributes) with the DINA model,
all with the saturated attribute distribution, by GDINA ``GDINA()`` and CDM ``gdina()``. The
log-likelihood, the number of parameters, the success probability of every item and class, the
class proportions and the attribute mastery probabilities of every person are compared.

Run with ``uv run python benchmarks/compare_datasets.py``; ``--write-reference`` saves the R
results for ``tests/test_datasets.py``, which then runs without R.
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

jax.config.update("jax_enable_x64", True)

from flexpydcm import (  # noqa: E402
    ACDM,
    DINA,
    DINO,
    EM,
    GDINA,
    LLM,
    RRUM,
    FitResult,
    ItemModel,
    Model,
    fit,
)
from flexpydcm._design import attribute_patterns  # noqa: E402
from flexpydcm.datasets import Dataset, load_ecpe, load_fraction_subtraction  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(GDINA); library(CDM); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "cases.json"))
out <- list()
for (i in seq_len(nrow(cases))) {
  name <- cases$name[i]; model <- cases$model[i]; data <- cases$data[i]
  X <- as.matrix(read.csv(file.path(dir, paste0(data, "_x.csv")), header = FALSE))
  Q <- as.matrix(read.csv(file.path(dir, paste0(data, "_q.csv")), header = FALSE))
  f <- GDINA(X, Q, model = model, verbose = 0,
             control = list(conv.crit = 1e-10, maxitr = 20000))
  rule <- c(DINA = "DINA", DINO = "DINO", ACDM = "ACDM", GDINA = "GDINA", RRUM = "RRUM",
            LLM = "ACDM")[[model]]
  link <- if (model == "LLM") "logit" else "identity"
  g <- CDM::gdina(X, Q, rule = rule, linkfct = link, conv.crit = 1e-10, dev.crit = 1e-10,
                  maxit = 20000, reduced.skillspace = FALSE, progress = FALSE)
  out[[name]] <- list(
    gdina_loglik = as.numeric(logLik(f)), gdina_npar = extract(f, "npar"),
    gdina_iterations = extract(f, "nitr"),
    cdm_loglik = g$loglike, cdm_npar = g$Npars,
    patterns = extract(f, "attributepattern"),
    item_class_probs = extract(f, "LCprob.parm"),
    class_probs = c(extract(f, "posterior.prob")),
    mastery = unname(as.matrix(personparm(f, what = "mp", digits = 15))))
}
write(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), as.character(packageVersion("CDM")), "\n")
"""

ITEM_MODELS: dict[str, ItemModel] = {
    "DINA": DINA(),
    "DINO": DINO(),
    "ACDM": ACDM(),
    "LLM": LLM(),
    "RRUM": RRUM(),
    "GDINA": GDINA(),
}
CASES = [("ecpe", model) for model in ITEM_MODELS] + [("fraction_subtraction", "DINA")]
LOADERS = {"ecpe": load_ecpe, "fraction_subtraction": load_fraction_subtraction}
SAVED_KEYS = (
    "gdina_loglik",
    "gdina_npar",
    "cdm_loglik",
    "cdm_npar",
    "patterns",
    "item_class_probs",
    "class_probs",
)
N_SAVED_PERSONS = 100  # mastery probabilities are saved for the first persons only
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "datasets.json"


def case_name(data: str, model: str) -> str:
    """Key of a case in the reference file."""
    return f"{data}/{model}"


@cache
def our_fit(data: str, model: str) -> FitResult:
    """flexpydcm's fit of one case, without standard errors."""
    dataset: Dataset = LOADERS[data]()
    spec = Model.uniform(ITEM_MODELS[model], q_matrix=dataset.q_matrix)
    return fit(spec, dataset.responses, method=EM(tol=1e-10, max_iter=20000), se=None)


def differences(data: str, model: str, r: dict[str, Any]) -> dict[str, float]:
    """Largest absolute differences between flexpydcm and GDINA for one case."""
    result = our_fit(data, model)
    n_attributes = LOADERS[data]().q_matrix.shape[1]
    r_patterns = np.asarray(r["patterns"])
    order = [
        int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
        for row in attribute_patterns(n_attributes)
    ]
    r_mastery = np.asarray(r["mastery"])  # the reference keeps the first persons only
    mastery = result.score(LOADERS[data]().responses).to_numpy()[: len(r_mastery)]
    return {
        "loglik_gdina": abs(result.loglik - r["gdina_loglik"]),
        "loglik_cdm": result.loglik - r["cdm_loglik"],
        "item_class_probs": float(
            np.abs(result.item_class_probs - np.asarray(r["item_class_probs"])[:, order]).max()
        ),
        "class_probs": float(
            np.abs(result.class_probs - np.asarray(r["class_probs"])[order]).max()
        ),
        "mastery": float(np.abs(mastery - r_mastery).max()),
    }


def run_r() -> tuple[str, dict[str, Any]]:
    """Fit every case in R; return the package versions and the results."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        for data, loader in LOADERS.items():
            dataset = loader()
            np.savetxt(tmp / f"{data}_x.csv", dataset.responses.to_numpy(), fmt="%d", delimiter=",")
            np.savetxt(tmp / f"{data}_q.csv", dataset.q_matrix.to_numpy(), fmt="%d", delimiter=",")
        cases = [{"name": case_name(d, m), "data": d, "model": m} for d, m in CASES]
        (tmp / "cases.json").write_text(json.dumps(cases))
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        ).stdout.split()
        return f"GDINA {version[-2]}, CDM {version[-1]}", json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Fit every case with flexpydcm and R and print the largest differences."""
    versions, reference = run_r()
    print(versions)
    print(
        f"{'case':26s} {'loglik':>12s} {'npar':>10s}  {'|dLL| GDINA':>9s}  "
        f"{'dLL CDM':>9s}  {'items':>7s}  {'classes':>7s}  {'mastery':>7s}"
    )
    for data, model in CASES:
        r = reference[case_name(data, model)]
        result = our_fit(data, model)
        diff = differences(data, model, r)
        npar = f"{result.n_params}/{r['gdina_npar']}/{r['cdm_npar']}"
        print(
            f"{case_name(data, model):26s} {result.loglik:12.4f} {npar:>10s}  "
            f"{diff['loglik_gdina']:9.1e}  {diff['loglik_cdm']:+9.1e}  "
            f"{diff['item_class_probs']:7.1e}  {diff['class_probs']:7.1e}  {diff['mastery']:7.1e}"
        )
    if write_reference:
        saved = {
            "versions": versions,
            "cases": {
                name: {
                    **{key: r[key] for key in SAVED_KEYS},
                    "mastery": r["mastery"][:N_SAVED_PERSONS],
                }
                for name, r in reference.items()
            },
        }
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

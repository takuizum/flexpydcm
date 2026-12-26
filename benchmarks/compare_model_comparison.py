"""Compare ``compare_fits()`` with R GDINA's ``anova()`` and R CDM's ``IRT.compareModels()``.

DINA, DINO, ACDM and G-DINA (saturated latent distribution) are fitted to the bundled ECPE data
by flexpydcm and both R packages. GDINA's criteria are read with ``extract()`` because the table
of ``anova()`` is rounded to two decimals; its likelihood ratio tests are against G-DINA, the
model with the most parameters. CDM tests all pairs and has no SABIC.

Run with ``uv run python benchmarks/compare_model_comparison.py``; ``--write-reference`` saves
the R results for ``tests/test_compare.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from flexpydcm import ACDM, DINA, DINO, EM, GDINA, Model, compare_fits, fit  # noqa: E402
from flexpydcm.datasets import load_ecpe  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(GDINA); library(CDM); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv")))
Q <- as.matrix(read.csv(file.path(dir, "q.csv")))
fit_gdina <- function(model) GDINA::GDINA(X, Q, model = model, verbose = 0,
  control = list(conv.crit = 1e-8, maxitr = 10000))
DINA <- fit_gdina("DINA"); DINO <- fit_gdina("DINO")
ACDM <- fit_gdina("ACDM"); GDINA <- fit_gdina("GDINA")
a <- anova(DINA, DINO, ACDM, GDINA)
fits <- list(DINA = DINA, DINO = DINO, ACDM = ACDM, GDINA = GDINA)
criteria <- lapply(fits, function(f) list(
  n_params = extract(f, "npar"), loglik = c(logLik(f)), deviance = deviance(f), aic = AIC(f),
  bic = BIC(f), caic = extract(f, "CAIC"), sabic = extract(f, "SABIC")))
fit_cdm <- function(rule) CDM::gdina(X, Q, rule = rule, conv.crit = 1e-8, dev.crit = 1e-8,
  maxit = 10000, progress = FALSE)
DINA <- fit_cdm("DINA"); DINO <- fit_cdm("DINO")
ACDM <- fit_cdm("ACDM"); GDINA <- fit_cdm("GDINA")
b <- IRT.compareModels(DINA, DINO, ACDM, GDINA)
out <- list(
  versions = list(GDINA = as.character(packageVersion("GDINA")),
                  CDM = as.character(packageVersion("CDM"))),
  gdina = list(criteria = criteria, anova_lr = cbind(model = rownames(a$LR), a$LR)),
  cdm = list(criteria = b$IC, lr = b$LRtest))
write(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(dir, "out.json"))
"""

ITEM_MODELS = {"DINA": DINA(), "DINO": DINO(), "ACDM": ACDM(), "GDINA": GDINA()}
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "compare_fits.json"


def main(*, write_reference: bool = False) -> None:
    """Fit the models with flexpydcm and R and print the comparison tables."""
    ecpe = load_ecpe()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        ecpe.responses.to_csv(tmp / "x.csv", index=False)
        ecpe.q_matrix.to_csv(tmp / "q.csv", index=False)
        (tmp / "fit.R").write_text(R_SCRIPT)
        subprocess.run(["Rscript", str(tmp / "fit.R"), str(tmp)], check=True)
        reference = json.loads((tmp / "out.json").read_text())
    fits = [
        fit(
            Model.uniform(item_model, q_matrix=ecpe.q_matrix),
            ecpe.responses,
            method=EM(tol=1e-9),
            se=None,
        )
        for item_model in ITEM_MODELS.values()
    ]
    print(compare_fits(*fits, names=list(ITEM_MODELS)).to_string())
    print(json.dumps(reference, indent=1))
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps(reference, indent=1) + "\n")
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

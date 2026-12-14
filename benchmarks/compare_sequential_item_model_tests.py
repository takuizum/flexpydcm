"""Compare the item-level tests of reduced models for sequential models with R GDINA.

The data are GDINA's ``sim21seqDINA`` (see ``compare_sequential.py``), fitted with the
sequential G-DINA model, complete and with 5% of the responses set missing. 13 of the 40 steps
require two or three attributes and are tested against DINA, DINO, ACDM, LLM and RRUM.

- Wald: GDINA's ``modelcomp(fit, method = "Wald", Wald.args = list(SE.type = 3))`` (outer
  product of gradients) against flexpydcm's statistics evaluated at GDINA's estimates (its
  processing functions ``LCpf.parm`` and class proportions), and against flexpydcm's own fit.
- Likelihood ratio (complete data): every step is refitted with the reduced model by
  ``GDINA(model = ..., sequential = TRUE)`` with a tight convergence criterion
  (``modelcomp(method = "LR")`` stops refitting at GDINA's default criterion), and the
  deviance differences are compared with flexpydcm's refits.

Run with ``uv run python benchmarks/compare_sequential_item_model_tests.py``;
``--write-reference`` saves the R results for ``tests/test_sequential_item_model_tests.py``,
which then runs without R (the data are in ``tests/reference/sequential.json``).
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
import pandas as pd

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).parent))
from compare_sequential import load, missing_mask  # noqa: E402

from flexpydcm import ACDM, DINA, DINO, EM, GDINA, LLM, RRUM, FitResult, Model, fit  # noqa: E402
from flexpydcm._data import prepare_responses  # noqa: E402
from flexpydcm._design import attribute_patterns, compile_design  # noqa: E402
from flexpydcm._params import FreeParameterization  # noqa: E402
from flexpydcm._problem import build_problem  # noqa: E402
from flexpydcm._wald import item_wald_tests  # noqa: E402
from flexpydcm.fit import covariance  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(GDINA); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
data <- sim21seqDINA
Q <- data$simQ
control <- list(conv.crit = 1e-10, maxitr = 20000)
models <- c("DINA", "DINO", "ACDM", "LLM", "RRUM")
rows <- which(rowSums(Q[, -(1:2)]) > 1)
out <- list()
for (name in c("complete", "missing")) {
  X <- data$simdat
  if (name == "missing") {
    M <- as.matrix(read.csv(file.path(dir, "missing.csv"), header = FALSE))
    X[M == 1] <- NA
  }
  f <- GDINA(X, Q, model = "GDINA", sequential = TRUE, verbose = 0, control = control)
  wald <- modelcomp(f, method = "Wald", Wald.args = list(SE.type = 3))
  result <- list(
    patterns = extract(f, "attributepattern"),
    step_probs = unname(extract(f, "LCpf.parm")),
    class_probs = c(extract(f, "posterior.prob")),
    deviance = unbox(deviance(f)), rows = rows - 1, models = models,
    wald_x2 = unname(wald$stats), wald_df = unname(wald$df),
    wald_p = unname(wald$pvalues), wald_adj_p = unname(wald$adj.pvalues))
  if (name == "complete") {
    deviance_reduced <- matrix(NA, length(rows), length(models))
    npar_reduced <- matrix(NA, length(rows), length(models))
    for (i in seq_along(rows)) {
      for (m in seq_along(models)) {
        model <- rep("GDINA", nrow(Q))
        model[rows[i]] <- models[m]
        g <- GDINA(X, Q, model = model, sequential = TRUE, verbose = 0, control = control)
        deviance_reduced[i, m] <- deviance(g)
        npar_reduced[i, m] <- extract(g, "npar")
      }
    }
    result$deviance_reduced <- deviance_reduced
    result$lr_df <- extract(f, "npar") - npar_reduced
  }
  out[[name]] <- result
}
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

MODELS = [DINA(), DINO(), ACDM(), LLM(), RRUM()]
CASES = ("complete", "missing")
DATA_PATH = Path(__file__).parents[1] / "tests" / "reference" / "sequential.json"
REFERENCE_PATH = DATA_PATH.with_name("sequential_item_model_tests.json")


def case_data(name: str) -> tuple[Model, pd.DataFrame]:
    """The sequential G-DINA model and the responses of a case."""
    responses, q_matrix = load(json.loads(DATA_PATH.read_text())["data"])
    if name == "missing":
        responses = responses.mask(missing_mask(responses.shape))
    return Model.sequential(GDINA(), q_matrix=q_matrix), responses


def wald_at(name: str, r: dict[str, Any]) -> np.ndarray:
    """flexpydcm's Wald tests (steps x models x [x2, df, p]) at GDINA's estimates."""
    spec, responses = case_data(name)
    design = compile_design(spec)
    problem = build_problem(design, *prepare_responses(spec, responses)[:2])
    r_patterns = np.asarray(r["patterns"])
    order = [
        int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
        for row in attribute_patterns(spec.n_attributes)
    ]
    parameterization, theta = FreeParameterization.from_probabilities(
        design, np.asarray(r["step_probs"])[:, order], np.asarray(r["class_probs"])[order]
    )
    vcov = covariance(parameterization, problem, theta, "opg")
    delta = np.asarray(parameterization.unpack(jnp.asarray(theta), problem)[0])
    item_index, param_index = parameterization.free
    out = []
    for j in r["rows"]:
        position = np.flatnonzero(item_index == j)
        out.append(
            item_wald_tests(
                design, int(j), delta[j, param_index[position]], vcov[np.ix_(position, position)],
                MODELS,
            )
        )  # fmt: skip
    return np.array(out)


_fits: dict[str, FitResult] = {}


def our_fit(name: str) -> FitResult:
    """flexpydcm's fit of a case, with the outer-product-of-gradients covariance."""
    if name not in _fits:
        spec, responses = case_data(name)
        _fits[name] = fit(spec, responses, method=EM(tol=1e-10, max_iter=20000), se="opg")
    return _fits[name]


def run_r() -> tuple[str, dict[str, Any]]:
    """Run GDINA on both cases; return its version and the results."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(
            tmp / "missing.csv", missing_mask((2000, 21)).astype(int), fmt="%d", delimiter=","
        )
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        ).stdout.split()[-1]
        return f"GDINA {version}", json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Run GDINA and print the largest differences from flexpydcm."""
    version, reference = run_r()
    print(version)
    for name in CASES:
        r = reference[name]
        wald_x2 = np.asarray(r["wald_x2"])
        at = wald_at(name, r)
        result = our_fit(name)
        table = result.item_model_tests(models=MODELS)
        own = table["x2"].to_numpy().reshape(wald_x2.shape)
        print(
            f"{name}: Wald at GDINA's estimates: max relative difference "
            f"{np.abs(at[..., 0] / wald_x2 - 1).max():.1e}, "
            f"df equal: {np.array_equal(at[..., 1], np.asarray(r['wald_df']))}; "
            f"own fit: {np.abs(own / wald_x2 - 1).max():.1e}, adjusted p: "
            f"{np.abs(table['adj_p'].to_numpy() - np.ravel(r['wald_adj_p'])).max():.1e}"
        )
        if "deviance_reduced" in r:
            _, responses = case_data(name)
            lr = result.item_model_tests(responses, test="lr", models=MODELS)
            r_lr = np.asarray(r["deviance_reduced"]) - r["deviance"]
            print(
                f"{name}: LR: deviance of the full model differs by "
                f"{abs(result.deviance - r['deviance']):.1e}, max |LR difference| "
                f"{np.abs(lr['x2'].to_numpy().reshape(r_lr.shape) - r_lr).max():.1e}, df equal: "
                f"{np.array_equal(lr['df'].to_numpy().reshape(r_lr.shape), r['lr_df'])}"
            )
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps({"versions": version, "cases": reference}))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

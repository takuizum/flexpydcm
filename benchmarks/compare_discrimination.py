"""Compare the discrimination indices with R GDINA and CDM.

At each package's estimates (item-by-class probabilities and class proportions), flexpydcm's
GDI and P(1) - P(0) are compared with GDINA's ``extract(fit, "discrim")``, and the CDI of the
items, of every attribute and of the test with CDM's ``cdi.kli()``, for the DINA model, the
G-DINA model and the G-DINA model with an attribute hierarchy (CDM only).

Run with ``uv run python benchmarks/compare_discrimination.py``; ``--write-reference`` saves
the results for ``tests/test_discrimination.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import GDINA, Model, simulate  # noqa: E402
from flexpydcm._discrimination import (  # noqa: E402
    attribute_kl_discrimination,
    gdina_discrimination,
    kl_discrimination,
    probability_difference,
)

R_SCRIPT = r"""
suppressMessages({library(CDM); library(GDINA); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
patterns <- as.matrix(expand.grid(0:1, 0:1, 0:1))
out <- list()
for (case in c("dina", "gdina", "gdina_hierarchy")) {
  rule <- if (case == "dina") "DINA" else "GDINA"
  # A1 is a prerequisite of A2
  classes <- if (case == "gdina_hierarchy") patterns[patterns[, 2] <= patterns[, 1], ] else patterns
  f <- gdina(X, Q, rule = rule, skillclasses = classes, progress = FALSE, conv.crit = 1e-8,
             dev.crit = 1e-8, maxit = 5000)
  k <- cdi.kli(f)
  out[[case]]$cdm <- list(patterns = k$skillclasses, item_class_probs = f$pjk[, 2, ],
                          cdi = unname(k$glob_item_disc), cdi_attribute = unname(k$attr_item_disc),
                          test = k$test_disc, test_attribute = unname(k$attr_disc))
  if (case != "gdina_hierarchy") {
    g <- GDINA(X, Q, model = rule, verbose = 0, control = list(conv.crit = 1e-8, maxitr = 5000))
    d <- extract(g, "discrim")
    out[[case]]$gdina <- list(patterns = extract(g, "attributepattern"),
                              item_class_probs = extract(g, "LCprob.parm"),
                              class_probs = c(extract(g, "posterior.prob")),
                              difference = d[, 1], gdi = d[, 2])
  }
}
out$cdm_version <- as.character(packageVersion("CDM"))
out$gdina_version <- as.character(packageVersion("GDINA"))
write(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE), file.path(dir, "out.json"))
"""

Q_MATRIX = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 2 + [[1, 1, 1]] * 2
)
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "discrimination.json"


def differences(case: dict[str, dict[str, object]]) -> dict[str, float]:
    """Largest absolute difference (relative for the CDI) from every value R reports."""
    cdm = {name: np.asarray(values, dtype=float) for name, values in case["cdm"].items()}
    probs, patterns = cdm["item_class_probs"], cdm["patterns"]
    cdi = kl_discrimination(probs, patterns)
    by_attribute = attribute_kl_discrimination(probs, patterns)
    result = {
        "cdi": np.abs(cdi / cdm["cdi"] - 1).max(),
        "cdi_attribute": np.abs(by_attribute - cdm["cdi_attribute"]).max(),
        "test": abs(cdi.sum() / cdm["test"] - 1),
        "test_attribute": np.abs(by_attribute.sum(axis=0) / cdm["test_attribute"] - 1).max(),
    }
    if "gdina" in case:
        gdina = {name: np.asarray(values, dtype=float) for name, values in case["gdina"].items()}
        probs = gdina["item_class_probs"]
        gdi = gdina_discrimination(probs, gdina["class_probs"])
        difference = probability_difference(probs, gdina["patterns"])
        result["gdi"] = np.abs(gdi - gdina["gdi"]).max()
        result["difference"] = np.abs(difference - gdina["difference"]).max()
    return {name: float(value) for name, value in result.items()}


def main(n_persons: int = 1000, *, write_reference: bool = False) -> None:
    """Run GDINA and CDM and print the largest differences from flexpydcm."""
    responses = simulate(
        Model.uniform(GDINA(), q_matrix=Q_MATRIX), n_persons, guessing=0.2, slip=0.15, seed=7
    ).responses.to_numpy()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", responses, delimiter=",", fmt="%d")
        np.savetxt(tmp / "q.csv", Q_MATRIX, delimiter=",", fmt="%d")
        (tmp / "fit.R").write_text(R_SCRIPT)
        subprocess.run(["Rscript", str(tmp / "fit.R"), str(tmp)], check=True, capture_output=True)
        out = json.loads((tmp / "out.json").read_text())
    print(f"CDM {out['cdm_version']}, GDINA {out['gdina_version']}, N={n_persons}")
    for name in ("dina", "gdina", "gdina_hierarchy"):
        text = ", ".join(f"{key} {value:.1e}" for key, value in differences(out[name]).items())
        print(f"{name}: max |difference| {text}")
    if write_reference:
        saved = {"q_matrix": Q_MATRIX.tolist(), "responses": responses.astype(int).tolist(), **out}
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

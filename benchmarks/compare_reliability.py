"""Compare the attribute reliability with the functions of the R package measr.

measr (Thompson; https://github.com/r-dcm/measr) fits models with Stan, which is not needed
here: only its R functions that compute the reliability from posterior probabilities are used.
The script downloads two source files of measr 2.1.0 (GPL-3), checks their SHA-256 and
evaluates in R, at the posterior probabilities of flexpydcm's DINA and G-DINA fits,

- ``create_reli_list()`` and ``reli_table_stats()``: the 2 x 2 tables and the measures of
  Johnson & Sinharay (2018), with an attribute classified by its posterior probability;
- the function inside ``reliability()`` that returns ``rho_tb``, the reliability of Templin &
  Bradshaw (2013).

measr finds the tetrachoric correlations with ``optimize()`` at its default tolerance (1e-4) and
squares that of the accuracy.

Run with ``uv run python benchmarks/compare_reliability.py`` (needs R with tibble and
jsonlite); ``--write-reference`` saves the results for ``tests/test_reliability.py``, which then
runs without R.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, EM, GDINA, Model, fit, simulate  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402
from flexpydcm._reliability import attribute_reliability  # noqa: E402

MEASR = "https://raw.githubusercontent.com/r-dcm/measr/v2.1.0/R/"
SOURCES = {
    "utils-reliability.R": "4b7f3abe0c48a628d5278b97762195471d5e1cf0ca16c92034bc303bf860b6a4",
    "zzz-methods-reliability.R": "4b39de1d7567ad7dc1cf13dd76ac9fdb983f6b53723005da9b79d49defd78c73",
}

R_SCRIPT = r"""
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
source(file.path(dir, "utils-reliability.R"))
# The function `tmp_fun` defined inside reliability()
find_function <- function(e) {
  if (is.call(e) && identical(e[[1]], as.name("<-")) && identical(e[[2]], as.name("tmp_fun"))) {
    return(e[[3]])
  }
  if (is.recursive(e)) for (part in as.list(e)) {
    if (missing(part) || is.null(part)) next
    found <- find_function(part)
    if (!is.null(found)) return(found)
  }
  NULL
}
definition <- NULL
for (e in as.list(parse(file.path(dir, "zzz-methods-reliability.R")))) {
  definition <- find_function(e)
  if (!is.null(definition)) break
}
tmp_fun <- eval(definition)
input <- fromJSON(file.path(dir, "in.json"))
patterns <- input$patterns
out <- list()
for (case in names(input$cases)) {
  posterior <- input$cases[[case]]$posterior
  strc <- input$cases[[case]]$class_probs
  mastery <- posterior %*% patterns
  obj <- create_reli_list(
    n_resp = nrow(posterior), n_att = ncol(patterns), n_class = nrow(patterns),
    profile_vec = as.vector(patterns), class_att = double(length(patterns)),
    attr_probs = mastery, class_probs = posterior,
    binary_att = as.vector(ifelse(mastery >= 0.5, 1L, 0L)), prob_att = as.vector(mastery),
    prob_class = as.vector(t(posterior)), strc = strc,
    att_names = paste0("A", seq_len(ncol(patterns))))
  out[[case]] <- list(
    accuracy = as.list(reli_table_stats(obj$acc, square_tetra = TRUE)),
    consistency = as.list(reli_table_stats(obj$consist, zero_small = TRUE)),
    rho_tb = unname(apply(obj$eap, 2, tmp_fun)[4, ]))
}
write(toJSON(out, digits = NA), file.path(dir, "out.json"))
"""

Q_MATRIX = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 2 + [[1, 1, 1]] * 2
)
MODELS = {"dina": DINA(), "gdina": GDINA()}
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "reliability.json"


def differences(case: dict[str, object]) -> tuple[float, float]:
    """Largest absolute difference from measr: closed-form measures, tetrachoric correlations."""
    posterior, class_probs = np.array(case["posterior"]), np.array(case["class_probs"])
    patterns = attribute_patterns(Q_MATRIX.shape[1])
    estimated = (posterior @ patterns >= 0.5).astype(float)
    ours = attribute_reliability(posterior, estimated, class_probs, patterns)
    measr = case["measr"]
    accuracy, consistency = measr["accuracy"], measr["consistency"]
    closed = {
        "accuracy": accuracy["agreement"],
        "accuracy_kappa": accuracy["kappa"],
        "accuracy_lambda": accuracy["lambda"],
        "accuracy_youden": accuracy["youden"],
        "sensitivity": accuracy["tp"],
        "specificity": accuracy["tn"],
        "consistency": consistency["agreement"],
        "consistency_kappa": consistency["kappa"],
        "consistency_lambda": consistency["lambda"],
    }
    tetrachoric = {
        "retest_reliability": measr["rho_tb"],
        "accuracy_tetrachoric": np.sqrt(accuracy["tetra"]),
        "consistency_tetrachoric": consistency["tetra"],
    }
    first, second = (
        max(float(np.abs(ours[name] - np.array(values)).max()) for name, values in group.items())
        for group in (closed, tetrachoric)
    )
    return first, second


def main(n_persons: int = 500, *, write_reference: bool = False) -> None:
    """Evaluate measr's functions in R and print the largest differences from flexpydcm."""
    responses = simulate(
        Model.uniform(GDINA(), q_matrix=Q_MATRIX), n_persons, guessing=0.2, slip=0.15, seed=7
    ).responses
    cases = {}
    for name, item_model in MODELS.items():
        spec = Model.uniform(item_model, q_matrix=Q_MATRIX)
        result = fit(spec, responses, se=None, method=EM(tol=1e-10, max_iter=20000))
        cases[name] = {
            "posterior": result.posterior.tolist(),
            "class_probs": result.class_probs.tolist(),
        }
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        for file, digest in SOURCES.items():
            with urllib.request.urlopen(MEASR + file, timeout=60) as response:
                source = response.read()
            if hashlib.sha256(source).hexdigest() != digest:
                raise RuntimeError(f"{file} is not the file of measr 2.1.0.")
            (tmp / file).write_bytes(source)
        patterns = attribute_patterns(Q_MATRIX.shape[1]).astype(int).tolist()
        (tmp / "in.json").write_text(json.dumps({"patterns": patterns, "cases": cases}))
        (tmp / "run.R").write_text(R_SCRIPT)
        subprocess.run(["Rscript", str(tmp / "run.R"), str(tmp)], check=True)
        out = json.loads((tmp / "out.json").read_text())
    for name, case in cases.items():
        case["measr"] = out[name]
        closed, tetrachoric = differences(case)
        print(f"{name}: max |difference| {closed:.1e}, tetrachoric correlations {tetrachoric:.1e}")
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps({"measr_version": "2.1.0", **cases}))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

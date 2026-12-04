"""Compare sequential models for polytomous responses with R GDINA ``sequential = TRUE``.

The data are GDINA's ``sim21seqDINA`` (2000 persons, 21 items with responses 0, 1, 2 or 0, 1;
40 steps, 5 attributes). Cases: the sequential DINA, G-DINA and A-CDM, and the G-DINA with 5%
of the responses set missing. For every case the log-likelihood, the number of parameters, the
probability of every response category in every class (GDINA's ``LCprob.parm``), the class
proportions and the posterior mastery probabilities are compared, and for DINA and G-DINA the
outer-product-of-gradients standard errors of the item parameters (GDINA's ``vcov(fit,
SE.type = 3)``; flexpydcm's ``se="opg"``).

Run with ``uv run python benchmarks/compare_sequential.py``; ``--write-reference`` saves the
data and the R results for ``tests/test_sequential.py``, which then runs without R.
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

from flexpydcm import ACDM, DINA, EM, GDINA, FitResult, Model, fit  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(GDINA); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
data <- sim21seqDINA
write(toJSON(list(responses = unname(data$simdat), q = unname(data$simQ)), matrix = "rowmajor"),
      file.path(dir, "data.json"))
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
out <- list()
for (case in cases) {
  X <- data$simdat
  if (case$missing) {
    M <- as.matrix(read.csv(file.path(dir, "missing.csv"), header = FALSE))
    X[M == 1] <- NA
  }
  f <- GDINA(X, data$simQ, model = case$model, sequential = TRUE, verbose = 0,
             control = list(conv.crit = 1e-10, maxitr = 20000))
  result <- list(
    loglik = as.numeric(logLik(f)), npar = extract(f, "npar"), n_iter = extract(f, "nitr"),
    patterns = extract(f, "attributepattern"),
    category_probs = unname(extract(f, "LCprob.parm")),
    class_probs = c(extract(f, "posterior.prob")),
    mastery = unname(as.matrix(personparm(f, what = "mp", digits = 15))))
  if (case$se) result$se <- sqrt(diag(vcov(f, SE.type = 3)))
  out[[case$name]] <- result
}
write(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

CASES = {
    "dina": (DINA(), False, True),
    "gdina": (GDINA(), False, True),
    "acdm": (ACDM(), False, False),
    "gdina_missing": (GDINA(), True, False),
}
"""Case name: (item model, 5% missing responses, compare standard errors)."""
MISSING_SEED = 2026
N_SAVED_PERSONS = 300  # the reference keeps the mastery of the first persons only
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "sequential.json"


def load(data: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Responses and (item, step)-indexed Q-matrix from GDINA's ``sim21seqDINA``."""
    q = np.asarray(data["q"])
    q_matrix = pd.DataFrame(
        q[:, 2:],
        index=pd.MultiIndex.from_arrays(
            [[f"item{i}" for i in q[:, 0]], q[:, 1]], names=["item", "step"]
        ),
        columns=[f"A{k + 1}" for k in range(q.shape[1] - 2)],
    )
    rows = data["responses"]  # the reference stores every person as a string of digits
    responses = np.array([[int(c) for c in row] if isinstance(row, str) else row for row in rows])
    columns = [f"item{j + 1}" for j in range(responses.shape[1])]
    return pd.DataFrame(responses, columns=columns).astype(float), q_matrix


def missing_mask(shape: tuple[int, int]) -> np.ndarray:
    """Responses set missing in the ``gdina_missing`` case."""
    return np.random.default_rng(MISSING_SEED).random(shape) < 0.05


@cache
def _data_cache(text: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return load(json.loads(text))


def case_data(name: str, data: dict[str, Any]) -> tuple[Model, pd.DataFrame]:
    """Model specification and responses of a case."""
    responses, q_matrix = _data_cache(json.dumps(data))
    item_model, missing, _ = CASES[name]
    if missing:
        responses = responses.mask(missing_mask(responses.shape))
    return Model.sequential(item_model, q_matrix=q_matrix), responses


_fits: dict[str, FitResult] = {}


def our_fit(name: str, data: dict[str, Any]) -> FitResult:
    """flexpydcm's fit of a case."""
    if name not in _fits:
        spec, responses = case_data(name, data)
        se = "opg" if CASES[name][2] else None
        _fits[name] = fit(
            spec,
            responses,
            method=EM(tol=1e-10, max_iter=20000),
            se=se,  # type: ignore[arg-type]
        )
    return _fits[name]


def differences(name: str, r: dict[str, Any], data: dict[str, Any]) -> dict[str, float]:
    """Largest absolute differences from GDINA for one case (``loglik`` is signed)."""
    result = our_fit(name, data)
    _, responses = case_data(name, data)
    r_patterns = np.asarray(r["patterns"])
    order = [
        int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
        for row in attribute_patterns(result.spec.n_attributes)
    ]
    # GDINA's LCprob.parm has the categories 1, ..., H of every item (category 0 left out).
    ours = result.category_probs
    ours = ours[ours.index.get_level_values("category") > 0].to_numpy()
    r_mastery = np.asarray(r["mastery"])
    out = {
        "loglik": result.loglik - r["loglik"],
        "category_probs": float(np.abs(ours - np.asarray(r["category_probs"])[:, order]).max()),
        "class_probs": float(
            np.abs(result.class_probs - np.asarray(r["class_probs"])[order]).max()
        ),
        "mastery": float(
            np.abs(result.score(responses).to_numpy()[: len(r_mastery)] - r_mastery).max()
        ),
        "se": np.nan,
    }
    if "se" in r:
        se = result.parameters["se"].to_numpy()
        out["se"] = float(np.abs(se / np.asarray(r["se"])[: len(se)] - 1).max())
    return out


def run_r() -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Fit every case with GDINA; return its version, the data and the results."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "cases.json").write_text(
            json.dumps(
                [
                    {"name": name, "model": type(model).__name__, "missing": missing, "se": se}
                    for name, (model, missing, se) in CASES.items()
                ]
            )
        )
        np.savetxt(
            tmp / "missing.csv", missing_mask((2000, 21)).astype(int), fmt="%d", delimiter=","
        )
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        ).stdout.split()[-1]
        data = json.loads((tmp / "data.json").read_text())
        return f"GDINA {version}", data, json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Fit every case with flexpydcm and GDINA and print the differences."""
    version, data, reference = run_r()
    print(version)
    print(
        f"{'case':14s} {'loglik':>12s} {'npar':>7s} {'dLL':>9s} {'cats':>8s} {'classes':>8s} "
        f"{'mastery':>8s} {'se (rel)':>8s}"
    )
    for name in CASES:
        r = reference[name]
        result = our_fit(name, data)
        diff = differences(name, r, data)
        print(
            f"{name:14s} {result.loglik:12.4f} {result.n_params:>3d}/{r['npar']:<3d} "
            f"{diff['loglik']:+9.1e} {diff['category_probs']:8.1e} {diff['class_probs']:8.1e} "
            f"{diff['mastery']:8.1e} {diff['se']:8.1e}"
        )
    if write_reference:
        for r in reference.values():
            r["mastery"] = r["mastery"][:N_SAVED_PERSONS]
        data = {**data, "responses": ["".join(map(str, row)) for row in data["responses"]]}
        REFERENCE_PATH.write_text(
            json.dumps({"versions": version, "data": data, "cases": reference})
        )
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

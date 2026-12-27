"""Compare attribute hierarchies among polytomous attributes with R GDINA on dummy attributes.

R GDINA takes hierarchies of binary attributes only (``att.str``). An attribute with M levels
is equivalent to the M - 1 binary attributes ``1{A >= m}`` in a linear hierarchy (de la Torre,
Qiu & Santos, 2025), and a prerequisite ``("A1>=2", "A2>=1")`` to a prerequisite between two of
them. So the pG-DINA model (Chen & de la Torre, 2013) with a hierarchy among polytomous
attributes is the G-DINA model on the dummy attributes, whose Q-matrix requires the dummy of the
required level. ``GDINA::GDINA`` fits the latter:

* ``gdina`` / ``dina``: 2 attributes with 3 levels, level 2 of A1 before level 1 of A2; 12
  items, 2000 persons.
* ``mixed``: 3 attributes with 3, 2 and 4 levels, ``A1 -> A2`` and ``A1>=2 -> A3>=2``; 15
  items, 3000 persons, 5% of the responses missing.

The log-likelihood, the number of parameters, the success probability of every permitted
reduced pattern of every item and the class proportions are compared.

Run with ``uv run python benchmarks/compare_polytomous_hierarchy.py``; ``--write-reference``
saves the data and the R results for ``tests/test_polytomous_hierarchy.py``, which then runs
without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, EM, GDINA, FitResult, Model, fit, simulate  # noqa: E402
from flexpydcm._design import compile_design  # noqa: E402

FIT_SCRIPT = r"""
suppressMessages({library(GDINA); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
out <- list()
for (name in names(cases)) {
  case <- cases[[name]]
  X <- do.call(rbind, lapply(strsplit(unlist(case$responses), ""), function(row)
    suppressWarnings(as.numeric(row))))
  Q <- do.call(rbind, lapply(case$dummy_q, unlist))
  f <- GDINA(X, Q, model = case$model, att.str = lapply(case$pairs, unlist), verbose = 0,
             conv.type = c("ip", "mp"), control = list(conv.crit = 1e-10, maxitr = 20000))
  probs <- extract(f, "catprob.parm")
  out[[name]] <- list(
    loglik = as.numeric(logLik(f)), npar = npar(f)$`No. of parameters`, n_iter = extract(f, "nitr"),
    items = unname(lapply(probs, function(p) list(labels = gsub("[P()]", "", names(p)),
                                                  probs = unname(p)))),
    patterns = unname(as.matrix(extract(f, "attributepattern"))),
    class_probs = unname(c(extract(f, "posterior.prob"))))
}
write(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

Q = [
    [1, 0], [2, 0], [0, 1], [0, 2], [1, 1], [2, 1],
    [1, 2], [2, 2], [1, 0], [0, 1], [2, 0], [0, 2],
]  # fmt: skip
MIXED_Q = [
    [1, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3], [1, 1, 0], [2, 0, 1],
    [0, 1, 2], [1, 0, 3], [2, 1, 0], [1, 1, 1], [0, 1, 3], [2, 0, 2], [1, 0, 0],
]  # fmt: skip
SETTINGS: dict[str, dict[str, Any]] = {
    "gdina": {"q": Q, "levels": [3, 3], "model": "GDINA", "n": 2000, "missing": 0.0,
              "hierarchy": [["A1>=2", "A2"]]},
    "dina": {"q": Q, "levels": [3, 3], "model": "DINA", "n": 2000, "missing": 0.0,
             "hierarchy": [["A1>=2", "A2"]]},
    "mixed": {"q": MIXED_Q, "levels": [3, 2, 4], "model": "GDINA", "n": 3000, "missing": 0.05,
              "hierarchy": [["A1", "A2"], ["A1>=2", "A3>=2"]]},
}  # fmt: skip
ITEM_MODELS = {"GDINA": GDINA, "DINA": DINA}
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "polytomous_hierarchy.json"


def specification(case: dict[str, Any]) -> Model:
    """Model of a case."""
    return Model.uniform(
        ITEM_MODELS[case["model"]](),
        q_matrix=np.asarray(case["q"]),
        attribute_levels=tuple(case["levels"]),
    ).with_hierarchy([(first, second) for first, second in case["hierarchy"]])


def dummy_columns(levels: list[int]) -> list[tuple[int, int]]:
    """Attribute and level of every dummy attribute."""
    return [(k, m) for k, m_k in enumerate(levels) for m in range(1, m_k)]


def simulate_cases() -> dict[str, dict[str, Any]]:
    """Simulate every case; add the dummy Q-matrix and the pairs of dummy attributes."""
    cases = {}
    for seed, (name, settings) in enumerate(SETTINGS.items(), start=1):
        rng = np.random.default_rng(seed)
        spec = specification(settings)
        responses = (
            simulate(
                spec,
                settings["n"],
                guessing=rng.uniform(0.1, 0.25, spec.n_items),
                slip=rng.uniform(0.1, 0.25, spec.n_items),
                seed=rng,
            )
            .responses.to_numpy()
            .astype(float)
        )
        responses[rng.random(responses.shape) < settings["missing"]] = np.nan
        columns = dummy_columns(settings["levels"])
        pairs = [
            [columns.index((k, m)) + 1, columns.index((k, m + 1)) + 1]
            for k, m in columns
            if (k, m + 1) in columns
        ]
        for pair in settings["hierarchy"]:
            steps = [(*label.split(">="), "1")[:2] for label in pair]
            pairs.append([columns.index((int(a[1:]) - 1, int(m))) + 1 for a, m in steps])
        cases[name] = {
            **settings,
            "dummy_q": [[int(row[k] == m) for k, m in columns] for row in settings["q"]],
            "pairs": pairs,
            "responses": [
                "".join("." if np.isnan(x) else str(int(x)) for x in row) for row in responses
            ],
        }
    return cases


def our_fit(case: dict[str, Any]) -> FitResult:
    """flexpydcm's fit of a case."""
    spec = specification(case)
    values = [[np.nan if c == "." else float(c) for c in row] for row in case["responses"]]
    return fit(
        spec,
        pd.DataFrame(values, columns=list(spec.item_names)),
        method=EM(tol=1e-10, max_iter=20000, probability_bound=1e-10),
        se=None,
    )


def differences(result: FitResult, case: dict[str, Any], r: dict[str, Any]) -> dict[str, float]:
    """Largest absolute differences from R (``loglik`` is signed)."""
    design = compile_design(result.spec)
    columns = dummy_columns(case["levels"])
    dummies = np.array([[row[k] >= m for k, m in columns] for row in design.patterns], dtype=int)
    theirs = {tuple(row): p for row, p in zip(r["patterns"], r["class_probs"], strict=True)}
    # GDINA lists the permitted patterns, or all of them with probability 0 for the others.
    class_probs = np.array([theirs.pop(tuple(row), 0.0) for row in dummies])
    if any(p > 1e-12 for p in theirs.values()):
        raise RuntimeError("GDINA has persons in a class without a polytomous pattern.")
    probs = result.item_probabilities.set_index(["item", "pattern"])["probability"].dropna()
    r_probs = {
        (item, label): p
        for item, row in zip(result.spec.item_names, r["items"], strict=True)
        for label, p in zip(row["labels"], row["probs"], strict=True)
    }
    return {
        "loglik": result.loglik - r["loglik"],
        "items": max(abs(p - r_probs[key]) for key, p in probs.items()),
        "classes": float(np.abs(result.class_probs - class_probs).max()),
    }


def run_r(cases: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """Fit every case with GDINA; return its version and the results."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "cases.json").write_text(json.dumps(cases))
        (tmp / "fit.R").write_text(FIT_SCRIPT)
        fitted = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True
        )
        if fitted.returncode:
            raise RuntimeError(fitted.stderr[-2000:])
        return f"GDINA {fitted.stdout.split()[-1]}", json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Fit every case with flexpydcm and R and print the differences."""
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
        diff = differences(result, case, reference[name])
        print(
            f"{name:6s} {result.loglik:12.4f} n_params {result.n_params}/{reference[name]['npar']} "
            f"dLL {diff['loglik']:+.1e}  items {diff['items']:.1e}  classes {diff['classes']:.1e}"
        )


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

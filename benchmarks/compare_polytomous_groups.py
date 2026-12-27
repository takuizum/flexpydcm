"""Compare multiple groups and monotone items on polytomous attributes with R GDINA.

``GDINA::GDINA`` fits the pG-DINA model (Chen & de la Torre, 2013) to several groups
(``group =``, item parameters shared, a saturated attribute distribution per group) and with
monotone items (``mono.constraint = TRUE``: the order of the indicators of the required levels):

* ``groups_gdina`` / ``groups_dina``: 2 attributes with 3 levels, 12 items, two groups of 1500
  persons with different level proportions.
* ``groups_mixed``: 3 attributes with 3, 2 and 4 levels, 15 items, three groups of 1200
  persons, 5% of the responses missing.
* ``monotone``: 2 attributes with 3 levels, 16 items, 1500 persons, DINA data fitted by the
  G-DINA model, so that the constraint is active.
* ``monotone_groups``: the same for two groups of 1000 persons.
* ``monotone_spcdm``: the sp-CDM with ``monotone=True`` (the order of the levels). R has no
  sp-CDM; GDINA fits the same model as a G-DINA model on the dummy attributes ``1{A >= m}`` with
  a linear hierarchy (``att.str``), whose permitted patterns have the order of the levels.

The log-likelihood, the success probability of every (permitted) reduced pattern of every item
and the class proportions are compared, and the number of parameters. GDINA keeps the
order only up to the tolerance of its optimizer; ``violation`` is the largest violation in its
estimates.

Run with ``uv run python benchmarks/compare_polytomous_groups.py``; ``--write-reference`` saves
the data and the R results for ``tests/test_polytomous_groups.py``, which then runs without R.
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

FIT_SCRIPT = r"""
suppressMessages({library(GDINA); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
out <- list()
for (name in names(cases)) {
  case <- cases[[name]]
  X <- do.call(rbind, lapply(strsplit(unlist(case$responses), ""), function(row)
    suppressWarnings(as.numeric(row))))
  Q <- do.call(rbind, lapply(case$r_q, unlist))
  group <- if (case$groups > 1) rep(seq_len(case$groups), each = nrow(X) / case$groups)
  att.str <- if (length(case$pairs)) lapply(case$pairs, unlist)
  f <- GDINA(X, Q, model = case$r_model, group = group, att.str = att.str,
             mono.constraint = case$monotone, verbose = 0, conv.type = c("ip", "mp"),
             control = list(conv.crit = 1e-10, maxitr = 5000))
  probs <- extract(f, "catprob.parm")
  out[[name]] <- list(
    loglik = as.numeric(logLik(f)), npar = npar(f)$`No. of parameters`,
    n_iter = extract(f, "nitr"),
    items = unname(lapply(probs, function(p) list(labels = gsub("[P()]", "", names(p)),
                                                  probs = unname(p)))),
    patterns = unname(as.matrix(extract(f, "attributepattern"))),
    class_probs = unname(as.matrix(extract(f, "posterior.prob"))))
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
PAIRED_Q = [
    [1, 0], [2, 0], [0, 1], [0, 2], [1, 1], [2, 1], [1, 2], [2, 2],
    [1, 0], [2, 0], [0, 1], [0, 2], [1, 1], [2, 1], [1, 2], [2, 2],
]  # fmt: skip
SETTINGS: dict[str, dict[str, Any]] = {
    "groups_gdina": {"q": Q, "levels": [3, 3], "model": "GDINA", "groups": 2, "n": 1500},
    "groups_dina": {"q": Q, "levels": [3, 3], "model": "DINA", "groups": 2, "n": 1500},
    "groups_mixed": {"q": MIXED_Q, "levels": [3, 2, 4], "model": "GDINA", "groups": 3,
                     "n": 1200, "missing": 0.05},
    "monotone": {"q": PAIRED_Q, "levels": [3, 3], "model": "GDINA", "groups": 1, "n": 1500,
                 "monotone": True, "truth": "DINA"},
    "monotone_groups": {"q": PAIRED_Q, "levels": [3, 3], "model": "GDINA", "groups": 2,
                        "n": 1000, "monotone": True, "truth": "DINA"},
    "monotone_spcdm": {"q": PAIRED_Q, "levels": [3, 3], "model": "SPCDM", "groups": 1,
                       "n": 1500, "monotone": True, "truth": "DINA"},
}  # fmt: skip
"""Q-matrix, levels, fitted model, number of groups and persons per group of every case."""

GROUP_CASES = ("groups_gdina", "groups_dina", "groups_mixed")
MONOTONE_CASES = ("monotone", "monotone_groups", "monotone_spcdm")
ITEM_MODELS: dict[str, Any] = {"GDINA": GDINA, "DINA": DINA, "SPCDM": SPCDM}
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "polytomous_groups.json"


def specification(case: dict[str, Any], *, monotone: bool | None = None) -> Model:
    """Model of a case."""
    monotone = case["monotone"] if monotone is None else monotone
    spec = Model.uniform(
        ITEM_MODELS[case["model"]](monotone=monotone),
        q_matrix=np.asarray(case["q"]),
        attribute_levels=tuple(case["levels"]),
    )
    if case["groups"] == 1:
        return spec
    return spec.with_groups(**{f"g{g + 1}": Saturated() for g in range(case["groups"])})


def simulate_cases() -> dict[str, dict[str, Any]]:
    """Simulate every case and add GDINA's Q-matrix, model and attribute structure."""
    cases = {}
    for seed, (name, settings) in enumerate(SETTINGS.items(), start=1):
        rng = np.random.default_rng(seed)
        levels = tuple(settings["levels"])
        truth = Model.uniform(
            ITEM_MODELS[settings.get("truth", settings["model"])](),
            q_matrix=np.asarray(settings["q"]),
            attribute_levels=levels,
        )
        guessing = rng.uniform(0.1, 0.25, truth.n_items)
        slip = rng.uniform(0.1, 0.25, truth.n_items)
        total = attribute_patterns(levels).sum(axis=1)
        rows = []
        for tilt in np.linspace(-0.4, 0.4, settings["groups"]) if settings["groups"] > 1 else [0]:
            weights = np.exp(tilt * total)
            rows.append(
                simulate(
                    truth,
                    settings["n"],
                    guessing=guessing,
                    slip=slip,
                    class_probs=weights / weights.sum(),
                    seed=rng,
                ).responses.to_numpy()
            )
        responses = np.vstack(rows).astype(float)
        responses[rng.random(responses.shape) < settings.get("missing", 0.0)] = np.nan
        case = {"monotone": False, **settings}
        case |= {"r_q": settings["q"], "r_model": settings["model"], "pairs": []}
        if settings["model"] == "SPCDM":  # the G-DINA model on the dummy attributes
            columns = [(k, m) for k, m_k in enumerate(levels) for m in range(1, m_k)]
            case["r_model"] = "GDINA"
            case["r_q"] = [[int(row[k] > 0) for k, _ in columns] for row in settings["q"]]
            case["pairs"] = [
                [e + 1, e + 2] for e, (k, m) in enumerate(columns) if (k, m + 1) in columns
            ]
        case["responses"] = [
            "".join("." if np.isnan(x) else str(int(x)) for x in row) for row in responses
        ]
        cases[name] = case
    return cases


def case_data(case: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Responses and group labels of a case."""
    values = [[np.nan if c == "." else float(c) for c in row] for row in case["responses"]]
    responses = pd.DataFrame(values, columns=list(specification(case).item_names))
    if case["groups"] == 1:
        return responses, None
    labels = [f"g{g + 1}" for g in range(case["groups"])]
    return responses, np.repeat(labels, len(responses) // case["groups"])


@cache
def _fit(text: str, monotone: bool | None) -> FitResult:
    case = json.loads(text)
    responses, group = case_data(case)
    return fit(
        specification(case, monotone=monotone),
        responses,
        group=group,
        method=EM(tol=1e-10, max_iter=50000, probability_bound=1e-10),
        se=None,
    )


def our_fit(case: dict[str, Any], *, monotone: bool | None = None) -> FitResult:
    """flexpydcm's fit of a case (``monotone=False``: without the order constraint)."""
    return _fit(json.dumps(case), monotone)


def dummy_pattern(levels: Any, sizes: Any) -> tuple[int, ...]:
    """Dummy attributes ``1{level >= m}`` of the levels of some attributes."""
    return tuple(
        int(level >= m) for level, size in zip(levels, sizes, strict=True) for m in range(1, size)
    )


def differences(case: dict[str, Any], r: dict[str, Any]) -> dict[str, float]:
    """Largest absolute differences from R (``loglik`` is signed) and R's order violation."""
    result = our_fit(case)
    dummies = bool(case["pairs"])
    levels = case["levels"]
    theirs = {tuple(row): c for c, row in enumerate(r["patterns"])}
    r_classes = np.asarray(r["class_probs"], dtype=float).reshape(case["groups"], -1)
    class_probs = np.zeros((case["groups"], len(attribute_patterns(tuple(levels)))))
    for c, row in enumerate(attribute_patterns(tuple(levels)).astype(int)):
        key = dummy_pattern(row, levels) if dummies else tuple(row)
        class_probs[:, c] = r_classes[:, theirs[key]]
    probs = result.item_probabilities.set_index(["item", "pattern"])["probability"]
    gap = violation = 0.0
    for j, (item, row) in enumerate(zip(result.spec.item_names, r["items"], strict=True)):
        r_probs = dict(zip(row["labels"], row["probs"], strict=True))
        sizes = [levels[k] for k, required in enumerate(case["q"][j]) if required]
        table = {}
        for label, p in probs[item].items():
            digits = tuple(map(int, label))
            key = dummy_pattern(digits, sizes) if dummies else digits
            table[digits] = r_probs["".join(map(str, key))]
            gap = max(gap, abs(p - table[digits]))
        for low, p_low in table.items():
            for high, p_high in table.items():
                if all(a <= b for a, b in zip(low, high, strict=True)):
                    violation = max(violation, p_low - p_high)
    return {
        "loglik": result.loglik - r["loglik"],
        "items": gap,
        "classes": float(np.abs(result.class_probs - class_probs.squeeze()).max()),
        "violation": violation,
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
        result, r = our_fit(case), reference[name]
        diff = differences(case, r)
        free = f"  constraint {result.loglik - our_fit(case, monotone=False).loglik:+.3f}"
        print(
            f"{name:15s} {result.loglik:12.4f} n_params {result.n_params}/{r['npar']} "
            f"dLL {diff['loglik']:+.1e}  items {diff['items']:.1e}  "
            f"classes {diff['classes']:.1e}  violation {diff['violation']:.1e} "
            f"R iter {r['n_iter']}{free if case['monotone'] else ''}"
        )


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

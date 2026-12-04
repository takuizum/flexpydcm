"""Compare the MC-DINA model for multiple-choice responses with R CDM ``mcdina``.

Cases: CDM's ``data.cdm01`` (5003 persons, 17 items with 2 or 4 options, 3 attributes), the
same data with 5% of the responses set missing, and simulated data (2000 persons, 4
attributes) with 10 items of 3 or 4 options, some sharing a q-vector (``simulated``). CDM is
run with the saturated attribute distribution (``reduced.skillspace = FALSE``) and flexpydcm
with ``probability_bound=1e-10`` (CDM adds 1e-10 to the expected counts). For every case the
log-likelihood, the number of parameters, the probability of every option in every group
(CDM's ``item``), the class proportions and the posterior mastery probabilities are compared.
CDM's standard errors (:math:`\\sqrt{p(1-p)/N_g}` with the expected group size) ignore the
uncertainty of the latent classes and are not compared.

``simulated_no_uncoded`` adds two items without an uncoded option, so that some patterns are
coded to no option. CDM then stops at a far lower maximum (its starting values), so this case
checks that both packages form the same groups (classes sharing the option probabilities),
that the log-likelihood of flexpydcm's model at CDM's estimates (``IRT.irfprob``) is CDM's
log-likelihood, and that flexpydcm's maximum is higher. CDM fails outright when an item has
more groups than the largest number of options of any item, so the simulated items stay
within that.

Run with ``uv run python benchmarks/compare_mcdina.py``; ``--write-reference`` saves the data
and the R results for ``tests/test_mcdina.py``, which then runs without R.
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

from flexpydcm import EM, FitResult, Model, fit  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402

EXPORT_SCRIPT = r"""
suppressMessages({library(CDM); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
d <- data.cdm01
write(toJSON(list(responses = unname(as.matrix(d$data)), q = unname(as.matrix(d$q.matrix))),
             matrix = "rowmajor"), file.path(dir, "cdm01.json"))
cat(as.character(packageVersion("CDM")), "\n")
"""

FIT_SCRIPT = r"""
suppressMessages({library(CDM); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
out <- list()
for (case in cases) {
  X <- do.call(rbind, lapply(case$responses, function(row)
    sapply(row, function(x) if (is.null(x)) NA else x)))
  colnames(X) <- paste0("I", seq_len(ncol(X)))
  q <- do.call(rbind, lapply(case$q, unlist))
  colnames(q) <- c("item", "categ", paste0("A", seq_len(ncol(q) - 2)))
  f <- mcdina(X, as.data.frame(q), reduced.skillspace = FALSE, conv.crit = 1e-10,
              dev.crit = 1e-10, maxit = 20000, progress = FALSE)
  cats <- grep("^Cat", colnames(f$item), value = TRUE)
  out[[case$name]] <- list(
    loglik = f$loglike, npar = f$ic$np, n_iter = f$iter, converged = f$converged,
    items = lapply(seq_len(nrow(f$item)), function(r) list(
      item = f$item$itemnr[r], lr = as.character(f$item$lr[r]),
      probs = unname(unlist(f$item[r, cats])))),
    patterns = unname(as.matrix(f$skillclasses)),
    class_probs = unname(f$attribute.patt[, 1]),
    mastery = unname(f$posterior %*% as.matrix(f$skillclasses)),
    irf = {p <- unclass(IRT.irfprob(f))[, , , 1]; p[is.na(p)] <- 0; p})
}
write(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE), file.path(dir, "out.json"))
"""

CASES = ("cdm01", "cdm01_missing", "simulated", "simulated_no_uncoded")
EXACT_CASES = CASES[:3]
"""Cases where CDM reaches the maximum (the other is checked as described above)."""
MISSING_SEED = 2026
N_SAVED_PERSONS = 300  # the reference keeps the mastery of the first persons only
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "mcdina.json"

SIMULATED_Q = [
    ["0000", "1000", "0100", "1100"],
    ["0000", "0000", "0010", "0011"],
    ["1000", "0100", "1100", "0000"],
    ["0001", "0000", "0000", "1001"],
    ["1000", "0100", "1100", "1100"],  # no uncoded option; options 3 and 4 share a q-vector
    ["0010", "0001", "0011"],  # no uncoded option, three options
    ["0000", "0100", "0100", "0110"],  # options 2 and 3 share a q-vector
    ["0000", "1000", "0000", "0000"],
    ["0000", "0011", "0001", "0010"],
    ["0100", "0000", "0101", "0000"],
    ["1000", "0010", "0000", "1010"],
    ["0000", "0001", "0100", "0101"],
]
"""q-vectors of the options 1, 2, ... of the simulated items."""
NO_UNCODED_ITEMS = (5, 6)  # left out of the ``simulated`` case


def q_frame(rows: list[list[int]]) -> pd.DataFrame:
    """(item, option)-indexed Q-matrix from rows ``[item, option, a_1, ..., a_K]``."""
    q = np.asarray(rows)
    return pd.DataFrame(
        q[:, 2:],
        index=pd.MultiIndex.from_arrays(
            [[f"item{i}" for i in q[:, 0]], q[:, 1]], names=["item", "option"]
        ),
        columns=[f"A{k + 1}" for k in range(q.shape[1] - 2)],
    )


def simulated_case() -> tuple[list[list[int]], np.ndarray]:
    """Q-matrix rows and responses of the simulated case.

    Every group chooses its options with Dirichlet(10 for the coded options, 1 for the others)
    probabilities (Dirichlet(2, ..., 2) for a group coded to no option); the classes are
    uniform.
    """
    rng = np.random.default_rng(1)
    q_rows = [
        [j + 1, h + 1, *map(int, vector)]
        for j, vectors in enumerate(SIMULATED_Q)
        for h, vector in enumerate(vectors)
    ]
    spec = Model.mc_dina(q_matrix=q_frame(q_rows))
    n_persons = 2000
    patterns = attribute_patterns(4)
    classes = rng.integers(len(patterns), size=n_persons)
    responses = np.zeros((n_persons, len(SIMULATED_Q)), dtype=int)
    first_rows = {name: row for row, (name, _) in reversed(list(enumerate(spec.items)))}
    for j, item in enumerate(spec.response_items):
        model = spec.items[first_rows[item]][1]
        required = np.flatnonzero(spec.q_matrix[first_rows[item]])
        n_options = model.n_options  # type: ignore[attr-defined]
        probs = []
        for options in model.option_sets:  # type: ignore[attr-defined]
            concentration = np.ones(n_options) if options else np.full(n_options, 2.0)
            concentration[list(options)] = 10.0
            probs.append(rng.dirichlet(concentration))
        weights = 2 ** np.arange(len(required) - 1, -1, -1)
        reduced = (patterns[classes][:, required] @ weights).astype(int)
        group = np.asarray(model.assignment)[reduced]  # type: ignore[attr-defined]
        cumulative = np.cumsum(np.asarray(probs)[group], axis=1)
        responses[:, j] = (rng.random(n_persons)[:, None] > cumulative).sum(axis=1) + 1
    return q_rows, responses


def missing_mask(shape: tuple[int, ...]) -> np.ndarray:
    """Responses set missing in the ``cdm01_missing`` case."""
    return np.random.default_rng(MISSING_SEED).random(shape) < 0.05


def build_data(cdm01: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The two data sets (``cdm01`` and ``simulated``): Q-matrix rows and responses."""
    q_rows, simulated = simulated_case()
    return {
        "cdm01": {"q": cdm01["q"], "responses": _encode(cdm01["responses"])},
        "simulated": {"q": q_rows, "responses": _encode(simulated.tolist())},
    }


def build_cases(data: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Q-matrix rows and responses (``None`` for missing) of every case."""
    responses = _decode(data["cdm01"]["responses"])
    missing = np.where(missing_mask(responses.shape), np.nan, responses)
    q_rows, simulated = data["simulated"]["q"], _decode(data["simulated"]["responses"])
    keep = [j for j in range(simulated.shape[1]) if j + 1 not in NO_UNCODED_ITEMS]
    renumber = {j + 1: i + 1 for i, j in enumerate(keep)}
    kept_rows = [[renumber[row[0]], *row[1:]] for row in q_rows if row[0] in renumber]

    def rows(values: np.ndarray) -> list[list[int | None]]:
        return [[None if np.isnan(x) else int(x) for x in row] for row in values]

    return {
        "cdm01": {"q": data["cdm01"]["q"], "responses": rows(responses)},
        "cdm01_missing": {"q": data["cdm01"]["q"], "responses": rows(missing)},
        "simulated": {"q": kept_rows, "responses": rows(simulated[:, keep])},
        "simulated_no_uncoded": {"q": q_rows, "responses": rows(simulated)},
    }


def _encode(responses: list[list[Any]]) -> list[str]:
    """Store every person's responses as a string of digits (``.`` for missing)."""
    return ["".join("." if x is None else str(x) for x in row) for row in responses]


def _decode(responses: list[Any]) -> np.ndarray:
    return np.array(
        [
            [np.nan if c == "." else float(c) for c in row]
            if isinstance(row, str)
            else [np.nan if x is None else float(x) for x in row]
            for row in responses
        ]
    )


@cache
def _case_cache(text: str) -> tuple[Model, pd.DataFrame]:
    case = json.loads(text)
    q_matrix = q_frame(case["q"])
    values = _decode(case["responses"])
    columns = list(dict.fromkeys(q_matrix.index.get_level_values("item")))
    return Model.mc_dina(q_matrix=q_matrix), pd.DataFrame(values, columns=columns)


def case_data(case: dict[str, Any]) -> tuple[Model, pd.DataFrame]:
    """Model specification and responses of a case."""
    return _case_cache(json.dumps(case))


_fits: dict[str, FitResult] = {}


def our_fit(name: str, case: dict[str, Any], *, se: bool = False) -> FitResult:
    """flexpydcm's fit of a case."""
    if name not in _fits:
        spec, responses = case_data(case)
        _fits[name] = fit(
            spec,
            responses,
            method=EM(tol=1e-10, max_iter=20000, probability_bound=1e-10),
            se="hessian" if se else None,
        )
    return _fits[name]


def differences(name: str, r: dict[str, Any], case: dict[str, Any]) -> dict[str, float]:
    """Largest absolute differences from CDM for one case (``loglik`` is signed).

    ``same_groups`` is 1 when every item partitions the classes into the same groups (classes
    with the same option probabilities) as CDM, and ``r_loglik`` is the log-likelihood of
    flexpydcm's model at CDM's estimates minus CDM's log-likelihood.
    """
    result = our_fit(name, case)
    spec, responses = case_data(case)
    r_patterns = np.asarray(r["patterns"])
    order = [
        int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
        for row in attribute_patterns(spec.n_attributes)
    ]
    ours = result.parameters.set_index(["item", "group", "option"])["estimate"]
    gaps = []
    for row in r["items"]:
        item = spec.response_items[row["item"] - 1]
        group = ",".join(row["lr"][2:]) or "none"
        for option, prob in zip(spec.options[row["item"] - 1], row["probs"], strict=False):
            gaps.append(abs(ours[(item, group, option)] - prob))
    r_mastery = np.asarray(r["mastery"])
    irf = np.asarray(r["irf"])[:, :, order]  # (items, options, classes)
    probs = result.category_probs
    values = responses.to_numpy()
    terms = np.zeros((len(values), len(order)))
    same_groups = True
    for j, item in enumerate(spec.response_items):
        n_options = len(spec.options[j])
        ours_j, theirs = probs.loc[item].to_numpy(), irf[j, :n_options]
        same_groups &= _partition(ours_j) == _partition(theirs)
        observed = ~np.isnan(values[:, j])
        with np.errstate(divide="ignore"):
            terms[observed] += np.log(theirs[values[observed, j].astype(int) - 1])
    with np.errstate(divide="ignore"):
        log_class_probs = np.log(np.asarray(r["class_probs"])[order])
    r_loglik = float(np.logaddexp.reduce(terms + log_class_probs, axis=1).sum())
    return {
        "same_groups": float(same_groups),
        "r_loglik": r_loglik - r["loglik"],
        "loglik": result.loglik - r["loglik"],
        "option_probs": float(max(gaps)),
        "n_groups": float(len(r["items"]) - len(ours.groupby(level=["item", "group"]).size())),
        "class_probs": float(
            np.abs(result.class_probs - np.asarray(r["class_probs"])[order]).max()
        ),
        "mastery": float(
            np.abs(result.score(responses).to_numpy()[: len(r_mastery)] - r_mastery).max()
        ),
    }


def _partition(probs: np.ndarray) -> list[int]:
    """Group index of every class: classes with the same option probabilities share one."""
    columns = [tuple(np.round(column, 6)) for column in probs.T]
    first = {column: g for g, column in enumerate(dict.fromkeys(columns))}
    return [first[column] for column in columns]


def run_r() -> tuple[str, dict[str, dict[str, Any]], dict[str, Any]]:
    """Fit every case with CDM; return its version, the data and the results."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "export.R").write_text(EXPORT_SCRIPT)
        version = subprocess.run(
            ["Rscript", str(tmp / "export.R"), str(tmp)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()[-1]
        data = build_data(json.loads((tmp / "cdm01.json").read_text()))
        cases = build_cases(data)
        (tmp / "cases.json").write_text(
            json.dumps([{"name": name, **case} for name, case in cases.items()])
        )
        (tmp / "fit.R").write_text(FIT_SCRIPT)
        fitted = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True
        )
        if fitted.returncode:
            raise RuntimeError(fitted.stderr[-2000:])
        return f"CDM {version}", data, json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Fit every case with flexpydcm and CDM and print the differences."""
    version, data, reference = run_r()
    cases = build_cases(data)
    print(version)
    print(
        f"{'case':21s} {'loglik':>12s} {'npar':>7s} {'dLL':>9s} {'options':>8s} "
        f"{'classes':>8s} {'mastery':>8s} {'groups':>6s} {'R LL':>8s} {'R iter':>6s}"
    )
    for name in CASES:
        r = reference[name]
        result = our_fit(name, cases[name])
        diff = differences(name, r, cases[name])
        print(
            f"{name:21s} {result.loglik:12.4f} {result.n_params:>3d}/{r['npar']:<3d} "
            f"{diff['loglik']:+9.1e} {diff['option_probs']:8.1e} {diff['class_probs']:8.1e} "
            f"{diff['mastery']:8.1e} {diff['same_groups']:6.0f} {diff['r_loglik']:+8.1e} "
            f"{r['n_iter']:6d}"
        )
    if write_reference:
        for r in reference.values():
            r["mastery"] = r["mastery"][:N_SAVED_PERSONS]
        REFERENCE_PATH.write_text(
            json.dumps({"versions": version, "data": data, "results": reference})
        )
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

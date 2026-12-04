"""Compare models with polytomous attributes with R GDINA (pG-DINA) and CDM (``gdm``).

pG-DINA cases (Chen & de la Torre, 2013) are fitted with ``GDINA::GDINA`` on a Q-matrix of
required levels; GDM cases (von Davier, 2008) with ``CDM::gdm(irtmodel = "2PL", skillspace =
"full", theta.k = 0:(M - 1))``, the GDM with equally spaced levels and the saturated
distribution of the attribute patterns:

* ``pgdina``: 2 attributes with 3 levels, 12 items, 2000 persons simulated from the pG-DINA
  model, fitted with the G-DINA model (``pgdina``) and the DINA model (``pdina``).
* ``pgdina_mixed``: 3 attributes with 3, 2 and 4 levels, 15 items, 3000 persons, 5% of the
  responses missing.
* ``gdm``: 2 attributes with 3 levels, 12 items, 2000 persons simulated from the GDM.
* ``gdm_3attr``: 3 attributes with 3 levels (27 classes), 15 items, 5000 persons, 5% missing.

For the pG-DINA cases the log-likelihood, the number of parameters, the success probability of
every reduced pattern of every item, the class proportions and the posterior probability of
every level of every attribute (first 300 persons) are compared.

The likelihood of the GDM with the saturated distribution has several local maxima, and CDM's
EM (which takes no starting values) stops at a lower one than flexpydcm's on every GDM case:
it leaves (almost) no persons at the highest levels. So the GDM cases check that

* flexpydcm's log-likelihood at CDM's estimates is CDM's (``R LL``: the same model) and EM
  started there stays there (``stat.``: CDM's estimate is a stationary point);
* flexpydcm's maximum is higher (``dLL`` > 0) and its gradient vanishes (``grad``);
* CDM with the slopes fixed at flexpydcm's estimates (``a.constraint``) reaches flexpydcm's
  log-likelihood, intercepts and class proportions (``anchor``: the largest of the
  differences).

``gdm_misspecified`` fits the GDM to the ``pgdina`` data, where it is misspecified. There
CDM's estimate is not a maximum (EM started there still climbs) and flexpydcm stops at a
different local maximum, 11 below CDM's log-likelihood; the anchored CDM fit reaches it.

``--multi-start`` also fits every GDM case with ``EM(n_starts=50, seed=1, n_refine=3)``
(``max_iter=200000``) and prints the maximum, the default start's maximum and CDM's
log-likelihood, with the distinct maxima of the refined starts.

Run with ``uv run python benchmarks/compare_polytomous.py``; ``--write-reference`` saves the
data and the R results for ``tests/test_polytomous.py``, which then runs without R;
``--from-reference`` compares with the saved R results; ``--multi-start`` adds the multi-start
fits.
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
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, EM, GDINA, GDM, FitResult, Model, fit, simulate  # noqa: E402
from flexpydcm._data import prepare_groups, prepare_responses  # noqa: E402
from flexpydcm._design import compile_design  # noqa: E402

FIT_SCRIPT = r"""
suppressMessages({library(GDINA); library(CDM); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
n_saved <- 300
level_probs <- function(posterior, patterns) {
  cols <- list()
  for (k in seq_len(ncol(patterns))) for (m in 0:max(patterns[, k]))
    cols[[length(cols) + 1]] <- posterior[1:n_saved, ] %*% (patterns[, k] == m)
  do.call(cbind, cols)
}
out <- list()
for (case in cases) {
  X <- do.call(rbind, lapply(case$responses, function(row)
    sapply(row, function(x) if (is.null(x)) NA else x)))
  colnames(X) <- paste0("item", seq_len(ncol(X)))
  Q <- do.call(rbind, lapply(case$q, unlist))
  if (case$model == "GDM") {
    f <- gdm(X, theta.k = 0:(case$levels[[1]] - 1), Qmatrix = Q, irtmodel = "2PL",
             skillspace = "full", conv = 1e-10, globconv = 1e-10, maxiter = 20000,
             progress = FALSE)
    patterns <- unname(as.matrix(f$theta.k))
    slopes <- grep("^a\\.F", colnames(f$item), value = TRUE)
    anchor <- do.call(rbind, lapply(case$anchor, unlist))
    g <- gdm(X, theta.k = 0:(case$levels[[1]] - 1), Qmatrix = Q, irtmodel = "2PL",
             skillspace = "full", a.constraint = anchor, conv = 1e-10, globconv = 1e-10,
             maxiter = 20000, progress = FALSE)
    out[[case$name]] <- list(
      loglik = f$loglike, npar = f$ic$np, n_iter = f$iter,
      intercepts = f$item$b.Cat1, slopes = unname(as.matrix(f$item[, slopes])),
      patterns = patterns, class_probs = unname(f$pi.k[, 1]),
      levels = level_probs(f$posterior, patterns),
      anchored = list(loglik = g$loglike, n_iter = g$iter, intercepts = g$item$b.Cat1,
                      class_probs = unname(g$pi.k[, 1])))
  } else {
    f <- GDINA(X, Q, model = case$model, verbose = 0, conv.type = c("ip", "mp"),
               control = list(conv.crit = 1e-10, maxitr = 20000))
    patterns <- unname(as.matrix(extract(f, "attributepattern")))
    probs <- extract(f, "catprob.parm")
    out[[case$name]] <- list(
      loglik = as.numeric(logLik(f)), npar = npar(f)$`No. of parameters`,
      n_iter = extract(f, "nitr"),
      items = unname(lapply(probs, function(p) list(labels = gsub("[P()]", "", names(p)),
                                                    probs = unname(p)))),
      patterns = patterns, class_probs = unname(c(extract(f, "posterior.prob"))),
      levels = level_probs(exp(indlogPost(f)), patterns))
  }
}
write(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), as.character(packageVersion("CDM")), "\n")
"""

PGDINA_Q = [
    [1, 0], [2, 0], [0, 1], [0, 2], [1, 1], [2, 1],
    [1, 2], [2, 2], [1, 0], [0, 1], [2, 2], [1, 1],
]  # fmt: skip
MIXED_Q = [
    [1, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3], [1, 1, 0], [2, 0, 1],
    [0, 1, 2], [1, 0, 3], [2, 1, 0], [1, 1, 1], [0, 1, 3], [2, 0, 2], [1, 0, 0],
]  # fmt: skip
GDM_Q = [
    [1, 0], [1, 0], [0, 1], [0, 1], [1, 1], [1, 1],
    [1, 1], [1, 0], [0, 1], [1, 1], [1, 0], [0, 1],
]  # fmt: skip
GDM3_Q = [
    [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 0],
    [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1], [1, 0, 0], [0, 0, 1],
]  # fmt: skip

DATA_SETS: dict[str, dict[str, Any]] = {
    "pgdina": {"q": PGDINA_Q, "levels": [3, 3], "model": "GDINA", "n": 2000, "missing": 0.0},
    "pgdina_mixed": {"q": MIXED_Q, "levels": [3, 2, 4], "model": "GDINA", "n": 3000,
                     "missing": 0.05},
    "gdm": {"q": GDM_Q, "levels": [3, 3], "model": "GDM", "n": 2000, "missing": 0.0},
    "gdm_3attr": {"q": GDM3_Q, "levels": [3, 3, 3], "model": "GDM", "n": 5000, "missing": 0.05},
}  # fmt: skip
"""Simulated data sets: Q-matrix, levels, generating model, persons, missing share."""

CASES: dict[str, tuple[str, str]] = {
    "pgdina": ("pgdina", "GDINA"),
    "pdina": ("pgdina", "DINA"),
    "pgdina_mixed": ("pgdina_mixed", "GDINA"),
    "gdm": ("gdm", "GDM"),
    "gdm_3attr": ("gdm_3attr", "GDM"),
    "gdm_misspecified": ("pgdina", "GDM"),
}
"""Data set and fitted model of every case."""
EXACT_CASES = ("pgdina", "pdina", "pgdina_mixed")
"""Cases fitted by GDINA, which reaches the same maximum."""
GDM_CASES = ("gdm", "gdm_3attr")
"""Well-specified GDM cases (simulated from the GDM)."""
ITEM_MODELS = {"GDINA": GDINA, "DINA": DINA, "GDM": GDM}
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "polytomous.json"


def simulate_data() -> dict[str, dict[str, Any]]:
    """Responses of every data set (see :data:`DATA_SETS`), as digit strings."""
    data = {}
    for seed, (name, settings) in enumerate(DATA_SETS.items(), start=1):
        rng = np.random.default_rng(seed)
        spec = Model.uniform(
            ITEM_MODELS[settings["model"]](),
            q_matrix=np.asarray(settings["q"]),
            attribute_levels=tuple(settings["levels"]),
        )
        n_items = spec.n_items
        simulated = simulate(
            spec,
            n_persons=settings["n"],
            guessing=rng.uniform(0.1, 0.25, n_items),
            slip=rng.uniform(0.1, 0.25, n_items),
            seed=rng,
        )
        responses = simulated.responses.to_numpy().copy()
        responses[rng.random(responses.shape) < settings["missing"]] = np.nan
        data[name] = {**settings, "responses": _encode(responses)}
    return data


def build_cases(data: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Q-matrix, levels, fitted model and responses (``None`` for missing) of every case."""
    cases = {}
    for name, (data_set, model) in CASES.items():
        source = data[data_set]
        q = np.asarray(source["q"])
        cases[name] = {
            "q": ((q > 0).astype(int) if model == "GDM" else q).tolist(),
            "levels": source["levels"],
            "model": model,
            "responses": [
                [None if np.isnan(x) else int(x) for x in row]
                for row in _decode(source["responses"])
            ],
        }
    return cases


def _encode(responses: np.ndarray) -> list[str]:
    """Store every person's responses as a string of digits (``.`` for missing)."""
    return ["".join("." if np.isnan(x) else str(int(x)) for x in row) for row in responses]


def _decode(responses: list[str]) -> np.ndarray:
    return np.array([[np.nan if c == "." else float(c) for c in row] for row in responses])


@cache
def _case_cache(text: str) -> tuple[Model, pd.DataFrame]:
    case = json.loads(text)
    spec = Model.uniform(
        ITEM_MODELS[case["model"]](),
        q_matrix=np.asarray(case["q"]),
        attribute_levels=tuple(case["levels"]),
    )
    values = np.array([[np.nan if x is None else x for x in row] for row in case["responses"]])
    return spec, pd.DataFrame(values, columns=list(spec.item_names))


def case_data(case: dict[str, Any]) -> tuple[Model, pd.DataFrame]:
    """Model specification and responses of a case."""
    return _case_cache(json.dumps(case))


_fits: dict[str, FitResult] = {}


def our_fit(name: str, case: dict[str, Any]) -> FitResult:
    """flexpydcm's fit of a case."""
    if name not in _fits:
        spec, responses = case_data(case)
        _fits[name] = fit(
            spec, responses, method=EM(tol=1e-10, max_iter=20000, probability_bound=1e-10)
        )
    return _fits[name]


def class_order(spec: Model, r_patterns: Any) -> list[int]:
    """Position in R's patterns of every pattern of flexpydcm."""
    theirs = np.asarray(r_patterns)
    return [
        int(np.flatnonzero((theirs == row).all(axis=1))[0]) for row in compile_design(spec).patterns
    ]


def r_item_params(spec: Model, r: dict[str, Any]) -> np.ndarray:
    """CDM's GDM estimates as flexpydcm's item parameters (intercept, then the slopes)."""
    design = compile_design(spec)
    delta = np.zeros(design.mask.shape)
    for j, (intercept, slopes) in enumerate(zip(r["intercepts"], r["slopes"], strict=True)):
        required = np.flatnonzero(spec.q_matrix[j])
        delta[j, 0] = intercept
        delta[j, 1 : 1 + len(required)] = np.asarray(slopes)[required]
    return delta


def em_from(
    spec: Model, responses: pd.DataFrame, delta: np.ndarray, class_probs: np.ndarray, n_iter: int
) -> float:
    """Log-likelihood after ``n_iter`` EM iterations from the given estimates."""
    from flexpydcm import _core
    from flexpydcm.fit import build_problem

    design = compile_design(spec)
    values, observed, _ = prepare_responses(spec, responses)
    problem = build_problem(design, values, observed, prepare_groups(spec, None, values.shape[0]))
    with np.errstate(divide="ignore"):
        log_class_probs = np.log(class_probs)[None]
    out = _core.em(
        problem,
        jnp.asarray(delta),
        jnp.asarray(log_class_probs),
        tol=0.0,
        max_iter=n_iter,
        bound=1e-10,
        n_newton=EM().m_step_newton_steps,
        latent_kind="saturated",
        complete=bool(observed.all()),
    )
    return float(out.loglik)


def max_gradient(name: str, case: dict[str, Any]) -> float:
    """Largest absolute gradient of flexpydcm's log-likelihood at its estimate.

    Over the free parameters (item parameters and the log-odds of the class proportions); it
    vanishes at a maximum in the interior.
    """
    from flexpydcm import _core
    from flexpydcm._params import FreeParameterization
    from flexpydcm.fit import build_problem

    result = our_fit(name, case)
    spec, responses = case_data(case)
    design = compile_design(spec)
    values, observed, _ = prepare_responses(spec, responses)
    problem = build_problem(design, values, observed, prepare_groups(spec, None, values.shape[0]))
    delta = np.zeros(design.mask.shape)
    delta[design.mask] = result.parameters["estimate"].to_numpy()
    with np.errstate(divide="ignore"):
        latent = np.log(result.class_probs)[None]
    parameterization = FreeParameterization.from_estimates(design, latent)
    theta = parameterization.pack(delta, latent)

    def loglik(point: jax.Array) -> jax.Array:
        return _core.person_logliks(*parameterization.unpack(point, problem), problem, 0.0).sum()

    return float(np.abs(np.asarray(jax.grad(loglik)(jnp.asarray(theta)))).max())


def differences(name: str, r: dict[str, Any], case: dict[str, Any]) -> dict[str, float]:
    """Largest absolute differences from R for one case (``loglik`` is signed)."""
    result = our_fit(name, case)
    spec, responses = case_data(case)
    order = class_order(spec, r["patterns"])
    r_class_probs = np.asarray(r["class_probs"])[order]
    diff = {"loglik": result.loglik - r["loglik"]}
    if case["model"] == "GDM":
        delta = r_item_params(spec, r)
        ours = compile_design(spec)
        estimates = np.zeros(ours.mask.shape)
        for j, item in enumerate(spec.item_names):
            values = result.parameters.loc[result.parameters["item"] == item, "estimate"]
            estimates[j, : len(values)] = values
        diff["item_params"] = float(np.abs(estimates - delta).max())
        diff["r_loglik"] = em_from(spec, responses, delta, r_class_probs, 0) - r["loglik"]
        diff["stationary"] = em_from(spec, responses, delta, r_class_probs, 200) - r["loglik"]
        diff["gradient"] = max_gradient(name, case)
        anchored = r["anchored"]
        intercepts = result.parameters.groupby("item", sort=False)["estimate"].first()
        diff["anchor"] = max(
            abs(result.loglik - anchored["loglik"]),
            float(np.abs(intercepts.to_numpy() - np.asarray(anchored["intercepts"])).max()),
            float(np.abs(result.class_probs - np.asarray(anchored["class_probs"])[order]).max()),
        )
    else:
        probs = result.item_probabilities.set_index(["item", "pattern"])["probability"]
        gaps = [
            abs(probs[(item, label)] - p)
            for item, row in zip(spec.item_names, _rows(r["items"]), strict=True)
            for label, p in zip(row["labels"], row["probs"], strict=True)
        ]
        diff["item_params"] = float(max(gaps))
    diff["class_probs"] = float(np.abs(result.class_probs - r_class_probs).max())
    r_levels = np.asarray(r["levels"])
    ours_levels = result.score(responses).to_numpy()[: len(r_levels)]
    diff["levels"] = float(np.abs(ours_levels - r_levels).max())
    return diff


def _rows(items: Any) -> list[Any]:
    return list(items.values()) if isinstance(items, dict) else list(items)


def anchor(name: str, case: dict[str, Any]) -> list[list[float]]:
    """flexpydcm's GDM slopes as CDM's ``a.constraint`` (item, dimension, category, value)."""
    result = our_fit(name, case)
    spec, _ = case_data(case)
    rows = []
    for j, item in enumerate(spec.item_names):
        slopes = result.parameters.loc[result.parameters["item"] == item, "estimate"].to_numpy()
        for slope, k in zip(slopes[1:], np.flatnonzero(spec.q_matrix[j]), strict=True):
            rows.append([j + 1, int(k) + 1, 1, float(slope)])
    return rows


def run_r(cases: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """Fit every case with GDINA or CDM; return their versions and the results.

    GDM cases are also fitted with the slopes fixed at flexpydcm's estimates (``anchored``).
    """
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "cases.json").write_text(
            json.dumps(
                [
                    {
                        "name": name,
                        **case,
                        **({"anchor": anchor(name, case)} if case["model"] == "GDM" else {}),
                    }
                    for name, case in cases.items()
                ]
            )
        )
        (tmp / "fit.R").write_text(FIT_SCRIPT)
        fitted = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True
        )
        if fitted.returncode:
            raise RuntimeError(fitted.stderr[-2000:])
        gdina, cdm = fitted.stdout.split()[-2:]
        return f"GDINA {gdina}, CDM {cdm}", json.loads((tmp / "out.json").read_text())


def multi_start(reference: dict[str, Any], cases: dict[str, Any]) -> None:
    """Print the multi-start fit of every GDM case against the default start and CDM."""
    method = EM(
        tol=1e-10, max_iter=200000, probability_bound=1e-10, n_starts=50, seed=1, n_refine=3
    )
    print(f"{'case':17s} {'multi':>12s} {'default':>12s} {'CDM':>12s}  refined maxima")
    for name in (*GDM_CASES, "gdm_misspecified"):
        spec, responses = case_data(cases[name])
        result = fit(spec, responses, method=method, se=None)
        assert result.starts is not None
        maxima = sorted({round(v, 3) for v in result.starts["loglik"].dropna()}, reverse=True)
        print(
            f"{name:17s} {result.loglik:12.3f} {our_fit(name, cases[name]).loglik:12.3f} "
            f"{reference[name]['loglik']:12.3f}  {maxima}"
        )


def main(
    *, write_reference: bool = False, from_reference: bool = False, multi: bool = False
) -> None:
    """Fit every case with flexpydcm and R and print the differences.

    ``from_reference`` reuses the R results of the reference file instead of running R (the
    GDM fits take a while).
    """
    if from_reference:
        saved = json.loads(REFERENCE_PATH.read_text())
        data, version, reference = saved["data"], saved["versions"], saved["results"]
    else:
        data = simulate_data()
        version, reference = run_r(build_cases(data))
    cases = build_cases(data)
    if write_reference:
        REFERENCE_PATH.write_text(
            json.dumps({"versions": version, "data": data, "results": reference})
        )
        print(f"wrote {REFERENCE_PATH}")
    print(version)
    print(
        f"{'case':17s} {'loglik':>12s} {'npar':>7s} {'dLL':>9s} {'items':>8s} "
        f"{'classes':>8s} {'levels':>8s} {'R LL':>8s} {'stat.':>8s} {'grad':>8s} "
        f"{'anchor':>8s} {'R iter':>6s}"
    )
    for name in CASES:
        r = reference[name]
        result = our_fit(name, cases[name])
        diff = differences(name, r, cases[name])
        extra = (
            f"{diff['r_loglik']:+8.1e} {diff['stationary']:+8.1e} {diff['gradient']:8.1e} "
            f"{diff['anchor']:8.1e}"
            if "r_loglik" in diff
            else " " * 35
        )
        print(
            f"{name:17s} {result.loglik:12.4f} {result.n_params:>3d}/{r['npar']:<3d} "
            f"{diff['loglik']:+9.1e} {diff['item_params']:8.1e} {diff['class_probs']:8.1e} "
            f"{diff['levels']:8.1e} {extra} {r['n_iter']:6d}"
        )
    if multi:
        multi_start(reference, cases)


if __name__ == "__main__":
    main(
        write_reference="--write-reference" in sys.argv,
        from_reference="--from-reference" in sys.argv,
        multi="--multi-start" in sys.argv,
    )

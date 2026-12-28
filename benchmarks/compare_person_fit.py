"""Compare the appropriateness person-fit test with R CDM ``personfit.appropriateness()``.

flexpydcm's estimates (item-by-class and class probabilities) of three fits are passed to CDM,
so both evaluate the same model: the ECPE data with G-DINA, the same with 5% of the responses
set missing, and the fraction subtraction data with DINA. For both types of aberrance
(spuriously high and low) the person log-likelihood function, the estimate of rho, the
likelihood ratio statistic and its p-value are compared.

CDM maximizes by finite-difference Newton steps from rho = 0.4 on [2h, 1 - 2h] and evaluates
the null log-likelihood at rho = h / 2; it is run with h = 1e-6 and a strict convergence
criterion. The person likelihood can have more than one local maximum; for some persons CDM
stops at a stationary point below flexpydcm's maximum (which searches a grid first), and
the estimates are compared only for the persons where both reach the same maximum.
The l_z statistic has no reference implementation in R GDINA or CDM and is not compared.

Run with ``uv run python benchmarks/compare_person_fit.py``; ``--write-reference`` saves the
R results for ``tests/test_person_fit.py``, which then runs without R.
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

from flexpydcm import FitResult  # noqa: E402
from flexpydcm._personfit import EPS, _person_loglik  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from compare_datasets import LOADERS, our_fit  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(CDM); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "cases.json"))
H <- 1e-6
out <- list()
for (name in cases) {
  X <- as.matrix(read.csv(file.path(dir, paste0(name, "_x.csv")), header = FALSE))
  P <- as.matrix(read.csv(file.path(dir, paste0(name, "_p.csv")), header = FALSE))
  pi <- scan(file.path(dir, paste0(name, "_pi.csv")), quiet = TRUE)
  probs <- array(0, dim = c(nrow(P), 2, ncol(P)))
  probs[, 1, ] <- 1 - P
  probs[, 2, ] <- P
  invisible(capture.output(
    f <- personfit.appropriateness(X, probs, pi, h = H, eps = 1e-10, maxiter = 500,
                                   conv = 1e-12, progress = FALSE)))
  pick <- function(r) list(rho = r$rho, ll_rho = r$ll.rho, ll_0 = r$ll.0, x2 = r$T2, p = r$p)
  out[[name]] <- list(high = pick(f$personfit.appr.type1), low = pick(f$personfit.appr.type0))
}
write(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("CDM")), "\n")
"""

H = 1e-6
"""Finite-difference step of CDM (its ``h``)."""
CASES = ("ecpe_gdina", "ecpe_gdina_missing", "fraction_subtraction_dina")
TARGETS = {"high": 1.0, "low": 0.0}
N_SAVED_PERSONS = 300  # the reference keeps the first persons only
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "person_fit.json"


@cache
def case(name: str) -> tuple[FitResult, pd.DataFrame]:
    """The fit and the responses of a case.

    By plain EM, whose estimates CDM took for the reference: the log-likelihoods of the persons
    are compared to 1e-9, closer than two algorithms that stop at ``tol=1e-10`` agree.
    """
    if name == "fraction_subtraction_dina":
        result = our_fit("fraction_subtraction", "DINA", squarem=False)
        return result, LOADERS["fraction_subtraction"]().responses
    result = our_fit("ecpe", "GDINA", squarem=False)
    responses = LOADERS["ecpe"]().responses.astype(float)
    if name == "ecpe_gdina_missing":
        rng = np.random.default_rng(2026)
        responses = responses.mask(rng.random(responses.shape) < 0.05)
    return result, responses


def person_loglik(name: str, kind: str, rho: np.ndarray) -> np.ndarray:
    """flexpydcm's person log-likelihood at given rho values, one per person."""
    result, responses = case(name)
    values = responses.to_numpy()[: len(rho)]
    observed = ~np.isnan(values)
    loglik = jax.vmap(_person_loglik, in_axes=(0, 0, 0, None, None, None))
    return np.asarray(
        loglik(
            jnp.asarray(rho),
            jnp.asarray(np.where(observed, values, 0.0)),
            jnp.asarray(observed.astype(float)),
            jnp.asarray(np.clip(result.item_class_probs, EPS, 1 - EPS)),
            jnp.asarray(np.log(result.class_probs)),
            TARGETS[kind],
        )
    )


SAME_MAXIMUM = 1e-7
"""Persons whose maximized log-likelihoods differ by less than this reach the same maximum."""


def differences(name: str, r: dict[str, Any]) -> dict[str, float]:
    """Differences from CDM for one case, over both types of aberrance.

    ``loglik``: largest difference of the person log-likelihood at CDM's rho and at its null
    value h / 2 (the same function?). ``gap``: smallest difference between flexpydcm's
    maximized log-likelihood and CDM's (never below 0 when flexpydcm's maximum is at least as
    high). ``higher``: share of persons for whom flexpydcm's maximum is higher by
    ``SAME_MAXIMUM`` or more; there CDM stops at a lower stationary point (the person
    likelihood can have more than one local maximum, and CDM starts at rho = 0.4).
    ``rho``, ``x2`` and ``p``: largest differences over the other persons, with flexpydcm's
    null at rho = 0 (CDM's at h / 2).
    """
    result, responses = case(name)
    ours = result.person_fit(responses).iloc[: len(r["high"]["rho"])]
    out = {"loglik": 0.0, "gap": np.inf, "higher": 0.0, "rho": 0.0, "x2": 0.0, "p": 0.0}
    for kind in TARGETS:
        cdm = {key: np.asarray(value, dtype=float) for key, value in r[kind].items()}
        n = len(cdm["rho"])
        rho = ours[f"rho_{kind}"].to_numpy()
        at_null = person_loglik(name, kind, np.full(n, H / 2))
        out["loglik"] = max(
            out["loglik"],
            float(np.abs(person_loglik(name, kind, cdm["rho"]) - cdm["ll_rho"]).max()),
            float(np.abs(at_null - cdm["ll_0"]).max()),
        )
        gap = person_loglik(name, kind, rho) - cdm["ll_rho"]
        out["gap"] = min(out["gap"], float(gap.min()))
        # CDM keeps rho in [2h, 1 - 2h]; there it is at the boundary maximum of flexpydcm.
        clamped = ((rho == 0) & (cdm["rho"] <= 2.001 * H)) | (
            (rho == 1) & (cdm["rho"] >= 1 - 2.001 * H)
        )
        same = (gap < SAME_MAXIMUM) | clamped
        out["higher"] = max(out["higher"], float(1 - same.mean()))
        out["rho"] = max(out["rho"], float(np.abs(rho - cdm["rho"])[same].max()))
        x2 = ours[f"x2_{kind}"].to_numpy()
        out["x2"] = max(out["x2"], float(np.abs(x2 - cdm["x2"])[same].max()))
        p = ours[f"p_{kind}"].to_numpy()
        out["p"] = max(out["p"], float(np.abs(p - cdm["p"])[same].max()))
    return out


def run_r() -> tuple[str, dict[str, Any]]:
    """Run CDM on every case; return its version and the results."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        for name in CASES:
            result, responses = case(name)
            responses.to_csv(tmp / f"{name}_x.csv", header=False, index=False, na_rep="NA")
            np.savetxt(tmp / f"{name}_p.csv", result.item_class_probs, delimiter=",", fmt="%.17g")
            np.savetxt(tmp / f"{name}_pi.csv", result.class_probs, fmt="%.17g")
        (tmp / "cases.json").write_text(json.dumps(list(CASES)))
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        ).stdout.split()[-1]
        return f"CDM {version}", json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Run CDM and print the largest differences of every case."""
    version, reference = run_r()
    print(version)
    print(
        f"{'case':28s} {'loglik':>8s} {'gap':>9s} {'higher':>7s} {'rho':>8s} {'x2':>8s} {'p':>8s}"
    )
    for name in CASES:
        diff = differences(name, reference[name])
        print(
            f"{name:28s} {diff['loglik']:8.1e} {diff['gap']:+9.1e} {diff['higher']:7.1%} "
            f"{diff['rho']:8.1e} {diff['x2']:8.1e} {diff['p']:8.1e}"
        )
    if write_reference:
        saved = {
            "versions": version,
            "h": H,
            "cases": {
                name: {
                    kind: {key: values[:N_SAVED_PERSONS] for key, values in r[kind].items()}
                    for kind in TARGETS
                }
                for name, r in reference.items()
            },
        }
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

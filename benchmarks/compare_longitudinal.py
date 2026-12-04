"""Compare longitudinal (hidden Markov) DCMs at two time points with R TDCM / CDM.

With two time points the hidden Markov model is the transition DCM (TDCM; Madison &
Bradshaw, 2018): its initial and transition probabilities give an unrestricted joint
distribution of the two attribute patterns. R TDCM ``tdcm()`` fits it with ``CDM::gdina`` on
the Q-matrix of both time points over 2K attributes, with the skill space of all joint
patterns and, for measurement invariance, a ``delta.designmatrix`` that repeats the item
parameters of the first time point. ``tdcm()`` keeps CDM's default convergence criteria, so
this benchmark repeats its ``CDM::gdina`` call with tighter ones (``conv.crit = dev.crit =
1e-9``).

Simulated data: 3000 persons, 12 items, 2 attributes; G-DINA (TDCM's default LCDM) with and
without invariance, and DINA with invariance. Compared: the log-likelihood, the number of
parameters, the success probability of every item in every joint class, the joint class
proportions and the posterior mastery probabilities at both time points.

Exact case: the simulated data without invariance (``simulated_noninvariant``). On TDCM's
``data.tdcm01`` (1000 persons, 20 items, 4 attributes, 256 joint classes; G-DINA without
invariance) CDM stops at a lower local maximum: flexpydcm's likelihood at CDM's estimates is
CDM's, CDM's class proportions are an EM fixed point, and flexpydcm's maximum is higher.

With measurement invariance (the simulated data with G-DINA and DINA, and the first two time
points of ``data.tdcm02``, 2500 persons, 10 items, 2 attributes, with DINA), CDM's
``delta.designmatrix`` fit stops below the maximum, and its reported log-likelihood does not
match its own estimates; these cases check that flexpydcm's maximum is higher and that the
gradient of its log-likelihood vanishes there (``grad``).

Run with ``uv run python benchmarks/compare_longitudinal.py``; ``--write-reference`` saves
the data and the R results for ``tests/test_longitudinal.py``, which then runs without R.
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

from flexpydcm import DINA, EM, GDINA, LongitudinalFitResult, Model, fit  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(CDM); library(TDCM); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
d2 <- data.tdcm02
simulated <- fromJSON(file.path(dir, "simulated.json"))
data <- list(
  simulated = list(responses = simulated$responses, q = simulated$q),
  tdcm01 = list(responses = unname(as.matrix(data.tdcm01$data)),
                q = unname(as.matrix(data.tdcm01$q.matrix))),
  tdcm02 = list(responses = unname(as.matrix(d2$data[, 1:20])),
                q = unname(as.matrix(d2$q.matrix))))
write(toJSON(data, matrix = "rowmajor"), file.path(dir, "data.json"))
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
out <- list()
for (case in cases) {
  X <- data[[case$data]]$responses; q <- data[[case$data]]$q
  colnames(X) <- paste("Item", seq_len(ncol(X)))
  K <- ncol(q); J <- nrow(q)
  qnew <- matrix(0, 2 * J, 2 * K)
  qnew[1:J, 1:K] <- q; qnew[J + 1:J, K + 1:K] <- q
  space <- as.matrix(expand.grid(rep(list(0:1), 2 * K)))
  args <- list(data = X, q.matrix = qnew, rule = case$rule, linkfct = "logit", method = "ML",
               skillclasses = space, reduced.skillspace = FALSE, progress = FALSE,
               conv.crit = 1e-9, dev.crit = 1e-9, maxit = 20000)
  if (case$invariant) {
    m0 <- suppressWarnings(do.call(CDM::gdina, modifyList(args, list(maxit = 1))))
    n0 <- nrow(m0$coef) / 2
    args$delta.designmatrix <- rbind(diag(n0), diag(n0))
  }
  f <- suppressWarnings(do.call(CDM::gdina, args))
  irf <- IRT.irfprob(f)
  out[[case$name]] <- list(
    loglik = f$loglike, npar = f$Npars, n_iter = f$iter,
    patterns = unname(space), class_probs = unname(f$attribute.patt[, 1]),
    irf = unname(irf[, 2, ]),
    mastery = unname(f$posterior %*% space))
}
write(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("CDM")), as.character(packageVersion("TDCM")), "\n")
"""

CASES = {
    "simulated_invariant": ("simulated", "GDINA", True),
    "simulated_noninvariant": ("simulated", "GDINA", False),
    "simulated_dina": ("simulated", "DINA", True),
    "tdcm01_noninvariant": ("tdcm01", "GDINA", False),
    "tdcm02_dina": ("tdcm02", "DINA", True),
}
"""Case name: (data set, item model, measurement invariance)."""
EXACT_CASES = ("simulated_noninvariant",)
"""Cases where CDM reaches the same maximum."""
LOCAL_MAXIMUM_CASES = ("tdcm01_noninvariant",)
"""Cases where CDM stops at a lower local maximum of the same likelihood (an EM fixed point)."""
INVARIANT_CASES = ("simulated_invariant", "simulated_dina", "tdcm02_dina")
"""Cases with measurement invariance, where CDM's ``delta.designmatrix`` fit stops below the
maximum and its reported log-likelihood does not match its estimates."""
SIMULATED_Q = [
    [1, 0],
    [0, 1],
    [1, 1],
    [1, 0],
    [0, 1],
    [1, 1],
    [1, 0],
    [0, 1],
    [1, 0],
    [0, 1],
    [1, 1],
    [1, 1],
]


def simulated_data() -> dict[str, Any]:
    """Two time points of 12 G-DINA items over 2 attributes; 3000 persons who learn.

    Success probabilities 0.15 (no required attribute), 0.5 (some) and 0.88 (all); initial
    class proportions (0.45, 0.2, 0.2, 0.15) for the patterns 00, 10, 01, 11, and transitions
    that mostly stay or gain attributes.
    """
    rng = np.random.default_rng(11)
    q = np.asarray(SIMULATED_Q)
    patterns = attribute_patterns(2)
    initial = np.array([0.45, 0.2, 0.2, 0.15])
    transition = np.array(
        [
            [0.5, 0.2, 0.2, 0.1],
            [0.05, 0.6, 0.05, 0.3],
            [0.05, 0.05, 0.6, 0.3],
            [0.02, 0.04, 0.04, 0.9],
        ]
    )
    n_persons = 3000
    first = rng.choice(4, n_persons, p=initial)
    second = (rng.random(n_persons)[:, None] > np.cumsum(transition[first], axis=1)).sum(axis=1)
    blocks = []
    for classes in (first, second):
        mastered = patterns[classes] @ q.T
        probs = np.where(mastered == q.sum(axis=1), 0.88, np.where(mastered > 0, 0.5, 0.15))
        blocks.append((rng.random(probs.shape) < probs).astype(int))
    return {"responses": np.hstack(blocks).tolist(), "q": q.tolist()}


N_SAVED_PERSONS = 300  # the reference keeps the mastery of the first persons only
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "longitudinal.json"


@cache
def _data_cache(text: str) -> tuple[np.ndarray, np.ndarray]:
    data = json.loads(text)
    responses = np.array(
        [[float(c) for c in row] if isinstance(row, str) else row for row in data["responses"]],
        dtype=float,
    )
    return responses, np.asarray(data["q"], dtype=int)


def case_data(name: str, data: dict[str, Any]) -> tuple[Model, pd.DataFrame]:
    """Model specification and responses of a case."""
    source, rule, invariant = CASES[name]
    responses, q = _data_cache(json.dumps(data[source]))
    item_model = GDINA() if rule == "GDINA" else DINA()
    spec = Model.uniform(item_model, q_matrix=q).longitudinal(times=2, invariant=invariant)
    return spec, pd.DataFrame(responses, columns=list(spec.response_items))


_fits: dict[str, LongitudinalFitResult] = {}


def our_fit(name: str, data: dict[str, Any], *, se: bool = False) -> LongitudinalFitResult:
    """flexpydcm's fit of a case."""
    if name not in _fits:
        spec, responses = case_data(name, data)
        _fits[name] = fit(  # type: ignore[assignment]
            spec, responses, method=EM(tol=1e-10, max_iter=20000), se="hessian" if se else None
        )
    return _fits[name]


def full_irf(r: dict[str, Any], K: int, J: int) -> np.ndarray:
    """CDM's success probabilities of every item in every joint class, shape (2J, L^2).

    The reference stores them per item and pattern of the item's time point (``irf_by_pattern``,
    shape (2J, L)); they do not depend on the pattern of the other time point.
    """
    if "irf" in r:
        return np.asarray(r["irf"])
    patterns = attribute_patterns(K)
    r_patterns = np.asarray(r["patterns"])
    by_pattern = np.asarray(r["irf_by_pattern"])
    rows = []
    for i in range(2 * J):
        t = i // J
        index = [
            int(np.flatnonzero((patterns == row).all(axis=1))[0])
            for row in r_patterns[:, t * K : (t + 1) * K]
        ]
        rows.append(by_pattern[i, index])
    return np.vstack(rows)


def max_gradient(name: str, data: dict[str, Any]) -> float:
    """Largest absolute gradient of flexpydcm's log-likelihood at its estimate.

    The gradient is taken over the free parameters (item parameters and the log-odds of the
    initial and transition probabilities); it vanishes at a maximum in the interior.
    """
    from flexpydcm import _core
    from flexpydcm._data import prepare_responses
    from flexpydcm._longitudinal import _Parameterization, build_problem

    result = our_fit(name, data)
    spec, responses = case_data(name, data)
    values, observed, _ = prepare_responses(spec, responses)
    design = result._design
    problem = build_problem(spec, design, values, observed)
    with np.errstate(divide="ignore"):
        log_initial = np.log(result.initial_probs)
        log_transition = np.log(np.maximum(result.transition_probs, 1e-300))
    parameterization = _Parameterization(
        mask=design.mask,
        initial_reference=int(np.argmax(log_initial)),
        transition_reference=np.argmax(log_transition, axis=2),
    )
    padded = np.zeros(design.mask.shape)
    padded[design.mask] = result.parameters["estimate"].to_numpy()
    theta = parameterization.pack(padded, log_initial, log_transition)

    def loglik(point: jax.Array) -> jax.Array:
        return _core.hmm_person_logliks(*parameterization.unpack(point), problem, 0.0).sum()

    return float(np.abs(np.asarray(jax.grad(loglik)(jax.numpy.asarray(theta)))).max())


def differences(name: str, r: dict[str, Any], data: dict[str, Any]) -> dict[str, float]:
    """Largest absolute differences from CDM for one case (``loglik`` is signed).

    ``r_loglik`` is the log-likelihood of flexpydcm's model at CDM's estimates minus CDM's
    log-likelihood, and ``r_fixed_point`` the change of CDM's joint class proportions in one
    EM step from its estimates (0 at an EM fixed point).
    """
    result = our_fit(name, data)
    spec, responses = case_data(name, data)
    K, J = spec.n_attributes, len(spec.items)
    patterns = attribute_patterns(K)
    r_patterns = np.asarray(r["patterns"])

    def index(rows: np.ndarray) -> np.ndarray:
        return np.array([int(np.flatnonzero((patterns == row).all(axis=1))[0]) for row in rows])

    first, second = index(r_patterns[:, :K]), index(r_patterns[:, K:])
    joint = result.initial_probs[:, None] * result.transition_probs[0]
    # CDM's items are those of time 1, then time 2; ours are design rows (shared or per time)
    irf = full_irf(r, K, J)
    ours = np.vstack(
        [
            result.item_class_probs[j if spec.invariant else t * J + j][classes]
            for t, classes in enumerate((first, second))
            for j in range(J)
        ]
    )
    r_mastery = np.asarray(r["mastery"])
    mastery = result.score(responses).to_numpy()[: len(r_mastery)]
    values = responses.to_numpy()
    with np.errstate(divide="ignore"):
        log_joint = values @ np.log(irf) + (1 - values) @ np.log1p(-irf) + np.log(r["class_probs"])
    posterior = np.exp(log_joint - np.logaddexp.reduce(log_joint, axis=1, keepdims=True))
    return {
        "loglik": result.loglik - r["loglik"],
        "r_loglik": float(np.logaddexp.reduce(log_joint, axis=1).sum()) - r["loglik"],
        "r_fixed_point": float(np.abs(posterior.mean(axis=0) - r["class_probs"]).max()),
        "item_probs": float(np.abs(ours - irf).max()),
        "class_probs": float(np.abs(joint[first, second] - np.asarray(r["class_probs"])).max()),
        "mastery": float(np.abs(mastery - r_mastery).max()),
    }


def run_r() -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Fit every case with CDM; return the versions, the data and the results."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "cases.json").write_text(
            json.dumps(
                [
                    {"name": name, "data": source, "rule": rule, "invariant": invariant}
                    for name, (source, rule, invariant) in CASES.items()
                ]
            )
        )
        (tmp / "simulated.json").write_text(json.dumps(simulated_data()))
        (tmp / "fit.R").write_text(R_SCRIPT)
        fitted = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True
        )
        if fitted.returncode:
            raise RuntimeError(fitted.stderr[-2000:])
        cdm, tdcm = fitted.stdout.split()[-2:]
        data = json.loads((tmp / "data.json").read_text())
        return f"CDM {cdm}, TDCM {tdcm}", data, json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Fit every case with flexpydcm and CDM and print the differences."""
    version, data, reference = run_r()
    print(version)
    print(
        f"{'case':22s} {'loglik':>12s} {'npar':>7s} {'dLL':>9s} {'items':>8s} "
        f"{'classes':>8s} {'mastery':>8s} {'R LL':>8s} {'R fixed':>8s} {'grad':>8s} "
        f"{'R iter':>6s}"
    )
    for name in CASES:
        r = reference[name]
        result = our_fit(name, data)
        diff = differences(name, r, data)
        print(
            f"{name:22s} {result.loglik:12.4f} {result.n_params:>3d}/{r['npar']:<3d} "
            f"{diff['loglik']:+9.1e} {diff['item_probs']:8.1e} {diff['class_probs']:8.1e} "
            f"{diff['mastery']:8.1e} {diff['r_loglik']:+8.1e} {diff['r_fixed_point']:8.1e} "
            f"{max_gradient(name, data):8.1e} {r['n_iter']:6d}"
        )
    if write_reference:
        for name, r in reference.items():
            r["mastery"] = r["mastery"][:N_SAVED_PERSONS]
            K = len(data[CASES[name][0]]["q"][0])
            irf, patterns = np.asarray(r.pop("irf")), np.asarray(r["patterns"])
            J = irf.shape[0] // 2
            first = [  # one joint class for every pattern of the item's time point
                [
                    int(np.flatnonzero((patterns[:, t * K : (t + 1) * K] == row).all(axis=1))[0])
                    for row in attribute_patterns(K)
                ]
                for t in range(2)
            ]
            r["irf_by_pattern"] = [irf[i, first[i // J]].tolist() for i in range(2 * J)]
        for source in data.values():
            source["responses"] = ["".join(str(int(x)) for x in row) for row in source["responses"]]
        REFERENCE_PATH.write_text(
            json.dumps({"versions": version, "data": data, "cases": reference})
        )
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

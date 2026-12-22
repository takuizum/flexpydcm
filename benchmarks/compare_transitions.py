"""Compare restricted transitions of longitudinal DCMs with R (issue #99).

Two references:

* **No forgetting, two time points, R CDM.** With two time points the hidden Markov model is
  an unrestricted joint distribution of the two patterns. R TDCM's ``tdcm(..., forget.att =)``
  fits ``CDM::gdina`` over 2K attributes with ``skillclasses`` that leave out the joint patterns
  with :math:`\\alpha_{k1} = 1, \\alpha_{k2} = 0`; that is the hidden Markov model with
  structural zeros. This benchmark makes the same call with tighter convergence criteria, on
  G-DINA items without measurement invariance (the case where CDM reaches the maximum; see
  ``compare_longitudinal.py``). Cases ``cdm_nf_a1`` (attribute A1 cannot be lost) and
  ``cdm_nf_all``.
* **Independent and homogeneous transitions, three time points, R ``optim``.** CDM's reduced
  skill space is fitted by weighted least squares, not by maximum likelihood, and no R package
  fits these hidden Markov models. The R script writes the marginal log-likelihood itself
  (forward algorithm on the log scale, DINA items with a free logit with and without the
  required attributes, invariant over time) and maximises it with ``optim`` (BFGS) from two
  starts: flexpydcm's estimates and a fixed default. Standard errors come from ``optimHess``;
  for the learning and forgetting probabilities and the probabilities of the items without
  the required attributes by the delta method. Cases ``indep``, ``indep_nf_a1``, ``homog``,
  ``homog_indep_nf_all`` and ``nf_all``.

Run with ``uv run python benchmarks/compare_transitions.py``; ``--write-reference`` saves the
data and the R results for ``tests/test_transitions.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flexpydcm import DINA, EM, GDINA, LongitudinalFitResult, Model, fit  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402

REFERENCE = Path(__file__).parents[1] / "tests" / "reference" / "transitions.json"
METHOD = EM(tol=1e-10, max_iter=20000, n_starts=5, seed=1)
Q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]])

CDM_CASES = {"cdm_nf_a1": ["A1"], "cdm_nf_all": ["A1", "A2"]}
OPTIM_CASES: dict[str, dict[str, Any]] = {
    "indep": {"transitions": "independent"},
    "indep_nf_a1": {"transitions": "independent", "no_forgetting": ["A1"]},
    "homog": {"homogeneous": True},
    "homog_indep_nf_all": {
        "transitions": "independent",
        "homogeneous": True,
        "no_forgetting": True,
    },
    "nf_all": {"no_forgetting": True},
}

R_SCRIPT = r"""
suppressMessages({library(CDM); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
input <- fromJSON(file.path(dir, "input.json"), simplifyVector = FALSE)
mat <- function(x) do.call(rbind, lapply(x, function(r) as.numeric(unlist(r))))
out <- list()

# CDM: two time points, joint skill space without forgotten attributes.
for (case in input$cdm) {
  X <- mat(case$X); q <- mat(case$q)
  colnames(X) <- paste("Item", seq_len(ncol(X)))
  K <- ncol(q); J <- nrow(q)
  qnew <- matrix(0, 2 * J, 2 * K)
  qnew[1:J, 1:K] <- q; qnew[J + 1:J, K + 1:K] <- q
  space <- as.matrix(expand.grid(rep(list(0:1), 2 * K)))
  keep <- rep(TRUE, nrow(space))
  for (k in unlist(case$no_forgetting)) keep <- keep & !(space[, k] == 1 & space[, K + k] == 0)
  space <- space[keep, , drop = FALSE]
  args <- list(data = X, q.matrix = qnew, rule = "GDINA", linkfct = "logit", method = "ML",
               skillclasses = space, reduced.skillspace = FALSE, progress = FALSE,
               conv.crit = 1e-10, dev.crit = 1e-10, maxit = 50000)
  summarise <- function(f) list(
    loglik = f$loglike, n_params = f$Npars, n_iter = f$iter, patterns = unname(space),
    class_probs = unname(f$attribute.patt[, 1]), irf = unname(IRT.irfprob(f)[, 2, ]))
  # Start from flexpydcm's estimates: item parameters on CDM's design over the rows of Aj
  # (patterns of the required attributes) and the joint class proportions.
  base <- suppressWarnings(do.call(CDM::gdina, modifyList(args, list(maxit = 1))))
  ours <- mat(case$item_probs); pat <- mat(case$patterns)
  initial <- unlist(case$initial); tau <- mat(case$transition)
  index <- function(p) which(apply(pat, 1, function(r) all(r == p)))
  init <- args
  init$delta.init <- lapply(seq_len(2 * J), function(j) {
    A <- base$Aj[[j]]; req <- which(qnew[j, ] > 0); t <- if (j <= J) 1 else 2
    p <- apply(A, 1, function(a) {
      full <- rep(0, 2 * K); full[req] <- a
      ours[j, index(full[(t - 1) * K + 1:K])]
    })
    as.vector(qr.solve(base$Mj[[j]][[1]], qlogis(p)))
  })
  init$attr.prob.init <- apply(space, 1, function(s)
    initial[index(s[1:K])] * tau[index(s[1:K]), index(s[K + 1:K])])
  out[[case$name]] <- list(
    default = summarise(suppressWarnings(do.call(CDM::gdina, args))),
    from_flexpydcm = summarise(suppressWarnings(do.call(CDM::gdina, init))))
}

# optim: the hidden Markov model written out.
lse_rows <- function(a) { m <- apply(a, 1, max); m + log(rowSums(exp(a - m))) }
for (case in input$optim) {
  X <- mat(case$X)                 # N x (T * J), time-major columns
  eta <- mat(case$eta)             # J x L, 1 when the item's attributes are mastered
  pat <- mat(case$patterns)        # L x K
  J <- nrow(eta); L <- ncol(eta); K <- ncol(pat); TT <- case$n_times; N <- nrow(X)
  can_forget <- as.logical(unlist(case$can_forget))
  nb <- if (case$homogeneous) 1 else TT - 1
  allowed <- matrix(TRUE, L, L)
  for (k in which(!can_forget)) allowed <- allowed & !outer(pat[, k] == 1, pat[, k] == 0)
  n_trans <- if (case$kind == "independent") nb * (K + sum(can_forget)) else
    nb * sum(rowSums(allowed) - 1)
  unpack <- function(par) {
    a <- par[1:J]; b <- par[J + 1:J]; off <- 2 * J
    P <- plogis(a * (1 - eta) + b * eta)
    init <- c(0, par[off + 1:(L - 1)]); off <- off + L - 1
    linit <- init - log(sum(exp(init)))
    v <- par[off + seq_len(n_trans)]; i <- 0; blocks <- list()
    for (t in 1:nb) {
      if (case$kind == "independent") {
        learn <- plogis(v[i + 1:K]); i <- i + K
        forget <- rep(0, K); forget[can_forget] <- plogis(v[i + seq_len(sum(can_forget))])
        i <- i + sum(can_forget)
        tau <- matrix(1, L, L)
        for (k in 1:K) {
          step <- rbind(c(1 - learn[k], learn[k]), c(forget[k], 1 - forget[k]))
          tau <- tau * step[pat[, k] + 1, pat[, k] + 1]
        }
        blocks[[t]] <- log(tau)
      } else {
        lt <- matrix(-Inf, L, L)
        for (c in 1:L) {
          d <- which(allowed[c, ]); row <- c(0, v[i + seq_len(length(d) - 1)])
          i <- i + length(d) - 1
          lt[c, d] <- row - log(sum(exp(row)))
        }
        blocks[[t]] <- lt
      }
    }
    if (case$homogeneous) blocks <- rep(blocks, TT - 1)
    list(P = P, linit = linit, ltau = blocks)
  }
  loglik <- function(par) {
    u <- unpack(par)
    emis <- function(t) {
      x <- X[, (t - 1) * J + 1:J]
      x %*% log(u$P) + (1 - x) %*% log(1 - u$P)
    }
    alpha <- emis(1) + matrix(u$linit, N, L, byrow = TRUE)
    for (t in 2:TT) {
      m <- apply(alpha, 1, max)
      alpha <- log(exp(alpha - m) %*% exp(u$ltau[[t - 1]])) + m + emis(t)
    }
    sum(lse_rows(alpha))
  }
  n_par <- 2 * J + L - 1 + n_trans
  starts <- list(from_flexpydcm = unlist(case$start),
                 default = c(rep(-1.4, J), rep(1.4, J), rep(0, n_par - 2 * J)))
  res <- list()
  for (s in names(starts)) {
    opt <- optim(starts[[s]], loglik, method = "BFGS",
                 control = list(fnscale = -1, reltol = 1e-15, maxit = 10000))
    u <- unpack(opt$par)
    H <- optimHess(opt$par, function(p) -loglik(p))
    sd <- tryCatch(sqrt(diag(solve(H))), error = function(e) rep(NA_real_, length(opt$par)))
    p0 <- u$P[cbind(1:J, apply(eta, 1, function(e) which(e == 0)[1]))]
    p1 <- u$P[cbind(1:J, apply(eta, 1, function(e) which(e == 1)[1]))]
    entry <- list(loglik = opt$value, n_params = n_par, convergence = opt$convergence,
                  p0 = p0, p1 = p1, se_p0 = p0 * (1 - p0) * sd[1:J],
                  initial = exp(u$linit),
                  transition = lapply(u$ltau, function(m) unname(exp(m))))
    if (case$kind == "independent") {
      off <- 2 * J + L - 1; learn <- c(); forget <- c(); se_l <- c(); se_f <- c()
      for (t in 1:nb) {
        l <- plogis(opt$par[off + 1:K]); learn <- c(learn, l)
        se_l <- c(se_l, l * (1 - l) * sd[off + 1:K]); off <- off + K
        f <- rep(0, K); sf <- rep(NA, K)
        nf <- sum(can_forget)
        f[can_forget] <- plogis(opt$par[off + seq_len(nf)])
        sf[can_forget] <- f[can_forget] * (1 - f[can_forget]) * sd[off + seq_len(nf)]
        off <- off + nf
        forget <- c(forget, f); se_f <- c(se_f, sf)
      }
      entry$learn <- learn; entry$forget <- forget; entry$se_learn <- se_l; entry$se_forget <- se_f
    }
    res[[s]] <- entry
  }
  out[[case$name]] <- res
}
write(toJSON(out, digits = NA, auto_unbox = TRUE, na = "null"), file.path(dir, "out.json"))
cat(as.character(packageVersion("CDM")), "\n")
"""


def _simulate(n_persons: int, n_times: int, rng: np.random.Generator) -> np.ndarray:
    """Responses to the 9 items of ``Q`` (DINA with noise 0.15) at every time point.

    The persons start from (0.45, 0.2, 0.2, 0.15) over the patterns 00, 10, 01, 11; A1 is
    learned with probability 0.3 and lost with 0.05, A2 learned with 0.25 and lost with 0.1
    (so that the models without forgetting are restrictions, not the truth).
    """
    patterns = attribute_patterns(2)
    classes = rng.choice(4, n_persons, p=[0.45, 0.2, 0.2, 0.15])
    blocks = []
    for t in range(n_times):
        if t:
            current = patterns[classes].copy()
            learn = rng.random((n_persons, 2)) < np.array([0.3, 0.25])
            lose = rng.random((n_persons, 2)) < np.array([0.05, 0.1])
            current = np.where(current == 0, learn, ~lose).astype(int)
            classes = np.array(
                [int(np.flatnonzero((patterns == row).all(1))[0]) for row in current]
            )
        mastered = (patterns[classes] @ Q.T) == Q.sum(axis=1)
        blocks.append((rng.random(mastered.shape) < np.where(mastered, 0.85, 0.15)).astype(int))
    return np.hstack(blocks)


def build_cases() -> dict[str, Any]:
    rng = np.random.default_rng(99)
    two = _simulate(1500, 2, rng)
    three = _simulate(1200, 3, rng)
    return {"two": two.tolist(), "three": three.tolist()}


def load_data(stored: dict[str, list[str]]) -> dict[str, list[list[int]]]:
    """Responses of the reference, stored as one string of 0/1 per person."""
    return {key: [[int(x) for x in row] for row in rows] for key, rows in stored.items()}


def cdm_model(no_forgetting: list[str]) -> Model:
    spec = Model.uniform(GDINA(), q_matrix=Q)
    return spec.longitudinal(times=2, invariant=False, no_forgetting=no_forgetting)


def optim_model(options: dict[str, Any]) -> Model:
    return Model.uniform(DINA(), q_matrix=Q).longitudinal(times=3, **options)


def fit_case(spec: Model, X: Any) -> LongitudinalFitResult:
    data = pd.DataFrame(np.asarray(X, dtype=float), columns=list(spec.response_items))
    return fit(spec, data, method=METHOD, se="hessian")  # type: ignore[return-value]


def _class_index(rows: np.ndarray) -> np.ndarray:
    patterns = attribute_patterns(2)
    return np.array([int(np.flatnonzero((patterns == row).all(1))[0]) for row in rows])


def cdm_differences(result: LongitudinalFitResult, r: dict[str, Any]) -> dict[str, float]:
    joint_patterns = np.asarray(r["patterns"])
    first, second = _class_index(joint_patterns[:, :2]), _class_index(joint_patterns[:, 2:])
    joint = result.initial_probs[:, None] * result.transition_probs[0]
    J = len(Q)
    ours = np.vstack(
        [
            result.item_class_probs[t * J + j][classes]
            for t, classes in enumerate((first, second))
            for j in range(J)
        ]
    )
    return {
        "loglik": abs(result.loglik - r["loglik"]),
        "class_probs": float(np.abs(joint[first, second] - np.asarray(r["class_probs"])).max()),
        "items": float(np.abs(ours - np.asarray(r["irf"])).max()),
        "left_out": float(
            joint[np.ones((4, 4), dtype=bool) & ~_allowed_pairs(first, second)].sum()
        ),
    }


def _allowed_pairs(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    allowed = np.zeros((4, 4), dtype=bool)
    allowed[first, second] = True
    return allowed


def _eta() -> np.ndarray:
    patterns = attribute_patterns(2)
    return ((patterns @ Q.T) == Q.sum(axis=1)).T.astype(int)  # (J, L)


def optim_payload(name: str, spec: Model, result: LongitudinalFitResult, X: Any) -> dict[str, Any]:
    eta = _eta()
    J = len(Q)
    probs = result.item_class_probs
    p0 = np.array([probs[j, np.flatnonzero(eta[j] == 0)[0]] for j in range(J)])
    p1 = np.array([probs[j, np.flatnonzero(eta[j] == 1)[0]] for j in range(J)])
    logit = lambda p: np.log(p) - np.log1p(-p)  # noqa: E731
    initial = np.log(result.initial_probs)
    start = [*logit(p0), *logit(p1), *(initial[1:] - initial[0])]
    structure_allowed = _structure(spec)
    nb = 1 if spec.homogeneous else 2
    if spec.transition_kind == "independent":
        table = result.attribute_transition_params
        assert table is not None
        for t in range(nb):
            rows = table.iloc[t * 4 : (t + 1) * 4]
            start += list(logit(rows["estimate"].to_numpy()[:2]))
            forget = rows["estimate"].to_numpy()[2:]
            start += [logit(f) for f, keep in zip(forget, _can_forget(spec), strict=True) if keep]
    else:
        tau = result.transition_probs
        for t in range(nb):
            for c in range(4):
                d = np.flatnonzero(structure_allowed[c])
                row = np.log(tau[t, c, d])
                start += list(row[1:] - row[0])
    return {
        "name": name,
        "X": X,
        "eta": eta.tolist(),
        "patterns": attribute_patterns(2).tolist(),
        "n_times": 3,
        "kind": spec.transition_kind,
        "homogeneous": spec.homogeneous,
        "can_forget": _can_forget(spec).tolist(),
        "start": [float(v) for v in start],
    }


def _can_forget(spec: Model) -> np.ndarray:
    return np.array([name not in spec.no_forgetting for name in spec.attribute_names])


def _structure(spec: Model) -> np.ndarray:
    patterns = attribute_patterns(2)
    lost = (patterns[:, None, :] == 1) & (patterns[None, :, :] == 0)
    return ~(lost & ~_can_forget(spec)).any(axis=2)


def optim_differences(
    spec: Model, result: LongitudinalFitResult, r: dict[str, Any]
) -> dict[str, float]:
    eta = _eta()
    J = len(Q)
    probs = result.item_class_probs
    p0 = np.array([probs[j, np.flatnonzero(eta[j] == 0)[0]] for j in range(J)])
    p1 = np.array([probs[j, np.flatnonzero(eta[j] == 1)[0]] for j in range(J)])
    table = result.parameters
    se_p0 = table[table["param"] == "intercept"]["se"].to_numpy()
    diff = {
        "loglik": abs(result.loglik - r["loglik"]),
        "items": float(max(np.abs(p0 - r["p0"]).max(), np.abs(p1 - r["p1"]).max())),
        "initial": float(np.abs(result.initial_probs - np.asarray(r["initial"])).max()),
        "transition": float(np.abs(result.transition_probs - np.asarray(r["transition"])).max()),
        "se_items": float(np.abs(se_p0 - np.asarray(r["se_p0"], dtype=float)).max()),
        "n_params": float(result.n_params - r["n_params"]),
    }
    if spec.transition_kind == "independent":
        params = result.attribute_transition_params
        assert params is not None
        nb = 1 if spec.homogeneous else 2
        learn = np.concatenate([params.iloc[t * 4 : t * 4 + 2]["estimate"] for t in range(nb)])
        forget = np.concatenate([params.iloc[t * 4 + 2 : t * 4 + 4]["estimate"] for t in range(nb)])
        se = np.concatenate([params.iloc[t * 4 : t * 4 + 4]["se"] for t in range(nb)]).astype(float)
        theirs = np.concatenate(  # null (NaN) where R fixed the forgetting at 0
            [
                np.r_[
                    r["se_learn"][2 * t : 2 * t + 2],
                    np.asarray(r["se_forget"][2 * t : 2 * t + 2], dtype=float),
                ]
                for t in range(nb)
            ]
        ).astype(float)
        diff["attribute_probs"] = float(
            max(np.abs(learn - r["learn"]).max(), np.abs(forget - r["forget"]).max())
        )
        diff["se_attribute_probs"] = float(np.max(np.abs(se - theirs)[~np.isnan(se)]))
    return diff


def run_r(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "input.json").write_text(json.dumps(payload))
        (tmp / "fit.R").write_text(R_SCRIPT)
        run = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True
        )
        if run.returncode:
            raise RuntimeError(run.stderr[-3000:])
        return run.stdout.strip().splitlines()[-1], json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    data = build_cases()
    cdm_fits = {name: fit_case(cdm_model(nf), data["two"]) for name, nf in CDM_CASES.items()}
    optim_specs = {name: optim_model(options) for name, options in OPTIM_CASES.items()}
    optim_fits = {name: fit_case(spec, data["three"]) for name, spec in optim_specs.items()}
    payload = {
        "cdm": [
            {
                "name": name,
                "X": data["two"],
                "q": Q.tolist(),
                "no_forgetting": [int(a[1]) for a in nf],
                "item_probs": cdm_fits[name].item_class_probs.tolist(),
                "patterns": attribute_patterns(2).tolist(),
                "initial": cdm_fits[name].initial_probs.tolist(),
                "transition": cdm_fits[name].transition_probs[0].tolist(),
            }
            for name, nf in CDM_CASES.items()
        ],
        "optim": [
            optim_payload(name, optim_specs[name], optim_fits[name], data["three"])
            for name in OPTIM_CASES
        ],
    }
    version, theirs = run_r(payload)
    print(f"CDM {version}")
    for name, result in cdm_fits.items():
        for start, r in theirs[name].items():
            diff = cdm_differences(result, r)
            print(
                f"{name:<20} {start:<15} LL {result.loglik:.4f} CDM {r['loglik']:.4f}  "
                + "  ".join(f"{k} {v:.1e}" for k, v in diff.items())
                + f"  n_params {result.n_params}/{r['n_params']}  CDM iter {r['n_iter']}"
            )
    for name, result in optim_fits.items():
        for start, r in theirs[name].items():
            diff = optim_differences(optim_specs[name], result, r)
            print(
                f"{name:<20} {start:<15} LL {result.loglik:.4f} R {r['loglik']:.4f}  "
                + "  ".join(f"{k} {v:.1e}" for k, v in diff.items())
                + f"  conv {r['convergence']}"
            )
    if write_reference:
        REFERENCE.write_text(
            json.dumps(
                {
                    "CDM": version,
                    "data": {
                        key: ["".join(str(x) for x in row) for row in rows]
                        for key, rows in data.items()
                    },
                    "results": theirs,
                }
            )
            + "\n"
        )
        print(f"wrote {REFERENCE}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

"""Compare Q-matrix validation of sequential models with R GDINA ``Qval()``.

The data are GDINA's ``sim21seqDINA`` (see ``compare_sequential.py``; 40 steps, 5 attributes),
fitted with the sequential G-DINA model. Cases: the Q-matrix the data were simulated with
(``true``), the same with 5% of the responses set missing (``missing``), and a Q-matrix in
which the q-vectors of three steps are wrong (``wrong``: an extra attribute and two missing
ones). For every case

- the variances and the PVAF of the 31 candidate q-vectors of every step and the suggested
  Q-matrix are compared with ``Qval(method = "PVAF")``, and
- the suggested Q-matrix of the stepwise Wald method with ``Qval(method = "wald")``, together
  with the p-values of the first step of every row (adding each attribute to the one with the
  largest PVAF), computed in R with GDINA's own functions as in ``Qval_wald()``,

both with flexpydcm's functions evaluated at GDINA's estimates (its processing functions
``LCpf.parm`` and class proportions) and from flexpydcm's own fit.

Run with ``uv run python benchmarks/compare_sequential_q_validation.py``;
``--write-reference`` saves the R results for ``tests/test_sequential_q_validation.py``, which
then runs without R (the data are in ``tests/reference/sequential.json``).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).parent))
from compare_sequential import load, missing_mask  # noqa: E402

from flexpydcm import EM, GDINA, FitResult, Model, _core, fit  # noqa: E402
from flexpydcm._data import expand_responses, prepare_responses  # noqa: E402
from flexpydcm._design import attribute_patterns, compile_design  # noqa: E402
from flexpydcm._qmatrix import (  # noqa: E402
    AdditionTests,
    pvaf,
    stepwise_wald,
    suggest_q_vectors,
)

R_SCRIPT = r"""
suppressMessages({library(GDINA); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
data <- sim21seqDINA
control <- list(conv.crit = 1e-10, maxitr = 20000)
first_step <- function(f, first) {
  dat <- extract(f, "seq.dat"); Q <- extract(f, "Q"); K <- ncol(Q); J <- nrow(Q)
  scofun <- score(f, parm = "prob")
  expectedR <- extract(f, "expectedCorrect.LC"); expectedN <- extract(f, "expectedTotal.LC")
  Rm <- GDINA:::Rmatrix.att(2)
  rows <- list()
  for (j in 1:J) {
    for (k in setdiff(1:K, first[j])) {
      Qr <- Q; Qr[j, ] <- 0; Qr[j, c(first[j], k)] <- 1
      etas <- GDINA:::LC2LG(as.matrix(Qr))
      p <- aggregate(expectedR[j, ], by = list(etas[j, ]), sum)$x /
        aggregate(expectedN[j, ], by = list(etas[j, ]), sum)$x
      index <- data.frame(Cat = rep(1:nrow(Qr), 2^rowSums(Qr)))
      index$Column <- seq_len(nrow(index))
      sco <- scofun
      sco[[j]] <- GDINA:::score_pj(Xj = dat[, j], parloc.j = etas[j, , drop = FALSE],
                                    catprob.j = list(p), logpost = GDINA:::indlogPost(f))[[1]]
      v <- GDINA:::inverse_crossprod(do.call(cbind, sco[-length(sco)]))
      cols <- index$Column[index$Cat == j]
      Varj <- v[cols, cols]
      pv <- sapply(Rm, function(x) {
        W <- t(x %*% p) %*% MASS::ginv(x %*% Varj %*% t(x)) %*% (x %*% p)
        pchisq(W, nrow(x), lower.tail = FALSE)
      })
      rows[[length(rows) + 1]] <- c(j - 1, k - 1, sort(c(first[j], k)) - 1, pv)
    }
  }
  do.call(rbind, rows)
}
out <- list()
for (name in c("true", "missing", "wrong")) {
  X <- data$simdat
  Q <- data$simQ
  if (name == "missing") {
    M <- as.matrix(read.csv(file.path(dir, "missing.csv"), header = FALSE))
    X[M == 1] <- NA
  }
  if (name == "wrong") {
    Q[, -(1:2)] <- as.matrix(read.csv(file.path(dir, "wrong_q.csv"), header = FALSE))
  }
  f <- GDINA(X, Q, model = "GDINA", sequential = TRUE, verbose = 0, control = control)
  v <- Qval(f, method = "PVAF", eps = 0.95, digits = 15)
  w <- Qval(f, method = "wald", eps = 0.95)
  out[[name]] <- list(
    patterns = extract(f, "attributepattern"),
    step_probs = unname(extract(f, "LCpf.parm")),
    class_probs = c(extract(f, "posterior.prob")),
    candidates = rownames(v$PVAF), pvaf = unname(v$PVAF), variance = unname(v$varsigma),
    suggested = unname(as.matrix(v$sug.Q[, -(1:2)])),
    wald_suggested = unname(as.matrix(w$sug.Q[, -(1:2)])),
    wald_first_step = first_step(f, w$initialAtt))
}
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

CASES = ("true", "missing", "wrong")
WRONG_ROWS = {
    ("item1", 2): [0, 1, 1, 0, 0],  # an extra attribute (true: 01000)
    ("item7", 2): [0, 0, 0, 1, 0],  # a missing attribute (true: 00011)
    ("item12", 1): [1, 1, 0, 0, 0],  # a missing attribute of a step with three (true: 11100)
}
"""Step: the q-vector it is given in the ``wrong`` case."""
DATA_PATH = Path(__file__).parents[1] / "tests" / "reference" / "sequential.json"
REFERENCE_PATH = DATA_PATH.with_name("sequential_q_validation.json")


def true_q_matrix() -> pd.DataFrame:
    """The (item, step)-indexed Q-matrix the data were simulated with."""
    return load(json.loads(DATA_PATH.read_text())["data"])[1]


def case_data(name: str) -> tuple[Model, pd.DataFrame]:
    """The sequential G-DINA model and the responses of a case."""
    responses, q_matrix = load(json.loads(DATA_PATH.read_text())["data"])
    if name == "missing":
        responses = responses.mask(missing_mask(responses.shape))
    if name == "wrong":
        q_matrix = q_matrix.copy()
        for row, q in WRONG_ROWS.items():
            q_matrix.loc[row] = q
    return Model.sequential(GDINA(), q_matrix=q_matrix), responses


def validation_at(
    name: str, r: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """flexpydcm's Q-matrix validation of a case at GDINA's estimates.

    Returns
    -------
    variance, pvaf : ndarray, shape (n_steps, 31)
    suggested, wald_suggested : ndarray, shape (n_steps, 5)
    first : ndarray
        Rows (step, added attribute, the two attributes, their two p-values) of the first step
        of the stepwise Wald method.
    """
    spec, data = case_data(name)
    design = compile_design(spec)
    n_attributes = spec.n_attributes
    patterns = attribute_patterns(n_attributes)
    r_patterns = np.asarray(r["patterns"])
    order = [int(np.flatnonzero((r_patterns == row).all(axis=1))[0]) for row in patterns]
    step_probs = np.asarray(r["step_probs"])[:, order]
    class_probs = np.asarray(r["class_probs"])[order]
    responses, observed, _ = prepare_responses(spec, data)
    responses, observed = expand_responses(
        design, responses, observed, np.zeros(len(responses), dtype=int)
    )
    posterior = np.asarray(
        _core.class_posterior(
            jnp.log(jnp.asarray(step_probs)),
            jnp.log1p(-jnp.asarray(step_probs)),
            jnp.log(jnp.asarray(class_probs)),
            jnp.asarray(responses),
            jnp.asarray(observed),
        )[0]
    )
    variance, values = pvaf(posterior, responses, observed, class_probs, patterns)
    tests = AdditionTests.from_fit(
        posterior, responses, observed, patterns, design.reduced, step_probs
    )
    first = [
        [j, k, *enlarged, *p_values]
        for j in range(len(values))
        for k, enlarged, p_values in tests(j, [int(np.argmax(values[j, :n_attributes]))])
    ]
    return (
        variance,
        values,
        suggest_q_vectors(values, n_attributes, 0.95),
        stepwise_wald(tests, values, cutoff=0.95, alpha=0.05),
        np.array(first),
    )


_fits: dict[str, FitResult] = {}


def our_fit(name: str) -> FitResult:
    """flexpydcm's fit of a case."""
    if name not in _fits:
        spec, responses = case_data(name)
        _fits[name] = fit(spec, responses, method=EM(tol=1e-10, max_iter=20000), se=None)
    return _fits[name]


def run_r() -> tuple[str, dict[str, Any]]:
    """Run GDINA on the cases; return its version and the results."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(
            tmp / "missing.csv", missing_mask((2000, 21)).astype(int), fmt="%d", delimiter=","
        )
        np.savetxt(
            tmp / "wrong_q.csv", case_data("wrong")[0].q_matrix.astype(int), fmt="%d", delimiter=","
        )
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        ).stdout.split()[-1]
        return f"GDINA {version}", json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Run GDINA and print the largest differences from flexpydcm."""
    version, reference = run_r()
    print(version)
    true_q = true_q_matrix().to_numpy()
    for name in CASES:
        r = reference[name]
        r_pvaf = np.asarray(r["pvaf"]).T  # steps x candidates
        r_variance = np.asarray(r["variance"]).T
        r_first = np.asarray(r["wald_first_step"])
        variance, values, suggested, wald, first = validation_at(name, r)
        print(
            f"{name}: at GDINA's estimates: max relative difference of the variances "
            f"{np.abs(variance / r_variance - 1).max():.1e}, of the PVAF "
            f"{np.abs(values / r_pvaf - 1).max():.1e}; same suggested Q: "
            f"{np.array_equal(suggested, r['suggested'])}"
        )
        print(
            f"{name}: stepwise Wald at GDINA's estimates: same first-step candidates "
            f"{np.array_equal(first[:, :4], r_first[:, :4])}, max relative difference of "
            f"-log p {np.abs(np.log(first[:, 4:]) / np.log(r_first[:, 4:]) - 1).max():.1e}; "
            f"same suggested Q: {np.array_equal(wald, r['wald_suggested'])}"
        )
        _, responses = case_data(name)
        result = our_fit(name)
        own = result.validate_q_matrix(responses)
        own_wald = result.validate_q_matrix(responses, method="stepwise_wald")
        own_pvaf = own.pvaf["pvaf"].to_numpy().reshape(r_pvaf.shape)
        print(
            f"{name}: own fit: max |PVAF difference| {np.abs(own_pvaf - r_pvaf).max():.1e}; "
            f"same suggested Q as GDINA: PVAF "
            f"{np.array_equal(own.q_matrix.to_numpy(), r['suggested'])}, stepwise Wald "
            f"{np.array_equal(own_wald.q_matrix.to_numpy(), r['wald_suggested'])}; "
            f"rows that differ from the true Q: PVAF "
            f"{int((own.q_matrix.to_numpy() != true_q).any(axis=1).sum())}, stepwise Wald "
            f"{int((own_wald.q_matrix.to_numpy() != true_q).any(axis=1).sum())}"
        )
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps({"versions": version, "cases": reference}))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

"""Compare Q-matrix validation with R GDINA ``Qval(method = "PVAF")`` and ``"wald"``.

Responses are simulated from the G-DINA model with the true Q-matrix; the model is fitted
with a Q-matrix in which three items are misspecified (an extra and two missing attributes).
flexpydcm's PVAF table and suggested Q-matrices are compared with GDINA's, both at GDINA's
estimates and from flexpydcm's own fit. For the stepwise Wald method the p-values of the first
step of every item (adding each attribute to the one with the largest PVAF) are computed in R
with GDINA's own functions, as in ``Qval_wald()``.

Run with ``uv run python benchmarks/compare_q_validation.py``; ``--write-reference`` saves the
results for ``tests/test_q_validation.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import EM, GDINA, Model, _core, fit, simulate  # noqa: E402
from flexpydcm._design import attribute_patterns, compile_design  # noqa: E402
from flexpydcm._qmatrix import (  # noqa: E402
    AdditionTests,
    pvaf,
    stepwise_wald,
    suggest_q_vectors,
)

R_SCRIPT = r"""
suppressMessages(library(GDINA))
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
f <- GDINA(X, Q, model = "GDINA", verbose = 0, control = list(conv.crit = 1e-9, maxitr = 10000))
v <- Qval(f, method = "PVAF", eps = 0.95, digits = 15)
w <- Qval(f, method = "wald", eps = 0.95)
first_step <- function(f) {
  dat <- extract(f, "dat"); Q <- extract(f, "Q"); K <- ncol(Q); J <- nrow(Q)
  scofun <- score(f, parm = "prob")
  expectedR <- extract(f, "expectedCorrect.LC"); expectedN <- extract(f, "expectedTotal.LC")
  first <- w$initialAtt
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
out <- list(patterns = extract(f, "attributepattern"),
            item_class_probs = extract(f, "LCprob.parm"),
            class_probs = c(extract(f, "posterior.prob")),
            candidates = rownames(v$PVAF), pvaf = unname(v$PVAF), variance = unname(v$varsigma),
            suggested = unname(v$sug.Q), wald_suggested = unname(w$sug.Q),
            wald_first_step = first_step(f))
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

TRUE_Q = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 2 + [[1, 1, 1]] * 2
)
WRONG_Q = TRUE_Q.copy()
WRONG_Q[0] = [1, 1, 0]  # extra attribute
WRONG_Q[7] = [1, 0, 0]  # missing attribute
WRONG_Q[12] = [0, 1, 1]  # missing attribute of an item that requires all three
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "q_validation.json"


def simulate_responses(n_persons: int = 2000) -> np.ndarray:
    """Responses of the G-DINA model with the true Q-matrix."""
    spec = Model.uniform(GDINA(), q_matrix=TRUE_Q)
    return simulate(spec, n_persons, guessing=0.15, slip=0.15, seed=31).responses.to_numpy()


def posterior_at(item_class_probs, class_probs, responses):  # type: ignore[no-untyped-def]
    """Posterior class probabilities at given probabilities (flexpydcm's class order)."""
    observed = np.ones_like(responses)
    log_p = jnp.log(jnp.asarray(item_class_probs))
    posterior = np.asarray(
        _core.class_posterior(
            log_p,
            jnp.log1p(-jnp.asarray(item_class_probs)),
            jnp.log(jnp.asarray(class_probs)),
            jnp.asarray(responses),
            jnp.asarray(observed),
        )[0]
    )
    return posterior


def pvaf_at(item_class_probs, class_probs, responses):  # type: ignore[no-untyped-def]
    """flexpydcm's variances and PVAF at given probabilities (flexpydcm's class order)."""
    posterior = posterior_at(item_class_probs, class_probs, responses)
    observed = np.ones_like(responses)
    return pvaf(posterior, responses, observed, np.asarray(class_probs), attribute_patterns(3))


def stepwise_at(item_class_probs, class_probs, responses):  # type: ignore[no-untyped-def]
    """flexpydcm's stepwise Wald at given probabilities: suggested Q and first-step p-values.

    The first step of every item adds each attribute to the one with the largest PVAF.
    """
    posterior = posterior_at(item_class_probs, class_probs, responses)
    observed = np.ones_like(responses)
    patterns = attribute_patterns(3)
    _, values = pvaf(posterior, responses, observed, np.asarray(class_probs), patterns)
    design = compile_design(Model.uniform(GDINA(), q_matrix=WRONG_Q))
    tests = AdditionTests.from_fit(
        posterior, responses, observed, patterns, design.reduced, np.asarray(item_class_probs)
    )
    first = [
        [j, k, *enlarged, *p_values]
        for j in range(len(WRONG_Q))
        for k, enlarged, p_values in tests(j, [int(np.argmax(values[j, :3]))])
    ]
    suggested = stepwise_wald(tests, values, cutoff=0.95, alpha=0.05)
    return suggested, np.array(first)


def main(*, write_reference: bool = False) -> None:
    """Run GDINA and print the largest differences from flexpydcm."""
    responses = simulate_responses()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", responses, fmt="%d", delimiter=",")
        np.savetxt(tmp / "q.csv", WRONG_Q, fmt="%d", delimiter=",")
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = (
            subprocess.run(
                ["Rscript", str(tmp / "fit.R"), str(tmp)],
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()[-1]
        )
        r = json.loads((tmp / "out.json").read_text())

    r_patterns = np.asarray(r["patterns"])
    order = [
        int(np.flatnonzero((r_patterns == row).all(axis=1))[0]) for row in attribute_patterns(3)
    ]
    item_class_probs = np.asarray(r["item_class_probs"])[:, order]
    class_probs = np.asarray(r["class_probs"])[order]
    r_pvaf = np.asarray(r["pvaf"]).T  # items x candidates
    r_variance = np.asarray(r["variance"]).T
    print(f"GDINA {version}, N={len(responses)}, candidates {r['candidates']}")
    variance, values = pvaf_at(item_class_probs, class_probs, responses)
    suggested = suggest_q_vectors(values, 3, 0.95)
    print(
        "at GDINA's estimates: max relative difference of the variances "
        f"{np.abs(variance / r_variance - 1).max():.1e}, of the PVAF "
        f"{np.abs(values / r_pvaf - 1).max():.1e}; same suggested Q: "
        f"{np.array_equal(suggested, r['suggested'])}"
    )
    suggested, first = stepwise_at(item_class_probs, class_probs, responses)
    r_first = np.asarray(r["wald_first_step"])
    print(
        "stepwise Wald at GDINA's estimates: same first-step candidates "
        f"{np.array_equal(first[:, :4], r_first[:, :4])}, max relative difference of "
        f"-log p {np.abs(np.log(first[:, 4:]) / np.log(r_first[:, 4:]) - 1).max():.1e}; "
        f"same suggested Q: {np.array_equal(suggested, r['wald_suggested'])}"
    )
    result = fit(Model.uniform(GDINA(), q_matrix=WRONG_Q), responses, method=EM(tol=1e-9), se=None)
    wald = result.validate_q_matrix(responses, method="stepwise_wald").q_matrix.to_numpy()
    print(
        f"stepwise Wald, flexpydcm's own fit: same suggested Q as GDINA "
        f"{np.array_equal(wald, r['wald_suggested'])}, the true Q {np.array_equal(wald, TRUE_Q)}"
    )
    validation = result.validate_q_matrix(responses)
    ours = validation.pvaf["pvaf"].to_numpy().reshape(r_pvaf.shape)
    print(
        f"flexpydcm's own fit: max |PVAF difference| {np.abs(ours - r_pvaf).max():.1e}; "
        f"same suggested Q: {np.array_equal(validation.q_matrix.to_numpy(), r['suggested'])}; "
        f"suggested Q is the true Q: {np.array_equal(validation.q_matrix.to_numpy(), TRUE_Q)}"
    )
    print(validation.changed)

    if write_reference:
        saved = {
            "gdina_version": version,
            "true_q": TRUE_Q.tolist(),
            "wrong_q": WRONG_Q.tolist(),
            "responses": responses.astype(int).tolist(),
            "item_class_probs": item_class_probs.tolist(),
            "class_probs": class_probs.tolist(),
            "candidates": r["candidates"],
            "pvaf": r_pvaf.tolist(),
            "variance": r_variance.tolist(),
            "suggested": r["suggested"],
            "wald_suggested": r["wald_suggested"],
            "wald_first_step": r["wald_first_step"],
        }
        REFERENCE_PATH.parent.mkdir(exist_ok=True)
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

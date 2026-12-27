"""Compare additive items with estimates at the probability bound with R GDINA.

DINA data with little guessing (0.01) fitted by the A-CDM, LLM and RRUM: the additive items then
have success probabilities at the bound of the EM, 1e-4 in both programs (GDINA's ``lower.p`` and
``upper.p``). GDINA maximizes the M-step of these items with a general-purpose optimizer and need
not reach the maximum; the script prints the difference of the log-likelihoods.

Run with ``uv run python benchmarks/compare_additive_bound.py``; ``--write-reference`` saves the
results for ``tests/test_additive_bound.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import ACDM, DINA, EM, LLM, RRUM, Model, fit, simulate  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(GDINA))
suppressMessages(library(jsonlite))
args <- commandArgs(trailingOnly = TRUE)
Q <- as.matrix(read.csv(file.path(args[1], "q.csv"), header = FALSE))
out <- list(gdina_version = unbox(as.character(packageVersion("GDINA"))))
for (seed in 0:2) {
  X <- as.matrix(read.csv(file.path(args[1], paste0("x", seed, ".csv")), header = FALSE))
  for (model in c("ACDM", "LLM", "RRUM")) {
    f <- GDINA(X, Q, model = model, verbose = 0, control = list(conv.crit = 1e-8, maxitr = 2000))
    P <- extract(f, "LCprob.parm")
    out[[paste0(model, "_", seed)]] <- list(
      loglik = unbox(as.numeric(logLik(f))), n_iter = unbox(extract(f, "nitr")),
      probabilities = unname(P), patterns = colnames(P))
  }
}
write(toJSON(out, digits = NA), file.path(args[1], "out.json"))
"""

REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "additive_bound.json"
Q_MATRIX = np.array([[1, 0], [0, 1], [1, 1]] * 4)
MODELS = {"ACDM": ACDM(), "LLM": LLM(), "RRUM": RRUM()}


def main(*, write_reference: bool = False) -> None:
    """Run GDINA and print the differences of the log-likelihoods."""
    truth = Model.uniform(DINA(), q_matrix=Q_MATRIX)
    data = [simulate(truth, 300, guessing=0.01, slip=0.05, seed=s).responses for s in range(3)]
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "q.csv", Q_MATRIX, fmt="%d", delimiter=",")
        for seed, responses in enumerate(data):
            np.savetxt(tmp / f"x{seed}.csv", responses.to_numpy(), fmt="%d", delimiter=",")
        (tmp / "fit.R").write_text(R_SCRIPT)
        subprocess.run(["Rscript", str(tmp / "fit.R"), str(tmp)], check=True)
        r = json.loads((tmp / "out.json").read_text())

    print(f"GDINA {r['gdina_version']}, N=300")
    for name, item_model in MODELS.items():
        for seed, responses in enumerate(data):
            result = fit(
                Model.uniform(item_model, q_matrix=Q_MATRIX),
                responses,
                method=EM(tol=1e-9, max_iter=20000),
                se=None,
            )
            reference = r[f"{name}_{seed}"]
            order = [
                reference["patterns"].index("".join(str(int(a)) for a in pattern))
                for pattern in result._design.patterns
            ]
            theirs = np.array(reference["probabilities"])[:, order]
            print(
                f"{name} seed {seed}: log-lik {result.loglik:.6f}, minus GDINA "
                f"{result.loglik - reference['loglik']:.1e} ({reference['n_iter']} iterations), "
                f"probabilities max |difference| "
                f"{np.abs(result.item_class_probs - theirs).max():.1e}"
            )
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps(r, indent=1) + "\n")
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv[1:])

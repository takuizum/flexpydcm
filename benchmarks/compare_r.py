"""Compare flexpydcm against R (CDM::gdina, and GDINA::GDINA when installed).

Run with ``uv run python benchmarks/compare_r.py``.
"""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import ACDM, DINA, DINO, EM, GDINA, Model, fit, simulate  # noqa: E402

R_SCRIPT = r"""
args <- commandArgs(trailingOnly = TRUE)
X <- as.matrix(read.csv(args[1], header = FALSE))
Q <- as.matrix(read.csv(args[2], header = FALSE))
for (m in c("DINA", "DINO", "ACDM", "GDINA")) {
  t <- system.time(f <- CDM::gdina(X, Q, rule = m, conv.crit = 1e-7, dev.crit = 1e-7,
                                   maxit = 5000, progress = FALSE))[["elapsed"]]
  cat(sprintf("CDM %s %.6f %.3f\n", m, f$loglike, t))
  if (requireNamespace("GDINA", quietly = TRUE)) {
    t <- system.time(f <- GDINA::GDINA(X, Q, model = m, verbose = 0,
        control = list(conv.crit = 1e-7, maxitr = 5000)))[["elapsed"]]
    cat(sprintf("GDINA %s %.6f %.3f\n", m, as.numeric(logLik(f)), t))
  }
}
"""

Q_MATRIX = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 3 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 3 + [[1, 1, 1]] * 2
)
ITEM_MODELS = {"DINA": DINA(), "DINO": DINO(), "ACDM": ACDM(), "GDINA": GDINA()}


def main(n_persons: int = 5000) -> None:
    """Fit every model with flexpydcm and R on the same simulated data and print both."""
    data = simulate(
        Model.uniform(GDINA(), q_matrix=Q_MATRIX), n_persons, guessing=0.15, slip=0.15, seed=42
    ).responses
    method = EM(tol=1e-7)
    ours = {}
    for name, item_model in ITEM_MODELS.items():
        spec = Model.uniform(item_model, q_matrix=Q_MATRIX)
        fit(spec, data, method=method, se=None)  # compile
        start = time.perf_counter()
        result = fit(spec, data, method=method, se=None)
        ours[name] = (result.loglik, time.perf_counter() - start, result.n_iter)

    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", data.to_numpy(), fmt="%d", delimiter=",")
        np.savetxt(tmp / "q.csv", Q_MATRIX, fmt="%d", delimiter=",")
        (tmp / "fit.R").write_text(R_SCRIPT)
        output = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp / "x.csv"), str(tmp / "q.csv")],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    reference = [line.split() for line in output.splitlines() if line[:3] in ("CDM", "GDI")]

    print(f"N={n_persons}, J={Q_MATRIX.shape[0]}, K={Q_MATRIX.shape[1]}")
    print(f"{'model':6s} {'flexpydcm loglik':>18s} {'sec':>7s} {'iter':>5s}   R")
    for name, (loglik, seconds, n_iter) in ours.items():
        compared = [
            f"{package}: {float(value):.4f} (diff {loglik - float(value):+.1e}, {elapsed}s)"
            for package, model, value, elapsed in reference
            if model == name
        ]
        print(f"{name:6s} {loglik:18.4f} {seconds:7.3f} {n_iter:5d}   " + "; ".join(compared))


if __name__ == "__main__":
    main()

"""Compare ``FitResult.bootstrap()`` with R GDINA's ``bootSE()``.

Both draw their own replicates, so the bootstrap standard errors agree only up to Monte Carlo
error: with B replicates each has a relative standard deviation of about 1 / sqrt(2 B).
``bootSE()`` starts every replicate from GDINA's default starting values, ``bootstrap()`` from the
estimates.

Run with ``uv run python benchmarks/compare_bootstrap.py``; ``--write-reference`` saves the data
and GDINA's standard errors for ``tests/test_bootstrap_gdina.py``, which then runs without R. The
cases run in parallel R processes.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import ACDM, DINA, GDINA, Model, fit, simulate  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(GDINA); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]; item_model <- args[2]; type <- args[3]; B <- as.integer(args[4])
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
# bootSE() repeats the call of the fit: the arguments after dat and Q must be literals in it.
f <- eval(substitute(GDINA(dat = X, Q = Q, model = m, verbose = 0,
                           control = list(conv.crit = 1e-5, maxitr = 5000)), list(m = item_model)))
seconds <- system.time(b <- bootSE(f, bootsample = B, type = type, seed = 1))[["elapsed"]]
write(toJSON(list(version = as.character(packageVersion("GDINA")), seconds = seconds,
                  patterns = extract(f, "attributepattern"),
                  delta_se = lapply(b$delta.se, unname), latent_se = b$lambda.se),
             digits = NA, auto_unbox = TRUE),
      file.path(dir, paste0(item_model, "_", type, ".json")))
"""

Q_MATRIX = np.array(
    [[1, 0], [0, 1], [1, 0], [0, 1], [1, 1], [1, 1], [1, 1], [1, 0], [0, 1], [1, 1]]
)
N_REPLICATES = 500
CASES = {
    "dina_nonparametric": ("DINA", DINA(), "nonparametric"),
    "dina_parametric": ("DINA", DINA(), "parametric"),
    "gdina_nonparametric": ("GDINA", GDINA(), "nonparametric"),
    "acdm_parametric": ("ACDM", ACDM(), "parametric"),
}
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "bootstrap.json"


def main(*, write_reference: bool = False) -> None:
    """Bootstrap every case with GDINA and flexpydcm and print the ratios of the errors."""
    data = simulate(
        Model.uniform(GDINA(), q_matrix=Q_MATRIX), 800, guessing=0.2, slip=0.15, seed=11
    ).responses
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", data.to_numpy(), fmt="%d", delimiter=",")
        np.savetxt(tmp / "q.csv", Q_MATRIX, fmt="%d", delimiter=",")
        (tmp / "boot.R").write_text(R_SCRIPT)
        runs = [
            subprocess.Popen(
                ["Rscript", str(tmp / "boot.R"), directory, model, method, str(N_REPLICATES)]
            )
            for model, _, method in CASES.values()
        ]
        if any(run.wait() for run in runs):
            raise RuntimeError("Rscript failed.")
        results = {
            name: json.loads((tmp / f"{model}_{method}.json").read_text())
            for name, (model, _, method) in CASES.items()
        }

    saved: dict[str, object] = {
        "gdina_version": results["dina_parametric"]["version"],
        "n_replicates": N_REPLICATES,
        "q_matrix": Q_MATRIX.tolist(),
        "responses": data.to_numpy().astype(int).tolist(),
        "cases": {},
    }
    for name, (_, item_model, method) in CASES.items():
        r = results[name]
        r_patterns = np.asarray(r["patterns"])
        order = [
            int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
            for row in attribute_patterns(Q_MATRIX.shape[1])
        ]
        case = {
            "delta_se": np.concatenate([np.ravel(se) for se in r["delta_se"].values()]).tolist(),
            "class_se": np.ravel(r["latent_se"])[order].tolist(),
        }
        saved["cases"][name] = case  # type: ignore[index]
        result = fit(Model.uniform(item_model, q_matrix=Q_MATRIX), data)
        start = time.perf_counter()
        ours = result.bootstrap(
            data, n_replicates=N_REPLICATES, method=method, key=jax.random.key(0)
        )
        seconds = time.perf_counter() - start
        print(f"{name}: {ours.n_converged} converged, {seconds:.1f} s (GDINA {r['seconds']:.1f} s)")
        for label, values, theirs in (
            ("item parameters", ours.parameters["boot_se"], case["delta_se"]),
            ("class proportions", ours.classes["boot_se"], case["class_se"]),
        ):
            ratio = values.to_numpy() / np.asarray(theirs)
            print(f"  {label}: mean ratio {ratio.mean():.3f}, {ratio.min():.3f}-{ratio.max():.3f}")
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps(saved) + "\n")
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

"""Compare flexpydcm's variational Bayes against R variationalDCM.

Both implement the same coordinate ascent updates with Beta(1, 1) and Dirichlet(1) priors, but
variationalDCM always starts from uniform class memberships and cannot be given other starting
values, so the two can end in different local optima. The comparison is therefore made at
variationalDCM's own solution:

- fixed point: one flexpydcm update started there must not move it (same update equations);
- ELBO: flexpydcm's bound evaluated there, next to the value variationalDCM reports;
- optimum: the bound each package reaches from its own starting values.

Run with ``uv run python benchmarks/compare_variationaldcm.py``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, GDINA, VB, Model, _core, fit, simulate  # noqa: E402
from flexpydcm._data import prepare_responses  # noqa: E402
from flexpydcm._design import attribute_patterns, compile_design  # noqa: E402
from flexpydcm.fit import build_problem  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(variationalDCM))
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
K <- ncol(Q)
A <- as.matrix(expand.grid(lapply(1:K, function(x) 0:1)))
save <- function(x, name) write.table(x, file.path(dir, name), sep = ",", row.names = FALSE,
                                      col.names = FALSE)
save(A, "patterns.csv")

# Beta parameters of the success probability of every item (rows) in every class (columns).
t <- system.time(f <- variationalDCM(X, Q, model = "dina", max_it = 5000, epsilon = 1e-10,
                                     verbose = FALSE))[["elapsed"]]
eta <- t(f$eta_lj)
save(eta * f$beta_s_ast + (1 - eta) * f$alpha_g_ast, "dina_a.csv")
save(eta * f$alpha_s_ast + (1 - eta) * f$beta_g_ast, "dina_b.csv")
save(f$delta_ast, "dina_dirichlet.csv")
cat(sprintf("result dina %.8f %.3f %d\n", tail(f$l_lb, 1), t, f$m))

ones <- lapply(1:nrow(Q), function(j) rep(1, 2^sum(Q[j, ])))
t <- system.time(f <- variationalDCM(X, Q, model = "satu_dcm", max_it = 5000, epsilon = 1e-10,
                                     verbose = FALSE, A_0 = ones, B_0 = ones))[["elapsed"]]
save(t(sapply(1:nrow(Q), function(j) f$A_ast[[j]] %*% f$G_j[[j]])), "satu_a.csv")
save(t(sapply(1:nrow(Q), function(j) f$B_ast[[j]] %*% f$G_j[[j]])), "satu_b.csv")
save(f$delta_ast, "satu_dirichlet.csv")
cat(sprintf("result satu %.8f %.3f %d\n", tail(f$l_lb, 1), t, f$m))
"""

Q_MATRIX = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 3 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 3 + [[1, 1, 1]] * 2
)


REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "variationaldcm.json"
REFERENCE_N_PERSONS = 500


def main(n_persons: int = 2000, *, write_reference: bool = False) -> None:
    """Fit DINA and the saturated DCM with both packages and print the comparison.

    With ``write_reference`` the variationalDCM solutions are saved for the test suite, which
    then runs without R.
    """
    saved: dict[str, object] = {}
    method = VB(tol=1e-10, max_iter=5000)
    specs = {
        "dina": Model.uniform(DINA(), q_matrix=Q_MATRIX),
        "satu": Model.uniform(GDINA(), q_matrix=Q_MATRIX),
    }
    data = simulate(specs["satu"], n_persons, guessing=0.15, slip=0.15, seed=42).responses
    ours = {}
    for name, spec in specs.items():
        fit(spec, data, method=method)  # compile
        start = time.perf_counter()
        ours[name] = (fit(spec, data, method=method), time.perf_counter() - start)

    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", data.to_numpy(), fmt="%d", delimiter=",")
        np.savetxt(tmp / "q.csv", Q_MATRIX, fmt="%d", delimiter=",")
        (tmp / "fit.R").write_text(R_SCRIPT)
        output = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        ).stdout
        reference = {
            line.split()[1]: line.split()[2:]
            for line in output.splitlines()
            if line.startswith("result ")
        }
        # variationalDCM orders the patterns with the first attribute changing fastest.
        r_patterns = np.loadtxt(tmp / "patterns.csv", delimiter=",")
        order = [
            int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
            for row in attribute_patterns(Q_MATRIX.shape[1])
        ]
        print(f"N={n_persons}, J={Q_MATRIX.shape[0]}, K={Q_MATRIX.shape[1]}")
        for name, (result, seconds) in ours.items():
            spec = specs[name]
            design = compile_design(spec)
            problem = build_problem(design, *prepare_responses(spec, data)[:2])
            # One class per group carries the group's Beta parameters; padded groups get 1.
            members = design.H.sum(axis=1) > 0
            first_class = design.H.argmax(axis=1)
            r_state = []
            for suffix in ("a", "b"):
                per_class = np.loadtxt(tmp / f"{name}_{suffix}.csv", delimiter=",")[:, order]
                r_state.append(
                    np.where(members, np.take_along_axis(per_class, first_class, axis=1), 1.0)
                )
            r_state.append(np.loadtxt(tmp / f"{name}_dirichlet.csv", delimiter=",")[order][None])
            settings = {
                "prior_a": 1.0,
                "prior_b": 1.0,
                "prior_dirichlet": jnp.ones((1, spec.n_classes)),
                "tol": 0.0,
            }
            at_r = _core.cavi(problem, *map(jnp.asarray, r_state), max_iter=0, **settings)
            step = _core.cavi(problem, *map(jnp.asarray, r_state), max_iter=1, **settings)
            moved = max(
                float(np.abs(np.asarray(new) / np.asarray(old) - 1).max())
                for new, old in zip(step[:3], r_state, strict=True)
            )
            r_elbo, r_seconds, r_iter = reference[name]
            saved[name] = {
                "beta_a": r_state[0].tolist(),
                "beta_b": r_state[1].tolist(),
                "dirichlet": r_state[2][0].tolist(),
                "elbo_reported": float(r_elbo),
            }
            print(
                f"{name}\n"
                f"  fixed point: one flexpydcm update moves variationalDCM's solution by "
                f"{moved:.1e} (relative)\n"
                f"  ELBO at variationalDCM's solution: flexpydcm formula {float(at_r.elbo):.4f}, "
                f"variationalDCM reports {float(r_elbo):.4f}\n"
                f"  ELBO at flexpydcm's solution: {result.elbo:.4f}\n"
                f"  time: flexpydcm {seconds:.3f}s ({result.n_iter} iter), "
                f"variationalDCM {r_seconds}s ({r_iter} iter)"
            )

    if write_reference:
        saved["q_matrix"] = Q_MATRIX.tolist()
        saved["responses"] = data.to_numpy().astype(int).tolist()
        REFERENCE_PATH.parent.mkdir(exist_ok=True)
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    if "--write-reference" in sys.argv:
        main(REFERENCE_N_PERSONS, write_reference=True)
    else:
        main()

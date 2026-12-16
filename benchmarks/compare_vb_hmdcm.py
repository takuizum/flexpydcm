r"""Compare variational Bayes for longitudinal models with R variationalDCM (``hm_dcm``).

variationalDCM's hidden Markov DCM (Yamaguchi & Martinez, 2024) has item parameters of their
own at every time point (``invariant=False`` here) and one transition matrix for all pairs of
consecutive time points, where flexpydcm has one per pair. With two time points the models
are the same. variationalDCM starts from uniform class memberships and cannot be given other
starting values, so the comparison is made at its solution, as in
``compare_variationaldcm.py``. It is run with its default priors, which flexpydcm's kernel is
given: Dirichlet(1) on the initial class proportions and the transition rows and, on the
success probability of a group that masters :math:`n` of an item's attributes, Beta priors
that rise from Beta(1, 2) to Beta(2, 1) with :math:`n` (the bounds 1 are 1 plus its
convergence tolerance). With Beta(1, 1) priors its uniform start is a stationary point of the
saturated model that it does not leave.

Two time points (``general`` is the saturated model, ``dina`` the DINA model):

- E-step: flexpydcm's forward-backward pass at variationalDCM's variational parameters gives
  its class memberships (``E_z_itl``) and expected transitions (``E_z_itl_z_itm1l``);
- ELBO: flexpydcm's bound there, next to the value variationalDCM reports;
- fixed point: one flexpydcm update started there must not move the parameters;
- optimum: the bound flexpydcm reaches under the same priors, continuing from its own
  solution under Beta(1, 1) priors.

Three time points: the E-step and the bound are compared in the same way, with
variationalDCM's transition parameters used for both pairs of time points (flexpydcm's bound
then counts the KL divergence of the transition rows twice, which is removed). The update
of the transition parameters differs between the models: flexpydcm's expected transitions,
summed over the pairs of time points, are variationalDCM's.

Run with ``uv run python benchmarks/compare_vb_hmdcm.py``; ``--write-reference`` saves the
data and the R solutions for ``tests/test_variationaldcm_hmdcm.py``, which then runs without R.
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

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, GDINA, VB, Model, _core, fit  # noqa: E402
from flexpydcm._data import prepare_responses  # noqa: E402
from flexpydcm._design import compile_design  # noqa: E402
from flexpydcm._longitudinal import build_problem  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(variationalDCM); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
input <- fromJSON(file.path(dir, "input.json"), simplifyVector = FALSE)
Q <- do.call(rbind, lapply(input$q, unlist))
out <- list(version = as.character(packageVersion("variationalDCM")), cases = list())
for (case in input$cases) {
  responses <- do.call(rbind, lapply(input$responses, unlist))
  J <- nrow(Q)
  X <- lapply(seq_len(case$n_times), function(t) responses[, (t - 1) * J + seq_len(J)])
  Qs <- lapply(seq_len(case$n_times), function(t) Q)
  f <- variationalDCM:::hm_dcm(X, Qs, max_it = 20000, epsilon = 1e-9,
                               measurement_model = case$model, verbose = FALSE)
  per_class <- function(values) lapply(seq_len(case$n_times), function(t)
    t(sapply(seq_len(J), function(j) as.numeric(values[[t]][[j]] %*% f$G_jt[[t]][[j]]))))
  out$cases[[case$name]] <- list(
    beta_a = per_class(f$A_ast), beta_b = per_class(f$B_ast),
    prior_a = per_class(f$A_0), prior_b = per_class(f$B_0),
    delta = f$delta_ast, omega = f$omega_ast, elbo = tail(f$l_lb, 1), n_iter = f$m,
    posterior = lapply(seq_len(case$n_times), function(t) f$E_z_itl[, , t]),
    transitions = lapply(seq_len(case$n_times - 1), function(t)
      apply(f$E_z_itl_z_itm1l[, , , t, drop = FALSE], c(2, 3), sum)))
}
A <- as.matrix(expand.grid(lapply(seq_len(ncol(Q)), function(x) 0:1)))
out$patterns <- unname(A)
write(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE),
      file.path(dir, "out.json"))
"""

Q_MATRIX = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 0], [0, 1]])
N_PERSONS = 400
CASES = (
    {"name": "general_2", "model": "general", "n_times": 2},
    {"name": "dina_2", "model": "dina", "n_times": 2},
    {"name": "general_3", "model": "general", "n_times": 3},
)
TWO_TIME_CASES = ("general_2", "dina_2")
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "variationaldcm_hmdcm.json"


def simulate_responses(n_persons: int, n_times: int, seed: int) -> np.ndarray:
    """DINA responses (guessing 0.2, slip 0.15) of persons who learn over time.

    Returns
    -------
    ndarray, shape (n_persons, n_times * n_items)
        Columns ordered by time point, then item.
    """
    rng = np.random.default_rng(seed)
    patterns = compile_design(Model.uniform(DINA(), q_matrix=Q_MATRIX)).patterns
    initial = np.array([0.4, 0.25, 0.2, 0.15])
    transition = np.array(
        [[0.6, 0.2, 0.15, 0.05], [0.05, 0.65, 0.0, 0.3], [0.05, 0.0, 0.65, 0.3], [0, 0, 0.1, 0.9]]
    )
    classes = [rng.choice(4, n_persons, p=initial)]
    for _ in range(n_times - 1):
        cumulative = np.cumsum(transition[classes[-1]], axis=1)
        classes.append((rng.random(n_persons)[:, None] > cumulative).sum(axis=1))
    blocks = []
    for current in classes:
        mastered = patterns[current] @ Q_MATRIX.T == Q_MATRIX.sum(axis=1)
        blocks.append((rng.random(mastered.shape) < np.where(mastered, 0.85, 0.2)).astype(int))
    return np.hstack(blocks)


def build_spec(case: dict[str, Any]) -> Model:
    """Return the longitudinal model of a case, with item parameters per time point."""
    item_model = DINA() if case["model"] == "dina" else GDINA()
    return Model.uniform(item_model, q_matrix=Q_MATRIX).longitudinal(
        times=case["n_times"], invariant=False
    )


def case_responses(reference: dict[str, Any], case: dict[str, Any]) -> np.ndarray:
    """Responses of the first time points of a case."""
    responses = np.array([[float(c) for c in row] for row in reference["responses"]])
    return responses[:, : case["n_times"] * len(Q_MATRIX)]


def differences(reference: dict[str, Any], case: dict[str, Any]) -> dict[str, float]:
    """Compare flexpydcm's updates and bound with a variationalDCM solution."""
    spec = build_spec(case)
    responses = case_responses(reference, case)
    design = compile_design(spec.measurement_model())
    problem = build_problem(spec, design, *prepare_responses(spec, responses)[:2])
    r = reference["cases"][case["name"]]
    n_times = case["n_times"]
    # variationalDCM orders the patterns with the first attribute changing fastest
    r_patterns = np.asarray(reference["patterns"])
    order = [int(np.flatnonzero((r_patterns == row).all(axis=1))[0]) for row in design.patterns]
    # one class per group carries the group's Beta parameters; padded groups get 1
    members = design.H.sum(axis=1) > 0
    first_class = design.H.argmax(axis=1)

    def groups(values: Any) -> np.ndarray:
        per_class = np.concatenate([np.asarray(block) for block in values])[:, order]
        return np.where(members, np.take_along_axis(per_class, first_class, axis=1), 1.0)

    beta_a, beta_b = groups(r["beta_a"]), groups(r["beta_b"])
    delta = np.asarray(r["delta"], dtype=float)[order]
    omega = np.asarray(r["omega"], dtype=float)[np.ix_(order, order)]
    transition = np.broadcast_to(omega, (n_times - 1, *omega.shape))
    priors = {
        "prior_a": jnp.asarray(groups(r["prior_a"])),
        "prior_b": jnp.asarray(groups(r["prior_b"])),
        "prior_initial": jnp.ones(len(delta)),
        "prior_transition": jnp.ones_like(jnp.asarray(transition)),
        "tol": 0.0,
    }
    state = [jnp.asarray(value) for value in (beta_a, beta_b, delta, transition)]
    at_r = _core.hmm_cavi(problem, *state, max_iter=0, **priors)
    step = _core.hmm_cavi(problem, *state, max_iter=1, **priors)
    every_class = jnp.ones(len(delta), dtype=bool)
    kl_rows = float(
        sum(_core._kl_dirichlet(jnp.asarray(row), jnp.ones(len(row)), every_class) for row in omega)
    )
    r_posterior = np.stack([np.asarray(block)[:, order] for block in r["posterior"]], axis=1)
    r_transitions = np.stack(
        [np.asarray(block)[np.ix_(order, order)] for block in r["transitions"]]
    )
    expected_transitions = np.asarray(step.transition) - 1.0
    result = {
        "posterior": float(np.abs(np.asarray(at_r.posterior) - r_posterior).max()),
        "transitions": float(np.abs(expected_transitions - r_transitions).max()),
        # variationalDCM has the transition rows once, flexpydcm once per pair of time points
        "elbo": float(at_r.elbo) + (n_times - 2) * kl_rows - float(r["elbo"]),
        "elbo_value": float(at_r.elbo) + (n_times - 2) * kl_rows,
        "beta": max(
            float(np.abs(np.asarray(new) / old - 1).max())
            for new, old in ((step.beta_a, beta_a), (step.beta_b, beta_b))
        ),
        "initial": float(np.abs(np.asarray(step.initial) / delta - 1).max()),
        "pooled_transition": float(
            np.abs((1 + expected_transitions.sum(axis=0)) / omega - 1).max()
        ),
    }
    if case["name"] in TWO_TIME_CASES:
        ours = fit(spec, responses, method=VB(tol=1e-10, max_iter=20000))
        start = (ours.beta_a, ours.beta_b, ours.initial_dirichlet, ours.transition_dirichlet)
        continued = _core.hmm_cavi(
            problem, *map(jnp.asarray, start), max_iter=20000, **{**priors, "tol": 1e-10}
        )
        result["optimum"] = float(continued.elbo)
    return result


def run_r(responses: np.ndarray) -> dict[str, Any]:
    """Fit every case with variationalDCM and return its solutions."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "input.json").write_text(
            json.dumps(
                {"q": Q_MATRIX.tolist(), "responses": responses.tolist(), "cases": list(CASES)}
            )
        )
        (tmp / "fit.R").write_text(R_SCRIPT)
        subprocess.run(["Rscript", str(tmp / "fit.R"), str(tmp)], check=True)
        out: dict[str, Any] = json.loads((tmp / "out.json").read_text())
    return out


def main(*, write_reference: bool = False) -> None:
    """Print the comparison; with ``write_reference`` save the R solutions for the tests."""
    responses = simulate_responses(N_PERSONS, 3, seed=3)
    reference = {
        "responses": ["".join(str(int(x)) for x in row) for row in responses],
        **run_r(responses),
    }
    print(f"variationalDCM {reference['version']}: N={N_PERSONS}, J={len(Q_MATRIX)} per time point")
    for case in CASES:
        diff = differences(reference, case)
        r = reference["cases"][case["name"]]
        print(
            f"{case['name']} ({r['n_iter']} iterations of variationalDCM)\n"
            f"  E-step at variationalDCM's solution: class memberships differ by "
            f"{diff['posterior']:.1e}, expected transitions by {diff['transitions']:.1e}\n"
            f"  ELBO there: flexpydcm formula {diff['elbo_value']:.6f}, variationalDCM reports "
            f"{r['elbo']:.6f} (difference {diff['elbo']:.1e})\n"
            f"  one flexpydcm update moves the Beta parameters by {diff['beta']:.1e}, the "
            f"initial Dirichlet by {diff['initial']:.1e}, the transition Dirichlet (summed "
            f"over the pairs of time points) by {diff['pooled_transition']:.1e} (relative)"
        )
        if "optimum" in diff:
            print(f"  ELBO at flexpydcm's solution under these priors: {diff['optimum']:.4f}")
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps(reference))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

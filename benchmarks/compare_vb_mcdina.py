r"""Compare variational Bayes for the MC-DINA model with R variationalDCM (``mc_dina``).

variationalDCM's ``mc_dina`` differs from ``fit(Model.mc_dina(...), method=VB())`` in ways
that rule out comparing two converged fits:

- after the coordinate ascent updates of every iteration it also re-estimates the prior
  parameters (``a_0`` and ``delta_0``, with ``optimise`` in a random order), so that its
  priors change from iteration to iteration and depend on the random seed;
- its starting values are random;
- the bound it reports adds, instead of subtracts, the terms
  :math:`\log\Gamma(\sum_c \delta^0_c)` and :math:`\log\Gamma(\sum_h a^0_{jgh})` of the
  priors' normalising constants;
- a class that matches no coded option exactly belongs to the group of the uncoded option,
  where flexpydcm (like R CDM) first looks for coded options contained in the pattern; options
  of an item that share a q-vector, and items without an uncoded option, are not modelled as
  a multinomial distribution per group. The items here avoid these cases, so that both
  packages form the same groups.

The comparison is therefore made on single iterations, which is exact. variationalDCM is run
twice with the same seed, for :math:`m` and for :math:`m + 1` iterations. With its state after
:math:`m` iterations (Dirichlet parameters and priors):

- update: one flexpydcm update started there gives the expected counts
  :math:`a_{jgh} - a^0_{jgh}` and :math:`\delta_c - \delta^0_c` that variationalDCM has after
  :math:`m + 1` iterations (its posterior parameters minus its priors, which removes the
  re-estimated priors);
- ELBO: the bound of flexpydcm's formula, evaluated at the class memberships of that update,
  the Dirichlet parameters after :math:`m + 1` iterations and the priors of that iteration,
  equals the value variationalDCM reports after the sign of the two terms is corrected.

Run with ``uv run python benchmarks/compare_vb_mcdina.py``; ``--write-reference`` saves the
data and the R states for ``tests/test_variationaldcm_mcdina.py``, which then runs without R.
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
from scipy.special import gammaln

jax.config.update("jax_enable_x64", True)

from flexpydcm import VB, Model, _core, fit  # noqa: E402
from flexpydcm._data import prepare_responses  # noqa: E402
from flexpydcm._design import compile_design  # noqa: E402
from flexpydcm.fit import build_problem  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(variationalDCM); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
input <- fromJSON(file.path(dir, "input.json"))
X <- input$responses
Q <- input$q
state <- function(n) {
  set.seed(input$seed)
  f <- variationalDCM:::mc_dina(X, Q, max_it = n, epsilon = 0, verbose = FALSE)
  list(a_ast = f$a_ast, delta_ast = f$delta_ast, a_0 = f$a_0, delta_0 = f$delta_0,
       l_lb = tail(f$l_lb, 1), n_iter = f$m)
}
tmp <- variationalDCM:::make_G_mat(Q)
out <- list(version = as.character(packageVersion("variationalDCM")),
            patterns = unname(tmp$A), groups = tmp$G_mat,
            states = lapply(input$iterations, function(n) list(before = state(n),
                                                               after = state(n + 1))))
write(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE),
      file.path(dir, "out.json"))
"""

Q_OPTIONS = [
    ["000", "100", "110"],
    ["000", "010"],
    ["000", "001", "011"],
    ["000", "100", "101"],
    ["000", "100", "010", "110"],
    ["000", "111"],
    ["001", "000", "101"],  # the uncoded option is not the first
    ["000", "010", "011"],
    ["110", "000"],  # the key is the first option
    ["000", "100"],
    ["000", "010", "001", "011"],
    ["000", "001"],
]
"""q-vectors of the options 1, 2, ... of every item. Every pattern of the key's attributes
equals a coded q-vector or contains none, so that variationalDCM and flexpydcm group alike."""
N_PERSONS = 500
ITERATIONS = (2, 40)
SEED = 1
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "variationaldcm_mcdina.json"


def q_rows() -> list[list[int]]:
    """Rows ``[item, option, a_1, ..., a_K]`` of the Q-matrix, as variationalDCM takes it."""
    return [
        [j + 1, h + 1, *map(int, vector)]
        for j, vectors in enumerate(Q_OPTIONS)
        for h, vector in enumerate(vectors)
    ]


def build_spec(rows: list[list[int]]) -> Model:
    """Return the MC-DINA model of Q-matrix rows ``[item, option, a_1, ..., a_K]``."""
    q = np.asarray(rows)
    return Model.mc_dina(
        q_matrix=pd.DataFrame(
            q[:, 2:],
            index=pd.MultiIndex.from_arrays(
                [[f"item{i}" for i in q[:, 0]], q[:, 1]], names=["item", "option"]
            ),
            columns=[f"A{k + 1}" for k in range(q.shape[1] - 2)],
        )
    )


def simulate_responses(spec: Model, n_persons: int, seed: int) -> np.ndarray:
    """Draw responses: a group picks its coded option with probability 0.7, classes uniform."""
    rng = np.random.default_rng(seed)
    design = compile_design(spec)
    classes = rng.integers(spec.n_classes, size=n_persons)
    responses = np.zeros((n_persons, spec.n_items), dtype=int)
    for j in range(spec.n_items):
        row = int(np.flatnonzero(design.item_source == j)[0])
        codes = np.asarray(spec.options[j])
        probs = np.zeros((len(design.option_sets[row]), len(codes)))
        for g, coded in enumerate(design.option_sets[row]):
            probs[g] = 0.3 / (len(codes) - len(coded))
            probs[g, list(coded)] = 0.7 / len(coded)
        cumulative = probs[design.H[row].argmax(axis=1)[classes]].cumsum(axis=1)
        position = (rng.random((n_persons, 1)) > cumulative).sum(axis=1)
        responses[:, j] = codes[np.minimum(position, len(codes) - 1)]
    return responses


def stick_breaking(dirichlet: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Beta parameters of the steps of Dirichlet parameters, shape (groups, options).

    Step :math:`h = 1, \dots, H - 1` has :math:`\mathrm{Beta}(\sum_{k \ge h} a_k, a_{h-1})`
    (see :func:`flexpydcm.fit.vb_item_priors`).

    Returns
    -------
    a, b : ndarray, shape (H - 1, groups)
    """
    tail = np.cumsum(dirichlet[:, ::-1], axis=1)[:, ::-1]
    return tail[:, 1:].T, dirichlet[:, :-1].T


class Converter:
    """Map variationalDCM's Dirichlet parameters to flexpydcm's Beta arrays."""

    def __init__(self, spec: Model, r_patterns: Any, r_groups: Any) -> None:
        self.design = compile_design(spec)
        design = self.design
        patterns = np.asarray(r_patterns)
        # variationalDCM orders the patterns with the first attribute changing fastest
        self.order = [
            int(np.flatnonzero((patterns == row).all(axis=1))[0]) for row in design.patterns
        ]
        self.rows, self.r_group = [], []
        for j in range(spec.n_items):
            rows = np.flatnonzero(design.item_source == j)
            rows = rows[np.argsort(design.item_step[rows])]
            membership = np.asarray(r_groups[j], dtype=float)[:, self.order]  # (R groups, L)
            n_groups = len(design.option_sets[rows[0]])
            ours = design.H[rows[0]][:, :n_groups].T  # (groups, L)
            match = (ours[:, None, :] == membership[None, :, :]).all(axis=2)
            if not (match.sum(axis=1) == 1).all():
                raise ValueError(f"item {j + 1}: the two packages form different groups")
            self.rows.append(rows)
            self.r_group.append(match.argmax(axis=1))

    def beta(self, option_dirichlet: Any) -> tuple[np.ndarray, np.ndarray]:
        """Beta parameters of every design row and group; padded groups get 1."""
        shape = self.design.H.shape[0], self.design.H.shape[2]
        a, b = np.ones(shape), np.ones(shape)
        for rows, r_group, table in zip(self.rows, self.r_group, option_dirichlet, strict=True):
            dirichlet = np.asarray(table, dtype=float)[:, r_group].T  # (groups, options)
            a[rows, : len(r_group)], b[rows, : len(r_group)] = stick_breaking(dirichlet)
        return a, b

    def state(self, r_state: dict[str, Any]) -> dict[str, np.ndarray]:
        """Posterior and prior parameters of a variationalDCM state as flexpydcm arrays."""
        beta_a, beta_b = self.beta(r_state["a_ast"])
        prior_a, prior_b = self.beta(r_state["a_0"])
        return {
            "beta_a": beta_a,
            "beta_b": beta_b,
            "dirichlet": np.asarray(r_state["delta_ast"], dtype=float)[self.order],
            "prior_a": prior_a,
            "prior_b": prior_b,
            "prior_dirichlet": np.asarray(r_state["delta_0"], dtype=float)[self.order],
        }


def corrected_bound(r_state: dict[str, Any]) -> float:
    r"""Return the bound variationalDCM reports with the sign of two terms corrected.

    It computes :math:`\log B(\delta) - [\sum_c \log\Gamma(\delta^0_c) + \log\Gamma(\sum_c
    \delta^0_c)]` where :math:`\log B(\delta^0) = \sum_c \log\Gamma(\delta^0_c) -
    \log\Gamma(\sum_c \delta^0_c)` belongs, and likewise for every group of every item.
    """
    correction = 2 * gammaln(np.sum(r_state["delta_0"]))
    for table in r_state["a_0"]:
        correction += 2 * gammaln(np.asarray(table, dtype=float).sum(axis=0)).sum()
    return float(r_state["l_lb"] + correction)


def differences(reference: dict[str, Any]) -> list[dict[str, float]]:
    """Compare one flexpydcm update with variationalDCM's, for every saved iteration."""
    spec = build_spec(reference["q"])
    responses = decode(reference["responses"])
    problem = build_problem(compile_design(spec), *prepare_responses(spec, responses)[:2])
    converter = Converter(spec, reference["patterns"], reference["groups"])
    mask = problem.class_mask
    results = []
    for pair in reference["states"]:
        before, after = converter.state(pair["before"]), converter.state(pair["after"])
        start = [jnp.asarray(before[key]) for key in ("beta_a", "beta_b")]
        start.append(jnp.asarray(before["dirichlet"])[None])  # one row per population
        step = _core.cavi(
            problem,
            *start,
            prior_a=jnp.asarray(before["prior_a"]),
            prior_b=jnp.asarray(before["prior_b"]),
            prior_dirichlet=jnp.asarray(before["prior_dirichlet"])[None],
            tol=0.0,
            max_iter=1,
        )
        # the class memberships of that update: the E-step at the state before it
        posterior = np.asarray(
            _core.cavi(
                problem,
                *start,
                prior_a=jnp.asarray(before["prior_a"]),
                prior_b=jnp.asarray(before["prior_b"]),
                prior_dirichlet=jnp.asarray(before["prior_dirichlet"])[None],
                tol=0.0,
                max_iter=0,
            ).posterior
        )
        counts = {
            "beta_a": (np.asarray(step.beta_a) - before["prior_a"], "prior_a"),
            "beta_b": (np.asarray(step.beta_b) - before["prior_b"], "prior_b"),
            "dirichlet": (
                np.asarray(step.dirichlet)[0] - before["prior_dirichlet"],
                "prior_dirichlet",
            ),
        }
        update = max(
            float(np.abs(ours - (after[key] - after[prior])).max())
            for key, (ours, prior) in counts.items()
        )
        # the bound at (posterior, parameters after the update, priors after the update)
        expected = _core.expected_logs(
            *(jnp.asarray(after[key]) for key in ("beta_a", "beta_b", "dirichlet")),
            problem.H,
            mask,
        )
        joint = np.asarray(_core._joint_log_probs(*expected, problem.X, problem.W, complete=False))
        entropy = -np.sum(posterior * np.log(np.maximum(posterior, 1e-300)))
        bound = (
            float(np.sum(posterior * joint) + entropy)
            - float(
                _core._kl_beta(
                    *(jnp.asarray(after[key]) for key in ("beta_a", "beta_b", "prior_a", "prior_b"))
                ).sum()
            )
            - float(
                _core._kl_dirichlet(
                    jnp.asarray(after["dirichlet"]), jnp.asarray(after["prior_dirichlet"]), mask
                )
            )
        )
        results.append(
            {
                "iteration": int(pair["before"]["n_iter"]),
                "update": update,
                "elbo": bound - corrected_bound(pair["after"]),
                "elbo_value": bound,
                "largest_prior": float(
                    max(np.max(np.asarray(t, dtype=float)) for t in pair["after"]["a_0"])
                ),
            }
        )
    return results


def encode(responses: np.ndarray) -> list[str]:
    """Store every person's responses as a string of digits."""
    return ["".join(str(int(x)) for x in row) for row in responses]


def decode(responses: list[str]) -> np.ndarray:
    return np.array([[float(c) for c in row] for row in responses])


def run_r(rows: list[list[int]], responses: np.ndarray) -> dict[str, Any]:
    """Run variationalDCM for the saved iterations and return its states."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "input.json").write_text(
            json.dumps(
                {
                    "q": rows,
                    "responses": responses.astype(int).tolist(),
                    "iterations": list(ITERATIONS),
                    "seed": SEED,
                }
            )
        )
        (tmp / "fit.R").write_text(R_SCRIPT)
        subprocess.run(["Rscript", str(tmp / "fit.R"), str(tmp)], check=True)
        out: dict[str, Any] = json.loads((tmp / "out.json").read_text())
    return out


def main(*, write_reference: bool = False) -> None:
    """Print the comparison; with ``write_reference`` save the R states for the tests."""
    rows = q_rows()
    spec = build_spec(rows)
    responses = simulate_responses(spec, N_PERSONS, seed=7)
    reference = {"q": rows, "responses": encode(responses), **run_r(rows, responses)}
    print(
        f"variationalDCM {reference['version']}: N={N_PERSONS}, J={spec.n_items}, "
        f"K={spec.n_attributes}"
    )
    for diff in differences(reference):
        print(
            f"after {diff['iteration']} iterations of variationalDCM\n"
            f"  update: expected counts of one flexpydcm update differ from variationalDCM's "
            f"next iteration by {diff['update']:.1e}\n"
            f"  ELBO: flexpydcm formula {diff['elbo_value']:.6f}, difference to "
            f"variationalDCM's (sign corrected) {diff['elbo']:.1e}\n"
            f"  largest re-estimated prior parameter of variationalDCM: "
            f"{diff['largest_prior']:.3g}"
        )
    ours = fit(spec, responses, method=VB(tol=1e-10, max_iter=5000))
    print(f"flexpydcm with Dirichlet(1) priors: ELBO {ours.elbo:.4f} ({ours.n_iter} iterations)")
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps(reference))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

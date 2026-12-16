"""Recovery of a misspecified Q-matrix by the Q-matrix refinement method (Chiu, 2013).

DINA responses (guessing = slip = 0.1) to the 20 items of ``QR_TRUE_Q`` (3 attributes) with
N = 100 and 500 persons; in each of 50 replications 4 random entries of the Q-matrix are
flipped (keeping every item's q-vector non-zero). Reported: the proportion of the flipped
entries corrected, of the other entries retained, and of the replications that give back the
true Q-matrix exactly.

Run with ``uv run python benchmarks/simulate_q_refinement.py``.
"""

from __future__ import annotations

import warnings

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from compare_mcnpc_qr import QR_TRUE_Q  # noqa: E402

from flexpydcm import DINA, Model, refine_q_matrix, simulate  # noqa: E402

N_FLIPPED = 4
REPLICATIONS = 50


def misspecify(rng: np.random.Generator) -> np.ndarray:
    """``QR_TRUE_Q`` with :data:`N_FLIPPED` random entries flipped."""
    q = QR_TRUE_Q.copy()
    while (q != QR_TRUE_Q).sum() < N_FLIPPED:
        item, attribute = rng.integers(q.shape[0]), rng.integers(q.shape[1])
        if q[item, attribute] != QR_TRUE_Q[item, attribute]:
            continue
        flipped = q.copy()
        flipped[item, attribute] = 1 - flipped[item, attribute]
        if flipped[item].any():
            q = flipped
    return q


def main() -> None:
    """Print the recovery rates."""
    rows = []
    spec = Model.uniform(DINA(), q_matrix=QR_TRUE_Q)
    for n in (100, 500):
        for replication in range(REPLICATIONS):
            rng = np.random.default_rng(1000 * n + replication)
            data = simulate(spec, n, guessing=0.1, slip=0.1, seed=int(rng.integers(1 << 30)))
            provisional = misspecify(rng)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = refine_q_matrix(data.responses, q_matrix=provisional, seed=replication)
            refined = result.q_matrix.to_numpy()
            wrong = provisional != QR_TRUE_Q
            rows.append(
                (
                    n,
                    (refined[wrong] == QR_TRUE_Q[wrong]).mean(),
                    (refined[~wrong] == QR_TRUE_Q[~wrong]).mean(),
                    (refined == QR_TRUE_Q).all(),
                    result.converged,
                )
            )
    table = pd.DataFrame(rows, columns=["N", "corrected", "retained", "exact", "converged"])
    print(table.groupby("N").mean().to_string(float_format="{:.3f}".format))


if __name__ == "__main__":
    main()

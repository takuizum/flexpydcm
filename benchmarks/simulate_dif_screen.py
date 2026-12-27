"""Type I error and power of the schemes of dif_screen() on data with DIF.

Two groups of 500 persons answer 10 DINA items on two attributes; the attribute distributions
are the same. The first four items are easier in the second group (guessing 0.2 -> 0.45, slip
0.2 -> 0.1), all in the same direction, which contaminates the anchors of the other items. Per
scheme, with unadjusted likelihood ratio tests at level 0.05:

- flags: the proportion of items without DIF (type I error) and with DIF (power) flagged;
- final test: the same for p < 0.05 in ``table``, where every item is tested with the other items
  free or shared as in the final model.

Run with ``uv run python benchmarks/simulate_dif_screen.py [replications]`` (four processes).
"""

from __future__ import annotations

import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, Model, Saturated, dif_screen, simulate  # noqa: E402

Q_MATRIX = np.array([[1, 0], [0, 1]] * 2 + [[1, 1]] * 2 + [[1, 0], [0, 1]] * 2)
N_DIF = 4
SCHEMES = ("drop", "drop_sequential", "add_sequential")


def simulate_groups(seed: int, n_persons: int = 500) -> tuple[Model, pd.DataFrame, np.ndarray]:
    """Two-group model, responses and groups; the first ``N_DIF`` items differ."""
    spec = Model.uniform(DINA(), q_matrix=Q_MATRIX)
    guessing, slip = np.full(len(Q_MATRIX), 0.2), np.full(len(Q_MATRIX), 0.2)
    guessing[:N_DIF], slip[:N_DIF] = 0.45, 0.1
    data = pd.concat(
        [
            simulate(spec, n_persons, guessing=0.2, slip=0.2, seed=2 * seed).responses,
            simulate(spec, n_persons, guessing=guessing, slip=slip, seed=2 * seed + 1).responses,
        ],
        ignore_index=True,
    )
    grouped = spec.with_groups(reference=Saturated(), focal=Saturated())
    return grouped, data, np.repeat(["reference", "focal"], n_persons)


def one_replication(seed: int) -> list[list[np.ndarray]]:
    """Flags and p < 0.05 of the final tests, per scheme."""
    spec, data, group = simulate_groups(seed)
    rows = []
    for scheme in SCHEMES:
        screen = dif_screen(
            spec, data, group=group, scheme=scheme, test="lr", p_adjust="none", se=None
        )
        rows.append([screen.table["flagged"].to_numpy(), screen.table["p"].to_numpy() < 0.05])
    return rows


def main(n_replications: int = 100) -> None:
    """Print the rejection rates."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(4, mp_context=context) as pool:
        results = np.array(list(pool.map(one_replication, range(n_replications), chunksize=5)))
    print(f"{n_replications} replications, level 0.05")
    for s, scheme in enumerate(SCHEMES):
        for k, name in enumerate(("flags", "final test")):
            rejected = results[:, s, k]
            print(
                f"{scheme:16s} {name:10s} type I error {rejected[:, N_DIF:].mean():.3f}  "
                f"power {rejected[:, :N_DIF].mean():.3f}"
            )


if __name__ == "__main__":
    main(*(int(value) for value in sys.argv[1:2]))

"""Bias of equated scores within the latent classes, for one transformation and for local equating.

Two forms of 15 items without common items are answered by populations with different distributions
of the attributes, fitted separately and equated. The criterion of a class is the transformation
that equates the true distributions of the total scores within the class. Reported are, per class,
the bias and the root mean squared error over the replications, weighted by the true distribution of
the new form's scores, of ``method="local"`` and of ``method="equipercentile"`` in the population of
the new form.

Run with ``uv run python benchmarks/simulate_equating.py [n_replications]``.
"""

from __future__ import annotations

import sys

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, Model, equate_observed_scores, fit, simulate  # noqa: E402
from flexpydcm._equating import equipercentile, lord_wingersky  # noqa: E402

ROWS = [[1, 0], [0, 1], [1, 1]] * 5
GUESSING = {"new": 0.25, "old": 0.15}
SLIP = {"new": 0.1, "old": 0.2}
CLASS_PROBS = {"new": [0.4, 0.2, 0.2, 0.2], "old": [0.1, 0.2, 0.2, 0.5]}
PATTERNS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


def form(name: str) -> Model:
    """Return the DINA model of one form."""
    items = [f"{name}{j + 1}" for j in range(len(ROWS))]
    return Model.uniform(DINA(), q_matrix=pd.DataFrame(ROWS, items, ["A1", "A2"]))


def true_distribution(name: str) -> np.ndarray:
    """Return the distribution of the total score per class from the true probabilities."""
    mastered = (np.sum(ROWS, axis=1) == PATTERNS @ np.array(ROWS).T).T
    success = np.where(mastered, 1 - SLIP[name], GUESSING[name])
    return lord_wingersky([np.vstack([1 - p, p]) for p in success])


def main(replications: int) -> None:
    """Print the bias and the root mean squared error of both methods."""
    x, y = true_distribution("new"), true_distribution("old")
    criterion = np.column_stack([equipercentile(x[:, c], y[:, c]) for c in range(4)])
    for n_persons in (500, 2000):
        errors: dict[str, list[np.ndarray]] = {"local": [], "equipercentile": []}
        for seed in range(replications):
            new, old = (
                fit(
                    form(name),
                    simulate(
                        form(name),
                        n_persons,
                        guessing=GUESSING[name],
                        slip=SLIP[name],
                        class_probs=CLASS_PROBS[name],
                        seed=2 * seed + g,
                    ).responses,
                    se=None,
                )
                for g, name in enumerate(("new", "old"))
            )
            local = equate_observed_scores(new, old, method="local").table
            wide = local.pivot(index="score", columns="pattern", values="equated").to_numpy()
            errors["local"].append(wide - criterion)
            one = equate_observed_scores(new, old).table["equated"].to_numpy()
            errors["equipercentile"].append(one[:, None] - criterion)
        for method, values in errors.items():
            bias = (x * np.mean(values, axis=0)).sum(axis=0)
            rmse = np.sqrt((x * np.mean(np.square(values), axis=0)).sum(axis=0))
            print(
                f"N={n_persons} {method:14} bias {bias.round(2)} RMSE {rmse.round(2)}", flush=True
            )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)

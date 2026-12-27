"""Bias of equated scores within the latent classes, for one transformation and for local equating.

Two forms of 15 items without common items are answered by populations with different distributions
of the attributes, fitted separately and equated. The true transformation of a class equates the
true distributions of the total scores within the class (van der Linden, 2002, Eq. 18). Reported
are, per class, the bias and the root mean squared error over the replications

- of the transformations, weighted by the true distribution of the new form's scores: "local" is
  that of the class, "one for all" that of ``method="equipercentile"`` in the new form's population;
- of the equated scores of the persons in their true class (Eq. 17), whose class is not known: with
  the local transformation of the class with the highest posterior probability ("MAP", as Eq. 19),
  with the mean of all local transformations over the posterior ("posterior mean", Eq. 20) and with
  "one for all".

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


def summarize(label: str, bias: np.ndarray, mse: np.ndarray) -> None:
    """Print one row of the results."""
    print(f"{label:32} bias {bias.round(2)} RMSE {np.sqrt(mse).round(2)}", flush=True)


def main(replications: int) -> None:
    """Print the bias and the root mean squared error of all methods."""
    x, y = true_distribution("new"), true_distribution("old")
    criterion = np.column_stack([equipercentile(x[:, c], y[:, c]) for c in range(4)])
    for n_persons in (500, 2000):
        errors: dict[str, list[np.ndarray]] = {"local": [], "one for all": []}
        persons: dict[str, list[np.ndarray]] = {"MAP": [], "posterior mean": [], "one for all": []}
        true_classes = []
        for seed in range(replications):
            samples, fits = [], []
            for g, name in enumerate(("new", "old")):
                sample = simulate(
                    form(name),
                    n_persons,
                    guessing=GUESSING[name],
                    slip=SLIP[name],
                    class_probs=CLASS_PROBS[name],
                    seed=2 * seed + g,
                )
                samples.append(sample)
                fits.append(fit(form(name), sample.responses, se=None))
            new, old = fits
            local = equate_observed_scores(new, old, method="local").table
            wide = local.pivot(index="score", columns="pattern", values="equated").to_numpy()
            one = equate_observed_scores(new, old).table["equated"].to_numpy()
            errors["local"].append(wide - criterion)
            errors["one for all"].append(one[:, None] - criterion)

            order = np.argsort(new.classes["pattern"])
            posterior = new.posterior[:, order]
            score = samples[0].responses.sum(axis=1).to_numpy().astype(int)
            true_class = samples[0].attributes.to_numpy().astype(int) @ np.array([2, 1])
            true_classes.append(true_class)
            truth = criterion[score, true_class]
            persons["MAP"].append(wide[score, posterior.argmax(axis=1)] - truth)
            persons["posterior mean"].append((posterior * wide[score]).sum(axis=1) - truth)
            persons["one for all"].append(one[score] - truth)
        for method, values in errors.items():
            bias = (x * np.mean(values, axis=0)).sum(axis=0)
            mse = (x * np.mean(np.square(values), axis=0)).sum(axis=0)
            summarize(f"N={n_persons} function {method}", bias, mse)
        classes = np.concatenate(true_classes)
        for method, values in persons.items():
            error = np.concatenate(values)
            by_class = [error[classes == c] for c in range(4)]
            summarize(
                f"N={n_persons} persons {method}",
                np.array([e.mean() for e in by_class]),
                np.array([(e**2).mean() for e in by_class]),
            )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)

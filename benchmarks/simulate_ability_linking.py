"""Precision of the linked ability by the number of attributes.

Two populations with ability N(0.5, 0.8^2) and N(0, 1) answer different forms with four DINA items
per attribute. The attributes have the same intercepts and slopes in both. For every method of
``link_abilities()`` the bias, the standard deviation over the samples, the median standard error,
the coverage of the 95% intervals of A and B, and the rejection rate of the 5% test of invariance
are printed. Samples whose higher-order model has no usable covariance are counted and left out.

Run with ``uv run python benchmarks/simulate_ability_linking.py [slopes n_attributes n_persons]``,
e.g. ``free 4 1000`` for one condition.
"""

from __future__ import annotations

import sys
import warnings

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from compare_ability_linking import A, B, class_probs, form  # noqa: E402

from flexpydcm import EM, fit, link_abilities, simulate  # noqa: E402
from flexpydcm.errors import SpecificationError  # noqa: E402

METHODS = ("minimum_distance", "haebara", "stocking_lord")
FREE = np.array([1.5, 1.0, 2.0, 1.2, 1.8, 1.4])
INTERCEPTS = np.array([0.6, -0.4, 0.2, 0.9, -0.8, 0.0])


def condition(slopes: str, n_attributes: int, n_persons: int, replications: int = 300) -> None:
    """Print the results of one condition."""
    true_slopes = FREE[:n_attributes] if slopes == "free" else np.full(n_attributes, 1.5)
    populations = {"s": (B, A), "t": (0.0, 1.0)}
    rows: dict[str, list[list[float]]] = {method: [] for method in METHODS}
    failed = 0
    for seed in range(replications):
        fits = []
        for g, (name, (mean, sd)) in enumerate(populations.items()):
            spec = form(n_attributes, name, slopes=slopes)
            proportions = class_probs(true_slopes, INTERCEPTS[:n_attributes], mean, sd)
            data = simulate(spec, n_persons, class_probs=proportions, seed=2 * seed + g)
            fits.append(fit(spec, data.responses, method=EM(tol=1e-6, max_iter=5000)))
        try:
            links = [link_abilities(*fits, method=method) for method in METHODS]  # type: ignore[arg-type]
        except SpecificationError:
            failed += 1
            continue
        for link in links:
            rows[link.method].append([link.A, link.B, link.A_se, link.B_se, link.p])
    report(f"{slopes:5} K={n_attributes} N={n_persons}", rows, failed, replications)


def report(label: str, rows: dict[str, list[list[float]]], failed: int, replications: int) -> None:
    """Print the summary of every method; the rows are A, B, their standard errors and p."""
    for method, values in rows.items():
        estimate = np.array(values)
        valid = np.isfinite(estimate[:, 2])
        x = estimate[valid]
        parts = []
        for k, (name, true) in enumerate((("A", A), ("B", B))):
            covered = np.abs(x[:, k] - true) <= 1.959964 * x[:, k + 2]
            parts.append(
                f"{name}: median {np.median(x[:, k]):.3f} mean {x[:, k].mean():.3f} "
                f"SD {x[:, k].std(ddof=1):.3f} SE {np.median(x[:, k + 2]):.3f} "
                f"coverage {covered.mean():.3f}"
            )
        p = x[np.isfinite(x[:, 4]), 4]
        test = f"; test rejects {(p < 0.05).mean():.3f}" if len(p) else ""
        print(
            f"{label} {method:16} "
            f"(failed {failed + int((~valid).sum())}/{replications}) {'; '.join(parts)}{test}",
            flush=True,
        )


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if len(sys.argv) > 3:
        condition(sys.argv[1], *map(int, sys.argv[2:]))
    else:
        for constraint in ("free", "equal"):
            for size in (3, 4, 6):
                for persons in (1000, 3000):
                    condition(constraint, size, persons)

"""Precision of the ability linked by polytomous attributes.

As ``benchmarks/simulate_ability_linking.py``, with attributes of three or more levels: two
populations with ability N(0.5, 0.8^2) and N(0, 1) answer different forms with four DINA items per
level of every attribute.

Run with ``uv run python benchmarks/simulate_polytomous_ability_linking.py [levels n_persons]``,
e.g. ``3,3,3 1000`` for one condition.
"""

from __future__ import annotations

import sys
import warnings

import jax

jax.config.update("jax_enable_x64", True)

from compare_polytomous_ability_linking import (  # noqa: E402
    LEVELS,
    SLOPES,
    STEPS,
    A,
    B,
    class_probs,
    form,
)
from simulate_ability_linking import METHODS, report  # noqa: E402

from flexpydcm import EM, fit, link_abilities, simulate  # noqa: E402
from flexpydcm.errors import SpecificationError  # noqa: E402

CONDITIONS = {
    (3, 3, 3): ([[0.6, -0.7], [0.4, -0.3], [0.3, 0.2]], [1.4, 1.6, 1.2]),
    LEVELS: (STEPS, SLOPES),
}
"""Steps and slopes of the attributes by their levels."""


def condition(levels: tuple[int, ...], n_persons: int, replications: int = 300) -> None:
    """Print the results of one condition."""
    steps, slopes = CONDITIONS[levels]
    rows: dict[str, list[list[float]]] = {method: [] for method in METHODS}
    failed = 0
    for seed in range(replications):
        fits = []
        for g, (name, mean, sd) in enumerate([("s", B, A), ("t", 0.0, 1.0)]):
            spec = form(levels, name)
            proportions = class_probs(levels, steps, slopes, mean, sd)
            data = simulate(spec, n_persons, class_probs=proportions, seed=2 * seed + g)
            fits.append(fit(spec, data.responses, method=EM(tol=1e-6, max_iter=5000)))
        try:
            links = [link_abilities(*fits, method=method) for method in METHODS]  # type: ignore[arg-type]
        except SpecificationError:
            failed += 1
            continue
        for link in links:
            rows[link.method].append([link.A, link.B, link.A_se, link.B_se, link.p])
    report(f"levels {levels} N={n_persons}", rows, failed, replications)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if len(sys.argv) > 2:
        condition(tuple(int(m) for m in sys.argv[1].split(",")), int(sys.argv[2]))
    else:
        for chosen in CONDITIONS:
            for persons in (1000, 3000):
                condition(chosen, persons)

"""Coverage of the ability constants along a chain of three forms.

Populations with ability N(1, 0.7^2), N(0.5, 0.8^2) and N(0, 1) answer forms that measure the
attributes 1 to 5, 2 to 6 and 3 to 7, with four DINA items per attribute. For every method of
``chain_ability_links()`` the mean, the standard deviation over the samples, the median standard
error and the coverage of the 95% intervals are printed for the constants of the first form, and for
the growth, the difference between the means of the first and the second form. "Independent links"
are the intervals that ignore that both links use the estimates of the second form.

Run with ``uv run python benchmarks/simulate_ability_chain.py [n_persons ...]``.
"""

from __future__ import annotations

import sys
import warnings

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from compare_ability_linking import CHAIN, fit_chain  # noqa: E402

from flexpydcm import AbilityChainResult, chain_ability_links  # noqa: E402
from flexpydcm.errors import SpecificationError  # noqa: E402

METHODS = ("minimum_distance", "haebara", "stocking_lord")
TRUE = {
    "A": CHAIN["first"][1],
    "B": CHAIN["first"][0],
    "growth": CHAIN["first"][0] - CHAIN["second"][0],
}


def independent(chain: AbilityChainResult) -> np.ndarray:
    """Return the standard errors of A, B and the growth from the covariances within the links."""
    first, second = chain.links
    J = np.array(
        [
            [second.A, 0.0, first.A, 0.0],
            [0.0, second.A, first.B, 1.0],
            [0.0, second.A, first.B, 0.0],
        ]
    )
    V = np.zeros((4, 4))
    V[:2, :2], V[2:, 2:] = first.vcov, second.vcov
    se: np.ndarray = np.sqrt(np.diag(J @ V @ J.T))
    return se


def condition(n_persons: int, replications: int = 300) -> None:
    """Print the results of one sample size."""
    rows: dict[str, list[np.ndarray]] = {method: [] for method in METHODS}
    failed = 0
    contrast = np.zeros((3, 6))
    contrast[0, 0] = contrast[1, 1] = contrast[2, 1] = 1.0
    contrast[2, 3] = -1.0
    for seed in range(replications):
        fits = fit_chain(n_persons, seed)
        try:
            chains = [chain_ability_links(fits, method=method) for method in METHODS]  # type: ignore[arg-type]
        except SpecificationError:
            failed += 1
            continue
        for method, chain in zip(METHODS, chains, strict=True):
            constants = chain.table[["A", "B"]].to_numpy().ravel()
            se = np.sqrt(np.diag(contrast @ chain.vcov @ contrast.T))
            rows[method].append(np.concatenate([contrast @ constants, se, independent(chain)]))
    for method, values in rows.items():
        x = np.array(values)
        valid = np.isfinite(x).all(axis=1)
        x = x[valid]
        print(f"N={n_persons} {method} (failed {failed + int((~valid).sum())}/{replications})")
        for k, (name, true) in enumerate(TRUE.items()):
            error = np.abs(x[:, k] - true)
            covered, naive = ((error <= 1.959964 * x[:, k + s]).mean() for s in (3, 6))
            print(
                f"  {name:6} true {true:.3f} mean {x[:, k].mean():.3f} "
                f"SD {x[:, k].std(ddof=1):.3f} SE {np.median(x[:, k + 3]):.3f} "
                f"coverage {covered:.3f}; independent links "
                f"SE {np.median(x[:, k + 6]):.3f} coverage {naive:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for size in [int(arg) for arg in sys.argv[1:]] or [1000, 3000]:
        condition(size)

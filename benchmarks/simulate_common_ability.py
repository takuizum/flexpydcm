"""Precision of the ability means and SDs of a common ability, against linking separate fits.

Two groups with ability N(0, 1) and N(0.5, 0.8^2) answer the same form with four DINA items per
attribute. The mean and standard deviation of the second group are estimated in the model with a
common ability (``Model.with_common_ability``) and by linking the separate abilities of the groups
(``link_abilities()``, minimum distance). Printed are the median, the standard deviation over the
samples, the median standard error and the coverage of the 95% intervals, the samples without
finite standard errors, and the rejection rate of the 5% likelihood ratio test of the common
structure, which is true here.

Run with ``uv run python benchmarks/simulate_common_ability.py [slopes n_attributes n_persons]``,
e.g. ``free 4 1000`` for one condition; ``n_persons`` is the size of each group.
"""

from __future__ import annotations

import sys
import warnings

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import (  # noqa: E402
    DINA,
    EM,
    HigherOrder,
    Model,
    fit,
    link_abilities,
    lr_test,
)
from flexpydcm.errors import SpecificationError  # noqa: E402

MEAN, SD = 0.5, 0.8
SLOPES = np.array([1.5, 1.0, 2.0, 1.2, 1.8, 1.4])
INTERCEPTS = np.array([0.6, -0.4, 0.2, 0.9, -0.8, 0.0])


def responses(slopes: np.ndarray, n_persons: int, seed: int) -> np.ndarray:
    """Draw the responses of both groups (guessing and slip 0.15)."""
    rng = np.random.default_rng(seed)
    theta = np.concatenate([rng.normal(0, 1, n_persons), rng.normal(MEAN, SD, n_persons)])
    p = 1 / (1 + np.exp(-(theta[:, None] * slopes + INTERCEPTS[: len(slopes)])))
    mastered = np.repeat(rng.random(p.shape) < p, 4, axis=1)
    return (rng.random(mastered.shape) < np.where(mastered, 0.85, 0.15)).astype(float)


def condition(slopes: str, n_attributes: int, n_persons: int, replications: int = 300) -> None:
    """Print the results of one condition."""
    true_slopes = SLOPES[:n_attributes] if slopes == "free" else np.full(n_attributes, 1.5)
    latent = HigherOrder(slopes=slopes)  # type: ignore[arg-type]
    separate = Model.uniform(
        DINA(), q_matrix=np.repeat(np.eye(n_attributes, dtype=int), 4, axis=0)
    ).with_groups(first=latent, second=latent)
    group = np.repeat(["first", "second"], n_persons)
    method = EM(tol=1e-6, max_iter=5000, squarem=True)
    rows: dict[str, list[list[float]]] = {"common ability": [], "link_abilities": []}
    p_values = []
    for seed in range(replications):
        x = responses(true_slopes, n_persons, seed)
        common = fit(separate.with_common_ability(), x, group=group, method=method)
        own = fit(separate, x, group=group, method=method)
        second = common.ability.iloc[1]
        rows["common ability"].append(
            [second["mean"], second["sd"], second["mean_se"], second["sd_se"]]
        )
        p_values.append(lr_test(common, own)["p"].iloc[1])
        try:
            link = link_abilities(own, own, source_group="second", target_group="first")
            rows["link_abilities"].append([link.B, link.A, link.B_se, link.A_se])
        except SpecificationError:
            rows["link_abilities"].append([np.nan] * 4)
    for name, values in rows.items():
        estimate = np.array(values)
        valid = np.isfinite(estimate).all(axis=1)
        x = estimate[valid]
        parts = []
        for k, (label, true) in enumerate((("mean", MEAN), ("sd", SD))):
            covered = np.abs(x[:, k] - true) <= 1.959964 * x[:, k + 2]
            parts.append(
                f"{label}: median {np.median(x[:, k]):.3f} SD {x[:, k].std(ddof=1):.3f} "
                f"SE {np.median(x[:, k + 2]):.3f} coverage {covered.mean():.3f}"
            )
        print(
            f"{slopes:5} K={n_attributes} N={n_persons} {name:15} "
            f"(no SE {int((~valid).sum())}/{replications}) {'; '.join(parts)}",
            flush=True,
        )
    rejected = float(np.mean(np.array(p_values) < 0.05))
    print(f"{slopes:5} K={n_attributes} N={n_persons} LR test rejects {rejected:.3f}", flush=True)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if len(sys.argv) > 3:
        condition(sys.argv[1], *map(int, sys.argv[2:]))
    else:
        for constraint, size in (("free", 4), ("free", 6), ("equal", 4)):
            for persons in (500, 1000, 3000):
                condition(constraint, size, persons)

"""Error rates of the screening of common items.

Two forms with 6 common and 6 new items each are answered by populations with different
distributions of the attributes, and fitted separately. Without drift the unadjusted 5% Wald tests
of ``screen_common_items()`` should reject about 5% of the common items; with drift in one item (its
guessing probability rises from 0.2 to 0.35) they should find it. The estimates of the other common
items should not depend on the population: their mean difference between the fits should be 0.

Run with ``uv run python benchmarks/simulate_common_item_screening.py [model n_persons]``, e.g.
``GDINA 2000`` for one condition (about 2 minutes each).
"""

from __future__ import annotations

import sys
import warnings

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import (  # noqa: E402
    DINA,
    EM,
    GDINA,
    CommonItemScreeningResult,
    Model,
    fit,
    screen_common_items,
    simulate,
)

COMMON = [f"c{j + 1}" for j in range(6)]
REQUIRED = [[1, 0], [0, 1], [1, 1]] * 4
CLASS_PROBS = ([0.4, 0.2, 0.2, 0.2], [0.1, 0.2, 0.2, 0.5])
DRIFT_ITEM = 1


def form(model, name):  # type: ignore[no-untyped-def]
    """Six common items and six items of the form."""
    items = [*COMMON, *(f"{name}{j + 1}" for j in range(6))]
    return Model.uniform(model, q_matrix=pd.DataFrame(REQUIRED, index=items, columns=["A1", "A2"]))


def sample(model, name, n_persons, drift, seed):  # type: ignore[no-untyped-def]
    """Fit one form to a simulated sample of its population."""
    g = ("a", "b").index(name)
    guessing = np.full(12, 0.2)
    if drift:
        guessing[DRIFT_ITEM] = 0.35
    spec = form(model, name)
    data = simulate(
        spec, n_persons, guessing=guessing, class_probs=CLASS_PROBS[g], seed=2 * seed + g
    )
    return fit(spec, data.responses, method=EM(tol=1e-6))


def condition(model, n_persons: int, replications: int = 200) -> None:  # type: ignore[no-untyped-def]
    """Print the rejection rates, the largest mean difference and the mean RMSD."""
    results: dict[bool, list[CommonItemScreeningResult]] = {False: [], True: []}
    for seed in range(replications):
        target = sample(model, "a", n_persons, False, seed)
        for drift, runs in results.items():
            source = sample(model, "b", n_persons, drift, seed)
            runs.append(screen_common_items(source, target, p_adjust="none"))
    others = np.arange(len(COMMON)) != DRIFT_ITEM
    for drift, runs in results.items():
        p = np.array([run.table["p"] for run in runs])
        rmsd = np.mean([run.table["rmsd"] for run in runs], axis=0)
        difference = np.array([run.parameters["difference"] for run in runs])
        z = difference.mean(axis=0) / (difference.std(axis=0, ddof=1) / np.sqrt(replications))
        largest = np.abs(difference.mean(axis=0))
        name = COMMON[DRIFT_ITEM]
        kept = (runs[0].parameters["item"] != COMMON[DRIFT_ITEM]).to_numpy()
        valid = p[:, others][np.isfinite(p[:, others])]
        print(
            f"{type(model).__name__:5} N={n_persons} drift={drift!s:5} other items rejected "
            f"{(valid < 0.05).mean():.3f} (NaN {np.isnan(p).mean():.3f}), {name} "
            f"rejected {np.nanmean(p[:, DRIFT_ITEM] < 0.05):.3f}; other items: mean difference at "
            f"most {largest[kept].max():.4f} (|z| <= {np.abs(z[kept]).max():.1f}), "
            f"mean RMSD {rmsd[others].mean():.3f}; {name} RMSD {rmsd[DRIFT_ITEM]:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    MODELS = {"DINA": DINA(), "GDINA": GDINA()}
    if len(sys.argv) > 2:
        condition(MODELS[sys.argv[1]], int(sys.argv[2]))
    else:
        for item_model in MODELS.values():
            for size in (500, 2000):
                condition(item_model, size)

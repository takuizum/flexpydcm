r"""Modes of an MC-DINA posterior by enumeration, and the modes that Gibbs chains visit.

A few response patterns with 10 persons each (5 items of 2 to 4 options, 2 attributes, uniform
priors). Persons with the same responses are exchangeable, so the posterior of the class memberships
with the parameters integrated out,

.. math::

    p(z \mid x) \propto \prod_{j,g} \frac{\prod_h \Gamma(1 + n_{jgh})}{\Gamma(H_j + n_{jg\cdot})}
    \prod_c \Gamma(1 + n_c),

depends only on the table of the numbers of persons per response pattern and class. All tables
are enumerated (286 per pattern). A mode is a local maximum of the probability of the tables
under moves of one person to another class, and its mass is that of the tables whose steepest
ascent ends there. The chains of ``fit_gibbs`` are then assigned to the modes draw by draw, with and
without ``relabel=True``. Neither the enumeration nor the assignment uses the kernel.

    uv run python benchmarks/enumerate_gibbs_modes.py

About two minutes and 4 GB of memory.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.scipy.special import gammaln, logsumexp

jax.config.update("jax_enable_x64", True)

from simulate_gibbs_sbc import OPTION_VECTORS  # noqa: E402

from flexpydcm import Model  # noqa: E402
from flexpydcm.errors import ConvergenceWarning  # noqa: E402
from flexpydcm.experimental import ExperimentalWarning, fit_gibbs  # noqa: E402

PATTERNS = np.array([[0, 0, 1, 0, 0], [1, 1, 1, 1, 3], [1, 2, 0, 0, 1]])  # options, from 0
N_EACH, N_CLASSES = 10, 4
CLASSES = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
N_CHAINS, N_DRAWS, N_WARMUP = 200, 2000, 500


def item_groups() -> list[tuple[np.ndarray, int]]:
    """Group of every class and number of options of every item.

    A class belongs to the group of the coded option with the most attributes that it has all of.
    """
    items = []
    for vectors in OPTION_VECTORS.values():
        coded = sorted({tuple(v) for v in vectors}, key=sum)
        group = [
            max(
                (g for g, v in enumerate(coded) if (row >= np.array(v)).all()),
                key=lambda g: sum(coded[g]),
            )
            for row in CLASSES
        ]
        items.append((np.array(group), len(vectors)))
    return items


def main() -> None:
    warnings.simplefilter("ignore", ExperimentalWarning)
    warnings.simplefilter("ignore", ConvergenceWarning)
    grid = np.indices((N_EACH + 1,) * N_CLASSES).reshape(N_CLASSES, -1).T
    rows = grid[grid.sum(axis=1) == N_EACH]  # (R, C): persons of one pattern per class
    n_rows, n_patterns = len(rows), len(PATTERNS)
    number = {tuple(row): r for r, row in enumerate(rows)}
    items = item_groups()

    @jax.jit
    def log_weight(tables: jax.Array) -> jax.Array:
        """Log probability of tables (..., patterns, classes), up to a constant."""
        total = gammaln(1.0 + tables.sum(axis=-2)).sum(axis=-1)
        total -= gammaln(1.0 + tables).sum(axis=(-1, -2))  # persons to choose for the table
        for j, (group, n_options) in enumerate(items):
            chosen = jnp.asarray(np.eye(n_options)[PATTERNS[:, j]])
            members = jnp.asarray(np.eye(group.max() + 1)[group])
            counts = jnp.einsum("...pc,ph,cg->...gh", tables, chosen, members)
            total += gammaln(1.0 + counts).sum(axis=(-1, -2))
            total -= gammaln(n_options + counts.sum(axis=-1)).sum(axis=-1)
        return total

    second, third = np.divmod(np.arange(n_rows**2), n_rows)
    blocks = []
    for first in range(n_rows):
        index = np.stack([np.full(n_rows**2, first), second, third], axis=1)
        blocks.append(np.asarray(log_weight(jnp.asarray(rows[index], dtype=float))))
    log_probs = np.concatenate(blocks)
    log_probs -= float(logsumexp(jnp.asarray(log_probs)))

    # Steepest ascent under moves of one person, then follow the pointers to the maxima.
    best, target = log_probs.copy(), np.arange(len(log_probs))
    shape = (n_rows,) * n_patterns
    cube = log_probs.reshape(shape)
    here = np.arange(len(log_probs)).reshape(shape)
    for source in range(N_CLASSES):
        for goal in range(N_CLASSES):
            if source == goal:
                continue
            step = np.eye(N_CLASSES, dtype=int)[goal] - np.eye(N_CLASSES, dtype=int)[source]
            neighbour = np.array([number.get(tuple(row + step), r) for r, row in enumerate(rows)])
            for axis in range(n_patterns):
                value = np.take(cube, neighbour, axis=axis).ravel()
                better = value > best
                best[better] = value[better]
                target[better] = np.take(here, neighbour, axis=axis).ravel()[better]
    while (target[target] != target).any():
        target = target[target]
    mass = np.bincount(target, weights=np.exp(log_probs), minlength=len(target))
    print(f"{len(log_probs)} tables, {(target == np.arange(len(target))).sum()} modes")

    index = [(item, h) for item, vectors in OPTION_VECTORS.items() for h in range(len(vectors))]
    spec = Model.mc_dina(
        q_matrix=pd.DataFrame(
            [vector for vectors in OPTION_VECTORS.values() for vector in vectors],
            index=pd.MultiIndex.from_tuples(index),
            columns=["A1", "A2"],
        )
    )
    data = np.repeat(PATTERNS, N_EACH, axis=0)
    visits = {}
    for relabel in (False, True):
        fitted = fit_gibbs(
            spec,
            data,
            key=jax.random.key(0),
            n_chains=N_CHAINS,
            n_warmup=N_WARMUP,
            n_draws=N_DRAWS,
            store_classes=True,
            relabel=relabel,
        )
        members = fitted.classes.reshape(N_CHAINS, N_DRAWS, n_patterns, N_EACH, 1)
        tables = (members == np.arange(N_CLASSES)).sum(axis=3)
        lookup = np.zeros((N_EACH + 1,) * N_CLASSES, dtype=int)
        lookup[tuple(rows.T)] = np.arange(n_rows)
        visited = lookup[tuple(np.moveaxis(tables, -1, 0))] @ n_rows ** np.arange(n_patterns)[::-1]
        visits[relabel] = target[visited]
    share = {
        relabel: np.bincount(v.ravel(), minlength=len(mass)) / v.size
        for relabel, v in visits.items()
    }
    modes = np.flatnonzero((mass > 0.002) | (share[False] > 0.002) | (share[True] > 0.002))
    modes = modes[np.argsort(-mass[modes])]
    print(f"{'mode':>4} {'exact':>7} {'usual':>7} {'(se)':>7} {'relabel':>7} {'(se)':>7}  table")
    for i, m in enumerate(modes):
        usual, moved = ((visits[relabel] == m).mean(axis=1) for relabel in (False, True))
        table = rows[np.array(np.unravel_index(m, shape))].tolist()
        print(
            f"{i:4d} {mass[m]:7.5f} {usual.mean():7.4f} {usual.std() / N_CHAINS**0.5:7.4f} "
            f"{moved.mean():7.4f} {moved.std() / N_CHAINS**0.5:7.4f}  {table}"
        )
    for relabel, name in ((False, "usual"), (True, "relabel")):
        v = visits[relabel]
        stays = (v[:, 1:] == v[:, :1]).all(axis=1).mean()
        print(
            f"{name}: {stays:.1%} of the chains stay in one mode for {N_DRAWS} sweeps; "
            f"total variation from the exact masses {0.5 * abs(share[relabel] - mass).sum():.4f}"
        )


if __name__ == "__main__":
    main()

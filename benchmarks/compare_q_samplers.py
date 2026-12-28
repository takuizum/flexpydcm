r"""Compare three samplers of the Q-matrix of the DINA model from random starting values.

- ``collapsed``: the sampler of ``estimate_q_matrix_gibbs()``, which draws the rows with the
  persons' classes summed out and exchanges rows.
- ``entries``: every entry in turn given the classes, as in the constrained Gibbs sampler of Chen,
  Culpepper, Chen & Douglas (2018).
- ``columns``: Metropolis steps that replace ``2 K`` random entries of a column, uniform over the
  permitted columns, given the classes, one per attribute and sweep, in the manner of the second
  proposal of the same paper.

The other steps are the same. The last two follow the description in the paper and were not compared
with the authors' code. The design is the one of the paper with 18 items, 4 attributes (two identity
matrices, the six pairs and the four triples) and uniform classes; guessing and slip are 0.2 here.
All samplers use its permitted set. For every chain: is the true Q-matrix (up to the order of the
attributes) the one drawn most often in the second half, and at which sweep is it first drawn?

    uv run python benchmarks/compare_q_samplers.py --n-persons 500
    uv run python benchmarks/compare_q_samplers.py --n-persons 4000 --sampler entries
"""

from __future__ import annotations

import argparse
import itertools
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, BetaPrior, DirichletPrior  # noqa: E402
from flexpydcm.experimental import _gibbs_q  # noqa: E402
from flexpydcm.experimental._gibbs_q import QData, QState  # noqa: E402
from flexpydcm.experimental.gibbs_q import (  # noqa: E402
    _candidates,
    make_data,
    posterior_mode,
    random_q_matrix,
)

K = 4
MIDDLE = [row for row in itertools.product((0, 1), repeat=K) if sum(row) in (2, 3)]
Q_MATRIX = np.vstack([np.eye(K, dtype=int), np.eye(K, dtype=int), MIDDLE])
WEIGHTS = 2 ** np.arange(K)[::-1]


def row_logliks(state: QState, data: QData) -> jax.Array:
    """Log-likelihood of every item with every candidate row given the classes, (J, R)."""
    of_class = jax.nn.one_hot(state.classes, data.ideal.shape[1], dtype=float)
    right, wrong = data.correct.T @ of_class, data.incorrect.T @ of_class  # (J, C)
    guessing, slip = state.guessing[:, None], state.slip[:, None]
    without = right * jnp.log(guessing) + wrong * jnp.log1p(-guessing)
    with_ = right * jnp.log1p(-slip) + wrong * jnp.log(slip)
    logliks: jax.Array = without @ (1 - data.ideal).T + with_ @ data.ideal.T
    return logliks


def update_entries(key: jax.Array, state: QState, data: QData) -> jax.Array:
    """Draw every entry given the others and the classes; an entry that is not free stays."""
    logliks = row_logliks(state, data)
    n_items = len(state.rows)

    def update(carry: tuple[jax.Array, jax.Array], x: tuple[jax.Array, ...]) -> tuple:
        rows, totals = carry
        j, weight, key = x
        old = rows[j]
        # The row number plus one is the row in binary digits; 0 is the row without attributes.
        other = ((old + 1) ^ weight) - 1
        rest = totals - data.features[old]
        is_free = (other >= 0) & (rest + data.features[other] >= data.minimum).all()
        p = jax.nn.sigmoid(logliks[j, other] - logliks[j, old])
        new = jnp.where(is_free & (jax.random.uniform(key) < p), other, old)
        return (rows.at[j].set(new), rest + data.features[new]), None

    j, k = jnp.divmod(jnp.arange(n_items * K), K)
    start = (state.rows, data.features[state.rows].sum(axis=0))
    keys = jax.random.split(key, n_items * K)
    (rows, _), _ = jax.lax.scan(update, start, (j, jnp.asarray(WEIGHTS)[k], keys))
    return rows


def update_columns(key: jax.Array, state: QState, data: QData) -> jax.Array:
    """Replace 2 K entries of every column by a permitted choice, accepted by Metropolis."""
    logliks = row_logliks(state, data)
    n_items, size = len(state.rows), 2 * K
    choices = jnp.asarray(list(itertools.product((0, 1), repeat=size)))

    def update(rows: jax.Array, x: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, None]:
        weight, key = x
        item_key, choice_key, accept_key = jax.random.split(key, 3)
        items = jax.random.choice(item_key, n_items, (size,), replace=False)
        numbers = rows[items] + 1
        proposed = (numbers & ~weight) + weight * choices - 1  # (2^size, size)
        rest = data.features[rows].sum(axis=0) - data.features[rows[items]].sum(axis=0)
        totals = rest + data.features[proposed].sum(axis=1)
        permitted = (proposed >= 0).all(axis=1) & (totals >= data.minimum).all(axis=1)
        new = proposed[jax.random.categorical(choice_key, jnp.where(permitted, 0.0, -jnp.inf))]
        gain = (logliks[items, new] - logliks[items, rows[items]]).sum()
        accept = jnp.log(jax.random.uniform(accept_key)) < gain
        return rows.at[items].set(jnp.where(accept, new, rows[items])), None

    rows, _ = jax.lax.scan(update, state.rows, (jnp.asarray(WEIGHTS), jax.random.split(key, K)))
    return rows


def conditional(update):  # type: ignore[no-untyped-def]
    """Sweep that draws the parameters, the classes, and the Q-matrix given the classes."""

    def sweep(key: jax.Array, state: QState, data: QData) -> QState:
        parameter_key, class_key, row_key = jax.random.split(key, 3)
        state = _gibbs_q.draw_parameters(parameter_key, state, data)
        state = _gibbs_q.draw_state_classes(class_key, state)
        rows = update(row_key, state, data)
        joint = _gibbs_q._log_joint(rows, state.guessing, state.slip, state.log_class_probs, data)
        return state._replace(rows=rows, log_joint=joint)

    return sweep


SAMPLERS = {
    "collapsed": _gibbs_q.sweep,
    "entries": conditional(update_entries),
    "columns": conditional(update_columns),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampler", choices=SAMPLERS, nargs="*", default=list(SAMPLERS))
    parser.add_argument("--n-persons", type=int, default=500)
    parser.add_argument("--n-data-sets", type=int, default=10)
    parser.add_argument("--n-chains", type=int, default=2)
    parser.add_argument("--n-sweeps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    truth = posterior_mode(Q_MATRIX[None])[0]
    for name in args.sampler:
        begin, found, first = time.perf_counter(), [], []
        for r in range(args.n_data_sets):
            rng = np.random.default_rng([args.seed, r])
            mastered = rng.integers(2, size=(args.n_persons, K))
            eta = mastered @ Q_MATRIX.T == Q_MATRIX.sum(axis=1)
            y = (rng.random(eta.shape) < np.where(eta, 0.8, 0.2)).astype(float)
            data = make_data(
                y,
                1 - y,
                K,
                item_model=DINA(),
                constraint="two_identities",
                guessing_prior=BetaPrior(),
                slip_prior=BetaPrior(),
                class_prior=DirichletPrior(),
            )
            starts = [
                random_q_matrix(rng, len(Q_MATRIX), K, "two_identities") @ WEIGHTS - 1
                for _ in range(args.n_chains)
            ]
            out = _gibbs_q.run_chains(
                jax.random.key(1000 * args.seed + r),
                data,
                jnp.asarray(np.stack(starts)),
                n_warmup=0,
                n_draws=args.n_sweeps,
                thin=1,
                sweep=SAMPLERS[name],
            )
            for rows in np.asarray(out.rows):
                q = _candidates(K)[rows]
                found.append((posterior_mode(q[args.n_sweeps // 2 :])[0] == truth).all())
                hits = [(posterior_mode(one[None])[0] == truth).all() for one in q]
                first.append(1 + int(np.argmax(hits)) if any(hits) else np.inf)
        print(
            f"{name}, {args.n_persons} persons, seed {args.seed}: true Q-matrix in "
            f"{sum(found)} of {len(found)} chains after {args.n_sweeps} sweeps; first drawn at "
            f"sweep {np.median(first):.0f} (median), {max(first):.0f} (last chain); "
            f"{time.perf_counter() - begin:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()

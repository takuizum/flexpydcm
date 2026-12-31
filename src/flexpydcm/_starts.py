"""Starting values of EM: values that satisfy the constraints, random starts, multi-start."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpydcm import _core, _progress, _verbose
from flexpydcm._design import Design, apply_link, starting_delta
from flexpydcm.errors import SpecificationError
from flexpydcm.method import EM

__all__ = ["StartingValues", "constrained_start", "multi_start", "random_start"]


@dataclass(frozen=True, eq=False)
class StartingValues:
    """Starting values of EM given by a parameter table, in place of ``EM(init=FitResult)``.

    Attributes
    ----------
    delta : ndarray, shape (J, P)
        Item parameters of every design row.
    latent : ndarray, shape (n_groups, ...)
        Latent parameters of every group (log class proportions for ``Saturated``).
    """

    delta: np.ndarray
    latent: np.ndarray


ROUNDING_TOLERANCE = 1e-9
"""Rounding error allowed when a probability is at the bound, e.g. an estimate used as a fixed
value."""


def constrained_start(design: Design, delta0: np.ndarray, bound: float) -> np.ndarray:
    r"""Return starting values that satisfy the fixed and equal constraints.

    The free parameters are fitted by least squares to the unconstrained starting values on
    the link scale, :math:`\min_\phi \sum_j \lVert M_j(\delta_j(\phi) - \delta^{(0)}_j)
    \rVert^2`, so that the success probabilities of the other patterns stay near their
    defaults when a parameter is fixed.

    Raises
    ------
    SpecificationError
        If a success probability is still outside the bounds (e.g. a fixed value that no
        other parameter values can make valid with the identity link).
    """
    J, L, P = design.M.shape
    blocks = np.zeros((J * L, J * P))
    for j in range(J):
        blocks[j * L : (j + 1) * L, j * P : (j + 1) * P] = design.M[j]
    target = blocks @ (delta0 - design.item_offset).ravel()
    phi = np.linalg.lstsq(blocks @ design.item_map, target, rcond=None)[0]
    delta: np.ndarray = (design.item_map @ phi).reshape(J, P) + design.item_offset
    probabilities = np.asarray(
        _core._inverse_link(
            jnp.einsum("jlp,jp->jl", design.M, delta), jnp.asarray(design.link_id)[:, None]
        )
    )
    low = bound - ROUNDING_TOLERANCE
    outside = ~((probabilities >= low) & (probabilities <= 1 - low)).all(axis=1)
    if (outside & design.constrained).any():
        names = sorted(
            {design.item_rows[j][0] for j in np.flatnonzero(outside & design.constrained)}
        )
        raise SpecificationError(
            f"No valid starting values satisfy the fixed and equal parameters of "
            f"{', '.join(names)}: a success probability is outside (0, 1). Check the fixed "
            "values."
        )
    return delta


def random_start(
    design: Design,
    rng: np.random.Generator,
    delta0: np.ndarray,
    latent0: np.ndarray,
    bound: float,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return a random starting point for EM.

    Every item succeeds with probability :math:`l_j \sim U(0.05, 0.4)` without and
    :math:`h_j \sim U(0.6, 0.95)` with all required attributes. The other patterns of a
    saturated item draw their probabilities uniformly between the two; the effects of an
    additive item split :math:`s_j (h_j - l_j)` on the link scale by Dirichlet(1) weights,
    with :math:`s_j \sim U(1, 2.5)` for the logit link and 1 otherwise. Monotone
    and multiple-choice items keep the default shape. The class proportions of a saturated
    distribution are Dirichlet(1) over the permitted classes; other latent parameters are
    perturbed by :math:`N(0, 0.5^2)`.
    """
    J = design.mask.shape[0]
    low = np.asarray(rng.uniform(0.05, 0.4, J))
    high = np.asarray(rng.uniform(0.6, 0.95, J))
    delta = starting_delta(design, low=low, high=high)
    for j in range(J):
        structure, link = design.structures[j], design.links[j]
        n_required = int(design.n_required[j])
        if structure == "grouped" or design.monotone[j] or n_required < 2:
            continue
        lower, upper = apply_link(low[j], link), apply_link(high[j], link)
        effects = design.M[j, :, 1 : n_required + 1]
        if structure == "additive" and design.level_effects[j]:
            # Levels: Dirichlet(1) weights of the attributes times their relative levels.
            shares = design.level_shares[j][:, design.level_shares[j].any(axis=0)]
            weights = rng.dirichlet(np.ones(shares.shape[1]))
            stretch = rng.uniform(1.0, 2.5) if link == "logit" else 1.0
            eta = lower + stretch * (upper - lower) * (shares @ weights)
            n_params = int(design.mask[j].sum())
            delta[j, :n_params] = design.M_pinv[j, :n_params] @ eta
        elif structure == "additive":
            weights = rng.dirichlet(np.ones(n_required))
            reach = float((effects.max(axis=0) * weights).sum())
            # Steeper logits than the default reach the probabilities near 0 and 1 below
            # the highest levels, as at maxima where few persons have the highest level.
            stretch = rng.uniform(1.0, 2.5) if link == "logit" else 1.0
            delta[j, 1 : n_required + 1] = stretch * (upper - lower) * weights / reach
        elif structure == "saturated":
            n_params = int(design.mask[j].sum())
            rows, inverse = np.unique(design.M[j, :, :n_params], axis=0, return_inverse=True)
            inverse = inverse.ravel()
            draws = rng.uniform(lower, upper, len(rows))
            # The rows of no and of all required attributes (their lowest and highest levels).
            draws[inverse[np.argmin(design.reduced[j])]] = lower
            draws[inverse[np.argmax(design.reduced[j])]] = upper
            eta = draws[inverse]
            delta[j] = design.M_pinv[j] @ eta
    if design.has_constraints:
        try:
            delta = constrained_start(design, delta, bound)
        except SpecificationError:
            delta = delta0
    latent = latent0.copy()
    if design.latent_kind == "saturated":
        permitted = design.class_mask.astype(bool)
        for g in range(latent.shape[0]):
            latent[g, permitted] = np.log(rng.dirichlet(np.ones(int(permitted.sum()))))
    elif design.shared_latent is not None:
        noise = rng.normal(0, 0.5, design.n_free_latent_params)
        latent = latent + np.where(design.latent_entry < 0, 0.0, noise[design.latent_entry])
    else:
        latent = latent + rng.normal(0, 0.5, latent.shape)
    return delta, latent


def multi_start(
    method: EM,
    run: Any,
    first: tuple[Any, ...],
    draw: Any,
    restart: Any,
    *,
    objective: Callable[[Any], Any] = lambda out: out.loglik,
    progress: bool = False,
) -> tuple[Any, pd.DataFrame, Any]:
    """Run EM from ``method.n_starts`` starting points and keep the highest maximum.

    Start 0 is the default start ``first``; the others come from ``draw(rng)`` (see
    :func:`random_start`). Every start runs ``method.screen_iter`` iterations, and the
    ``method.n_refine`` with the highest ``objective`` continue from there to convergence.

    Parameters
    ----------
    method : EM
        Settings of the starts.
    run : callable
        ``run(start, max_iter)`` runs EM from a starting point and returns its output, with
        the fields ``loglik``, ``converged`` and ``n_iter``.
    first : tuple
        The default starting point.
    draw : callable
        ``draw(rng)`` returns a random starting point.
    restart : callable
        ``restart(out)`` returns the starting point that continues an output.
    objective : callable, optional
        ``objective(out)`` returns the value that ranks and selects the starts: the
        log-likelihood by default, the log posterior of an EM with priors.
    progress : bool, default False
        Show one status line with the start that is running (the iterations of the starts are
        not shown); at verbose level 2 every start is reported as it finishes.

    Returns
    -------
    tuple
        The output of the selected start, the table of the starts
        (:attr:`flexpydcm.FitResult.starts`) and the screening output of the selected start,
        which is the first output itself when the start converged while screening.
    """
    rng = np.random.default_rng(method.seed)
    n = method.n_starts
    begin = time.perf_counter()
    with _progress.progress_line(f"{n} starts", enabled=progress) as line:
        screened = []
        for k in range(n):
            line.update(f"screening start {k + 1}/{n} ({method.screen_iter} iterations)")
            screened.append(run(first if k == 0 else draw(rng), method.screen_iter))
            _verbose.debug(
                f"start {k}: screen log-lik {float(screened[k].loglik):.6f} after "
                f"{int(screened[k].n_iter)} iterations"
            )
        screen_loglik = np.array([float(out.loglik) for out in screened])
        screen_objective = np.array([float(objective(out)) for out in screened])
        ranked = np.argsort(-np.nan_to_num(screen_objective, nan=-np.inf), kind="stable")
        refined: dict[int, Any] = {}
        for i, k in enumerate(ranked[: method.n_refine]):
            screen = screened[k]
            if bool(screen.converged):
                refined[int(k)] = screen
                continue
            line.update(f"refining start {int(k)} ({i + 1}/{min(method.n_refine, n)})")
            refined[int(k)] = run(restart(screen), method.max_iter)
            _verbose.debug(
                f"start {int(k)}: refined log-lik {float(refined[int(k)].loglik):.6f}, "
                f"{'converged' if bool(refined[int(k)].converged) else 'not converged'} after "
                f"{int(refined[int(k)].n_iter)} more iterations"
            )
    final = {k: float(out.loglik) for k, out in refined.items()}
    best = max(refined, key=lambda k: np.nan_to_num(float(objective(refined[k])), nan=-np.inf))
    starts = pd.DataFrame(
        {
            "start": np.arange(method.n_starts),
            "screen_loglik": screen_loglik,
            "loglik": [final.get(k, np.nan) for k in range(method.n_starts)],
            "converged": [
                bool(refined[k].converged) if k in refined else False
                for k in range(method.n_starts)
            ],
            "n_iter": [
                int(screened[k].n_iter)
                + (int(refined[k].n_iter) if k in refined and refined[k] is not screened[k] else 0)
                for k in range(method.n_starts)
            ],
            "selected": np.arange(method.n_starts) == best,
        }
    )
    summary = (
        f"{int(starts['converged'].sum())}/{n} converged, best start {best}, "
        f"log-lik {final[best]:.4f}"
    )
    line.close(summary)
    _verbose.info(f"{n} starts: {summary}, {time.perf_counter() - begin:.2f} s")
    return refined[best], starts, screened[best]

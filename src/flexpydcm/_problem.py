"""Inputs of the jit kernels: the data bundled with the design arrays, and the priors."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from flexpydcm import _core
from flexpydcm._data import expand_responses
from flexpydcm._design import Design, starting_delta
from flexpydcm.errors import SpecificationError
from flexpydcm.items import ItemModel
from flexpydcm.method import VB

__all__ = [
    "VB_START_WEIGHT",
    "build_problem",
    "check_conjugate",
    "is_complete",
    "vb_item_priors",
    "vb_item_start",
]

VB_START_WEIGHT = 10.0
"""Pseudo-observations behind the starting values of the Beta posteriors."""


def build_problem(
    design: Design,
    responses: np.ndarray,
    observed: np.ndarray,
    group_index: np.ndarray | None = None,
    regression: _core.Regression | None = None,
    person_weight: np.ndarray | None = None,
) -> _core.Problem:
    """Bundle the data and the design arrays for the jit kernels.

    ``responses`` and ``observed`` are in model item order; they are mapped to the design
    rows (see :func:`flexpydcm._data.expand_responses`). ``group_index`` is every person's
    group (default: all in one population) and ``person_weight`` its sampling weight (default:
    none, an unweighted likelihood).

    Raises
    ------
    SpecificationError
        For a monotone additive item: the M-step keeps the order by the item's order sets, which
        only the other structures have. Every fit by EM or VB passes here, so none drops the
        constraint.
    """
    if (design.monotone & ~design.lower_sets.any(axis=(1, 2))).any():
        raise SpecificationError(
            "EM does not support LLM(monotone=True) yet; use experimental.fit_gibbs(), or "
            "GDINA(monotone=True)."
        )
    if group_index is None:
        group_index = np.zeros(responses.shape[0], dtype=int)
    responses, observed = expand_responses(design, responses, observed, group_index)
    return _core.Problem(
        X=jnp.asarray(responses),
        W=jnp.asarray(observed),
        M=jnp.asarray(design.M),
        M_pinv=jnp.asarray(design.M_pinv),
        H=jnp.asarray(design.H),
        mask=jnp.asarray(design.mask),
        link_id=jnp.asarray(design.link_id),
        closed_form=jnp.asarray(design.closed_form),
        patterns=jnp.asarray(design.patterns),
        class_mask=jnp.asarray(design.class_mask),
        latent_design=jnp.asarray(design.latent_design),
        nodes=jnp.asarray(design.nodes),
        log_weights=jnp.asarray(design.log_weights),
        group=jnp.asarray(group_index),
        item_map=jnp.asarray(design.item_map),
        item_offset=jnp.asarray(design.item_offset),
        constrained=jnp.asarray(design.constrained),
        monotone=jnp.asarray(design.monotone),
        lower_sets=jnp.asarray(design.lower_sets),
        upper_sets=jnp.asarray(design.upper_sets),
        relevance=jnp.asarray(design.item_relevance),
        regression=regression,
        person_weight=None if person_weight is None else jnp.asarray(person_weight),
        latent_map=None if design.latent_map is None else jnp.asarray(design.latent_map),
    )


def is_complete(problem: _core.Problem) -> bool:
    """Return whether no response is missing, which enables the faster E-step."""
    return bool(np.asarray(problem.W).all())


def vb_item_priors(design: Design, method: VB) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the Beta prior parameters of every design row and group, each of shape (J, G).

    A binary item has ``method.item_prior`` on the success probability of every group. The
    rows of a multiple-choice item (:meth:`Model.mc_dina`) are the steps
    :math:`s_{jgh} = P(X_j \ge h \mid X_j \ge h - 1)`, :math:`h = 1, \dots, H_j - 1`, of the
    option positions :math:`0, \dots, H_j - 1`. Stick-breaking turns the Dirichlet prior on the
    option probabilities of a group into independent Beta priors on its steps
    (Connor & Mosimann, 1969):

    .. math::

        (p_{jg0}, \dots, p_{jg,H_j-1}) \sim \mathrm{Dir}(a_0, \dots, a_{H_j-1})
        \iff s_{jgh} \sim \mathrm{Beta}\Bigl(\sum_{k \ge h} a_k,\; a_{h-1}\Bigr)
        \text{ independently},

    so with the symmetric ``method.option_prior`` of concentration :math:`a`, step :math:`h`
    has :math:`\mathrm{Beta}((H_j - h)\,a,\; a)`.
    """
    shape = design.H.shape[0], design.H.shape[2]
    prior_a = np.full(shape, float(method.item_prior.a))
    prior_b = np.full(shape, float(method.item_prior.b))
    concentration = float(method.option_prior.concentration)
    for j, structure in enumerate(design.structures):
        if structure == "grouped":
            prior_a[j] = (design.n_options(j) - design.item_step[j]) * concentration
            prior_b[j] = concentration
    return prior_a, prior_b


def check_conjugate(
    items: tuple[tuple[str, ItemModel], ...], design: Design, supported: str
) -> None:
    """Raise unless every design row has the closed-form (conjugate) updates VB needs.

    ``items`` are the items of the design rows and ``supported`` names what VB supports, for
    the message.

    Raises
    ------
    SpecificationError
        If an item model is not conjugate.
    """
    if design.closed_form.all():
        return
    unsupported = sorted(
        {
            type(item_model).__name__
            for (_, item_model), conjugate in zip(items, design.closed_form, strict=True)
            if not conjugate
        }
    )
    raise SpecificationError(f"VB supports {supported} only, got {', '.join(unsupported)}.")


def vb_item_start(design: Design, problem: _core.Problem) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the starting Beta posteriors of every design row and group, each (J, G).

    The posterior means are the EM starting values, averaged over the classes of a group and
    held with the weight of ``VB_START_WEIGHT`` observations:
    :math:`a = 1 + w\,p`, :math:`b = 1 + w\,(1 - p)`.
    """
    start_probs = np.asarray(
        _core.item_probabilities(
            jnp.asarray(starting_delta(design)), problem.M, problem.link_id, 0.0
        )
    )
    start = np.einsum("jl,jlg->jg", start_probs, design.H) / np.maximum(design.H.sum(axis=1), 1)
    return 1 + VB_START_WEIGHT * start, 1 + VB_START_WEIGHT * (1 - start)

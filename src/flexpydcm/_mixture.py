r"""Mixture models: the components of the classes (component, pattern) (Shell layer).

A mixture model (:meth:`flexpydcm.Model.with_mixture`) is a model of :math:`G \times L`
classes, component-major (see :func:`flexpydcm._design._expand_mixture`). These helpers sum
over the patterns of a component and relabel the components.
"""

from __future__ import annotations

import numpy as np

from flexpydcm._design import Design

__all__ = ["component_sums", "order_components", "pattern_sums"]


def component_sums(design: Design, values: np.ndarray) -> np.ndarray:
    """Sum the last axis (classes) within every component: shape (..., G)."""
    G = design.n_components
    return values.reshape(*values.shape[:-1], G, -1).sum(axis=-1)


def pattern_sums(design: Design, values: np.ndarray) -> np.ndarray:
    """Sum the last axis (classes) over the components: shape (..., L)."""
    G = design.n_components
    return values.reshape(*values.shape[:-1], G, -1).sum(axis=-2)


def order_components(
    design: Design, delta: np.ndarray, latent_params: np.ndarray, log_class_probs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    r"""Relabel the components by decreasing mixing proportion :math:`\omega_g`.

    Returns the item parameters (the virtual items of every component take those of the
    component now in its place) and the latent parameters (one row) in the new order.
    """
    G = design.n_components
    omega = component_sums(design, np.exp(log_class_probs))
    order = np.argsort(-omega, kind="stable")
    rows = np.arange(delta.shape[0])
    source = rows.copy()
    for row in rows[design.item_group >= 0]:
        wanted = order[design.item_group[row]]
        source[row] = rows[
            (design.item_source == design.item_source[row])
            & (design.item_step == design.item_step[row])
            & (design.item_group == wanted)
        ][0]
    params = latent_params.reshape(-1)
    if design.latent_kind == "saturated":
        new_params = params.reshape(G, -1)[order].reshape(-1)
    else:
        log_omega = np.log(omega[order])
        inner = params[G - 1 :].reshape(G, -1)[order]
        new_params = np.concatenate([log_omega[1:] - log_omega[0], inner.reshape(-1)])
    return delta[source], new_params.reshape(latent_params.shape)

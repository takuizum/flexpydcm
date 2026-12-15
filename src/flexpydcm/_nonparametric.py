r"""Kernels of the nonparametric classification methods (functional core).

A person is assigned to the attribute pattern whose ideal response vector is closest to the
person's responses. Distances are sums over the observed items of a loss of the response
:math:`y_{ij} \in \{0, 1\}` against the ideal response :math:`\eta_{mj} \in [0, 1]` of pattern
:math:`m`:

.. math::

    d(y_i, \eta_m) = \sum_j r_{ij} \Bigl[ y_{ij}\, a^{(1)}_j (1 - \eta_{mj})^p
        + (1 - y_{ij})\, a^{(0)}_j \eta_{mj}^p \Bigr],

with :math:`r_{ij} = 1` when the response is observed. With binary ideal responses and
:math:`p = 1` this is the (weighted, penalised) Hamming distance of the nonparametric
classification method (NPC; Chiu & Douglas, 2013): :math:`a^{(1)}_j` weighs a correct response
to an item the pattern should fail (a guess) and :math:`a^{(0)}_j` an incorrect response to an
item the pattern should pass (a slip). With :math:`p = 2` and unit weights it is the squared
Euclidean distance of the general NPC method (GNPC; Chiu, Sun & Bian, 2018).

For multiple-choice items (MC-NPC; Wang, Chiu & Köhn, 2023) the ideal response is an option,
and the distance counts, with pattern-specific weights, the items whose chosen option differs
from it (:func:`option_distances`).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

__all__ = ["distances", "group_totals", "option_distances"]


@partial(jax.jit, static_argnames=("power",))
def distances(correct_weights: Array, incorrect_weights: Array, ideal: Array, power: int) -> Array:
    r"""Distances of every person to every attribute pattern.

    .. math::

        D_{im} = \sum_j \Bigl[ c_{ij} (1 - \eta_{mj})^p + e_{ij}\, \eta_{mj}^p \Bigr],

    with :math:`c_{ij} = r_{ij} y_{ij} a^{(1)}_j` and :math:`e_{ij} = r_{ij} (1 - y_{ij})
    a^{(0)}_j` (Chiu & Douglas, 2013; Chiu, Sun & Bian, 2018).

    Parameters
    ----------
    correct_weights : Array, shape (N, J)
        :math:`c_{ij}`: the weight of item :math:`j` if person :math:`i` answered it
        correctly, else 0.
    incorrect_weights : Array, shape (N, J)
        :math:`e_{ij}`: the weight of item :math:`j` if person :math:`i` answered it
        incorrectly, else 0.
    ideal : Array, shape (M, J)
        Ideal responses :math:`\eta_{mj} \in [0, 1]`.
    power : int
        :math:`p`: 1 for the Hamming distance, 2 for the squared Euclidean distance.

    Returns
    -------
    Array, shape (N, M)
    """
    return correct_weights @ ((1.0 - ideal) ** power).T + incorrect_weights @ (ideal**power).T


@partial(jax.jit, static_argnames=("n_patterns",))
def group_totals(
    responses: Array, observed: Array, classes: Array, group: Array, n_patterns: int
) -> tuple[Array, Array]:
    r"""Sum of the responses and number of responses in every latent group of every item.

    The latent group of pattern :math:`m` for item :math:`j` is the pattern
    :math:`\alpha_m \circ q_j` of the required attributes it masters, ``group[m, j]``. For the
    classes :math:`c_i` of the persons,

    .. math::

        S_{gj} = \sum_i r_{ij} y_{ij}\, 1\{g_{c_i j} = g\}, \qquad
        n_{gj} = \sum_i r_{ij}\, 1\{g_{c_i j} = g\}.

    Parameters
    ----------
    responses, observed : Array, shape (N, J)
        Responses (0 where missing) and the indicator of the observed ones.
    classes : Array of int, shape (N,)
        Pattern index of every person.
    group : Array of int, shape (M, J)
        Latent group of every pattern and item, as the index of the pattern
        :math:`\alpha_m \circ q_j`.
    n_patterns : int
        :math:`M`, the number of patterns (and of possible group indices).

    Returns
    -------
    sums, counts : Array, shape (M, J)
        :math:`S_{gj}` and :math:`n_{gj}`; zero for an index that is not a latent group.
    """
    n_items = responses.shape[1]
    person_group = group[classes]  # (N, J)
    segment = (person_group * n_items + jnp.arange(n_items)).ravel()
    size = n_patterns * n_items
    sums = jax.ops.segment_sum((observed * responses).ravel(), segment, num_segments=size)
    counts = jax.ops.segment_sum(observed.ravel(), segment, num_segments=size)
    return sums.reshape(n_patterns, n_items), counts.reshape(n_patterns, n_items)


@jax.jit
def option_distances(chosen: Array, observed: Array, weights: Array, matches: Array) -> Array:
    r"""Weighted Hamming distances of multiple-choice responses to the ideal options.

    With :math:`x_{ijh} = 1` if person :math:`i` chose option :math:`h` of item :math:`j`,
    :math:`e_{mjh} = 1` if that option agrees with the ideal response of pattern :math:`m`,
    and item weights :math:`w_{mj}` (Wang, Chiu & Köhn, 2023),

    .. math::

        D_{im} = \sum_j r_{ij}\, w_{mj} \Bigl(1 - \sum_h x_{ijh} e_{mjh}\Bigr)
            = \sum_j r_{ij} w_{mj} - \sum_{j, h} x_{ijh}\, w_{mj} e_{mjh}.

    Parameters
    ----------
    chosen : Array, shape (N, S)
        :math:`x_{ijh}` over the options of all items (zero where the response is missing).
    observed : Array, shape (N, J)
        :math:`r_{ij}`, 1 where the response is observed.
    weights : Array, shape (M, J)
        :math:`w_{mj}`.
    matches : Array, shape (M, S)
        :math:`w_{mj} e_{mjh}`.

    Returns
    -------
    Array, shape (N, M)
    """
    return observed @ weights.T - chosen @ matches.T

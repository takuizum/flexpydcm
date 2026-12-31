r"""Transformation between the ability scales of two higher-order models (kernel).

Every fit fixes the ability of its population at :math:`\theta \sim N(0, 1)`. If the attributes
have the same intercepts and slopes in both populations, :math:`\theta^* = A\theta + B` puts the
ability of the source on the scale of the target when

.. math::

    a_k^{s} = A\,a_k^{t}, \qquad d_{km}^{s} = d_{km}^{t} + B\,a_k^{t}.

A binary attribute has one intercept :math:`d_{k1}`, an attribute with :math:`M_k` levels one per
level :math:`m \ge 1`, the steps of its adjacent-category logits :math:`a_k\theta + d_{km}`.

The constants minimise a criterion :math:`F(A, B; x)` of the estimates :math:`x` of both fits, and
their covariance follows from the implicit function theorem,

.. math::

    \frac{\partial (A, B)}{\partial x^\top} = -F_{cc}^{-1} F_{cx}, \qquad c = (A, B).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

__all__ = ["AbilityLinkMethod", "AbilityScale", "LinkEstimate", "compose_links", "estimate_link"]

Array = jax.Array
AbilityLinkMethod = Literal["minimum_distance", "haebara", "stocking_lord"]
METHODS = get_args(AbilityLinkMethod)
GRID_A = np.geomspace(0.1, 10.0, 21)
GRID_B = np.linspace(-4.0, 4.0, 33)
"""Constants compared before the search: a slope that diverges in one fit gives the criteria several
minima, and the least squares start can be far from the lowest one."""


@dataclass(frozen=True)
class AbilityScale:
    r"""The free parameters behind both scales: :math:`x = (d^s, s^s, d^t, s^t)`.

    Attributes
    ----------
    n_steps : tuple of int
        Intercepts of each of the :math:`K` common attributes: its levels above 0 (binary: 1).
    n_slopes : int
        Free slopes per fit: :math:`K`, 1 (equal slopes) or 0 (all slopes are 1).
    """

    n_steps: tuple[int, ...]
    n_slopes: int

    @property
    def n_attributes(self) -> int:
        """The common attributes :math:`K`."""
        return len(self.n_steps)

    @property
    def n_intercepts(self) -> int:
        """Intercepts of all attributes."""
        return sum(self.n_steps)

    @property
    def attribute(self) -> np.ndarray:
        """Attribute of every intercept."""
        return np.repeat(np.arange(self.n_attributes), self.n_steps)

    @property
    def n_constants(self) -> int:
        """:math:`A` and :math:`B`, or only :math:`B` when the slopes are fixed (:math:`A = 1`)."""
        return 2 if self.n_slopes else 1

    def split(self, x: Array) -> tuple[Array, Array, Array, Array]:
        """Return the intercepts and one slope per attribute, of the source and of the target."""
        K, T, S = self.n_attributes, self.n_intercepts, self.n_slopes
        source, target = x[: T + S], x[T + S :]

        def slopes(block: Array) -> Array:
            return jnp.broadcast_to(block[T:], (K,)) if S else jnp.ones(K)

        return source[:T], slopes(source), target[:T], slopes(target)

    def constants(self, c: Array) -> tuple[Array, Array]:
        """Return :math:`(A, B)`."""
        return (c[0], c[1]) if self.n_slopes else (jnp.ones(()), c[0])

    def linked(self, c: Array, x: Array) -> tuple[Array, Array]:
        """Return the intercepts and slopes of the source on the scale of the target."""
        d, a, _, _ = self.split(x)
        A, B = self.constants(c)
        return d - B * a[self.attribute] / A, a / A

    def level_probs(self, d: Array, a: Array, nodes: Array) -> list[Array]:
        r"""Return :math:`P(\alpha_k = m \mid \theta)` per attribute, shape (nodes, levels)."""
        probs, start = [], 0
        for k, n in enumerate(self.n_steps):
            total = jnp.concatenate([jnp.zeros(1), jnp.cumsum(d[start : start + n])])
            probs.append(jax.nn.softmax(nodes[:, None] * a[k] * jnp.arange(n + 1) + total, axis=1))
            start += n
        return probs


@dataclass(frozen=True, eq=False)
class LinkEstimate:
    """The constants, their covariance and that of the differences between the attributes."""

    constants: np.ndarray
    vcov: np.ndarray
    derivative: np.ndarray
    """Derivative of the constants by the estimates ``x``."""
    criterion: float
    converged: bool
    difference: np.ndarray
    """Linked source minus target: intercepts, then slopes."""
    difference_vcov: np.ndarray


def distance(scale: AbilityScale, c: Array, x: Array, V: Array) -> Array:
    r"""Minimum distance criterion :math:`r^\top \Sigma(c)^{-1} r`.

    With the matrix :math:`G(c)` that maps the target's parameters to those of the source,
    :math:`r = x^s - G x^t` has the covariance :math:`\Sigma = (I, -G) V (I, -G)^\top`. This
    is :math:`\min_\xi` of the quadratic distance of :math:`(x^s, x^t)` from :math:`(G\xi, \xi)`, so
    the minimum is :math:`\chi^2` distributed under the invariance of the attributes.
    """
    T, S = scale.n_intercepts, scale.n_slopes
    A, B = scale.constants(c)
    G = jnp.eye(T + S)
    shift = jnp.zeros(T + S)
    if S:
        G = G.at[jnp.arange(T), T + (scale.attribute if S > 1 else 0)].set(B)
        G = G.at[jnp.arange(T, T + S), jnp.arange(T, T + S)].set(A)
    else:
        shift = shift + B
    contrast = jnp.concatenate([jnp.eye(T + S), -G], axis=1)
    r = contrast @ x - shift
    value: Array = r @ jnp.linalg.solve(contrast @ V @ contrast.T, r)
    return value


def curve_criterion(
    scale: AbilityScale, method: str, c: Array, x: Array, nodes: Array, weights: Array
) -> Array:
    r"""Squared differences of the curves :math:`P(\alpha_k = m \mid \theta^*)` on the target scale.

    Haebara (1980) sums the squares over the attributes, Stocking and Lord (1983) square the
    difference of the sums; both average over :math:`\theta^* \sim N(0, 1)`, the target population.
    With more than two levels Haebara's criterion compares the curves of all levels, and that of
    Stocking and Lord the expected level :math:`\sum_m m P(\alpha_k = m)` (Kim & Lee, 2006). Half
    the sum over all levels is used, which is the squared difference of :math:`P(\alpha_k = 1)` for
    a binary attribute.
    """
    d, a = scale.linked(c, x)
    _, _, d_target, a_target = scale.split(x)
    differences = [
        p - q
        for p, q in zip(
            scale.level_probs(d, a, nodes),
            scale.level_probs(d_target, a_target, nodes),
            strict=True,
        )
    ]
    if method == "haebara":
        squares = [(difference**2).sum(axis=1) / 2 for difference in differences]
        return weights @ jnp.stack(squares).sum(axis=0)
    expected = [difference @ jnp.arange(difference.shape[1]) for difference in differences]
    return weights @ jnp.stack(expected).sum(axis=0) ** 2


def _criterion(
    scale: AbilityScale, method: str, c: Array, x: Array, V: Array, nodes: Array, weights: Array
) -> Array:
    if method == "minimum_distance":
        return distance(scale, c, x, V)
    return curve_criterion(scale, method, c, x, nodes, weights)


@partial(jax.jit, static_argnums=(0, 1))
def _value(scale: AbilityScale, method: str, c: Array, *data: Array) -> tuple[Array, Array]:
    """Criterion and gradient by the constants."""
    value, gradient = jax.value_and_grad(_criterion, argnums=2)(scale, method, c, *data)
    return value, gradient


@partial(jax.jit, static_argnums=(0, 1))
def _second(scale: AbilityScale, method: str, c: Array, *data: Array) -> tuple[Array, Array]:
    """Second derivatives :math:`F_{cc}` and :math:`F_{cx}`."""
    gradient = jax.grad(_criterion, argnums=2)
    by_c, by_x = jax.jacfwd(gradient, argnums=(2, 3))(scale, method, c, *data)
    return by_c, by_x


@partial(jax.jit, static_argnums=(0, 1))
def _values(scale: AbilityScale, method: str, points: Array, *data: Array) -> Array:
    """Criterion at every row of ``points``."""
    return jax.vmap(lambda c: _criterion(scale, method, c, *data))(points)


def _differences(scale: AbilityScale, c: Array, x: Array) -> Array:
    """Linked source minus target: intercepts, then slopes."""
    d_linked, a_linked = scale.linked(c, x)
    _, _, d_target, a_target = scale.split(x)
    return jnp.concatenate([d_linked - d_target, a_linked - a_target])


def estimate_link(
    scale: AbilityScale,
    x: np.ndarray,
    V: np.ndarray,
    method: AbilityLinkMethod,
    nodes: np.ndarray,
    weights: np.ndarray,
) -> LinkEstimate:
    """Minimise a criterion and propagate the covariance ``V`` of the estimates ``x``."""
    data = tuple(jnp.asarray(part) for part in (x, V, nodes, weights))

    def value(c: np.ndarray) -> tuple[float, np.ndarray]:
        f, g = _value(scale, method, jnp.asarray(c), *data)
        return float(f), np.asarray(g)

    def second(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        H, cross = (np.asarray(part) for part in _second(scale, method, jnp.asarray(c), *data))
        positive = np.isfinite(H).all() and np.linalg.eigvalsh(0.5 * (H + H.T)).min() > 0
        return H, cross, bool(positive)

    def constants(free: np.ndarray) -> np.ndarray:  # A > 0 while searching
        return np.array([np.exp(free[0]), free[1]]) if scale.n_slopes else free

    def search(free: np.ndarray) -> tuple[float, np.ndarray]:
        c = constants(free)
        f, g = value(c)
        return f, np.array([g[0] * c[0], g[1]]) if scale.n_slopes else g

    d, a, d_target, a_target = (np.asarray(part) for part in scale.split(data[0]))
    per_step = a_target[scale.attribute]
    start = np.array(
        [a @ a_target / (a_target @ a_target), per_step @ (d - d_target) / (per_step @ per_step)]
    )
    start = np.array([np.log(max(start[0], 0.05)), start[1]]) if scale.n_slopes else start[1:]
    if scale.n_slopes:
        grid = np.stack(np.meshgrid(GRID_A, GRID_B), axis=-1).reshape(-1, 2)
    else:
        grid = GRID_B[:, None]
    lowest = grid[np.nanargmin(np.asarray(_values(scale, method, jnp.asarray(grid), *data)))]
    if scale.n_slopes:
        lowest = np.array([np.log(lowest[0]), lowest[1]])
    found = min(
        (
            minimize(search, point, jac=True, method="BFGS", options={"gtol": 1e-10})
            for point in (start, lowest)
        ),
        key=lambda result: result.fun if np.isfinite(result.fun) else np.inf,
    )
    c = constants(found.x)
    for _ in range(20):  # Newton steps: the search stops at the rounding error of its line search
        H, _, positive = second(c)
        if not positive:
            break
        step = np.linalg.solve(H, value(c)[1])
        if np.abs(step).max() > 0.1:
            break
        c = c - step
        if np.abs(step).max() < 1e-12:
            break
    H, cross, positive = second(c)
    criterion, gradient = value(c)
    small = np.abs(gradient).max() < 1e-6 * (1 + np.abs(H).max())
    converged = bool(positive and small and (not scale.n_slopes or c[0] > 0))

    if not converged:  # the last point of the search means nothing
        c, criterion = np.full(len(c), np.nan), np.nan
    D = -np.linalg.solve(H, cross) if converged else np.full((len(c), len(x)), np.nan)
    by_c, by_x = jax.jacfwd(partial(_differences, scale), argnums=(0, 1))(jnp.asarray(c), data[0])
    total = np.asarray(by_x) + np.asarray(by_c) @ D
    return LinkEstimate(
        constants=c,
        vcov=D @ V @ D.T,
        derivative=D,
        criterion=criterion,
        converged=converged,
        difference=np.asarray(_differences(scale, jnp.asarray(c), data[0])),
        difference_vcov=total @ V @ total.T,
    )


def compose_links(links: Array, signs: Array) -> Array:
    r"""Constants from every form of a chain to its last form.

    With :math:`\theta_{i+1} = A_i\theta_i + B_i` the constants to the last form follow backwards,

    .. math::

        A_i^* = A_{i+1}^* A_i, \qquad B_i^* = B_{i+1}^* + A_{i+1}^* B_i,

    from :math:`A^* = 1` and :math:`B^* = 0` of the last form.

    Parameters
    ----------
    links : Array, shape (n_links, 2)
        :math:`(A_i, B_i)`.
    signs : Array, shape (n_links,)
        -1 where the ability of form :math:`i + 1` in link :math:`i` is the mirror image of the one
        that the later links lead to the last form. :math:`B_i` then changes its sign; :math:`A_i`
        stays positive, for the mirrored ability of form :math:`i`.

    Returns
    -------
    Array, shape (n_links, 2)
    """
    A, B = jnp.ones(()), jnp.zeros(())
    composed = []
    for i in reversed(range(links.shape[0])):
        A, B = A * links[i, 0], B + A * signs[i] * links[i, 1]
        composed.append(jnp.stack([A, B]))
    return jnp.stack(composed[::-1])

r"""Linking the ability scales of higher-order models (Shell layer).

Items need no transformation between forms (:mod:`flexpydcm.linking`), but the ability behind
:class:`~flexpydcm.HigherOrder` has no origin and unit of its own: every fit gives its population
the mean 0 and the standard deviation 1. :func:`link_abilities` uses the attributes, which have
the same meaning in all forms, as the common items of the scale. :func:`chain_ability_links` follows
the links from form to form.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import stats

from flexpydcm._ability_linking import (
    METHODS,
    AbilityLinkMethod,
    AbilityScale,
    compose_links,
    estimate_link,
)
from flexpydcm._precision import check_x64
from flexpydcm._wald import usable_covariance
from flexpydcm.errors import FlexpydcmWarning, SpecificationError
from flexpydcm.linking import _group_index
from flexpydcm.result import FitResult

__all__ = [
    "AbilityChainResult",
    "AbilityLinkMethod",
    "AbilityLinkResult",
    "chain_ability_links",
    "link_abilities",
]


@dataclass(frozen=True, eq=False, repr=False)
class AbilityLinkResult:
    r"""Result of :func:`link_abilities`: :math:`\theta^* = A\theta + B`."""

    A: float
    """Standard deviation of the ability in the source population on the scale of the target (1 for
    ``HigherOrder(slopes="fixed")``)."""
    B: float
    """Mean of the ability in the source population on the scale of the target."""
    A_se: float
    """Standard error of ``A`` (0 when it is fixed at 1)."""
    B_se: float
    """Standard error of ``B``."""
    vcov: np.ndarray
    """Covariance matrix of ``(A, B)``."""
    attributes: pd.DataFrame
    """One row per attribute and parameter: ``attribute`` (name in the source),
    ``target_attribute``, ``param`` (``"slope"`` or ``"intercept"``), ``level`` (of the intercept,
    only with polytomous attributes; missing for a slope), ``source``, ``linked`` (the
    source on the scale of the target), ``target``, ``difference`` (linked minus target) and its
    ``se``."""
    x2: float
    """Test that the parameters of the attributes are the same in both populations (NaN for the
    methods that compare curves, and with ``df`` 0)."""
    df: int
    """Degrees of freedom of ``x2``."""
    p: float
    """p-value of ``x2``."""
    criterion: float
    """The minimum of the criterion."""
    method: str
    """The method used."""

    def __repr__(self) -> str:
        """Return the constants, the test and the attributes."""
        lines = [
            f"Ability link ({self.method}): theta* = A theta + B",
            f"A = {self.A:.4f} (se {self.A_se:.4f}), B = {self.B:.4f} (se {self.B_se:.4f})",
        ]
        if np.isfinite(self.x2):
            lines.append(f"Invariance: x2({self.df}) = {self.x2:.3f}, p = {self.p:.4f}")
        return "\n".join([*lines, self.attributes.to_string(index=False)])


@dataclass(frozen=True, eq=False, repr=False)
class AbilityChainResult:
    """Result of :func:`chain_ability_links`: the ability of every form on the scale of the last."""

    table: pd.DataFrame
    """One row per form in the order of the chain: ``form``, ``A`` (standard deviation of the
    ability in its population on the scale of the last form), ``A_se``, ``B`` (mean) and ``B_se``.
    The last form has ``A`` 1 and ``B`` 0."""
    vcov: np.ndarray
    """Covariance matrix of ``(A, B)`` of the first form, ``(A, B)`` of the second, and so on, shape
    (2 x forms, 2 x forms)."""
    links: tuple[AbilityLinkResult, ...]
    """The links from every form to the next one."""

    def __repr__(self) -> str:
        """Return the table."""
        header = f"Ability chain ({self.links[0].method}) of {len(self.table)} forms"
        return f"{header}\n{self.table.to_string(index=False)}"


@dataclass(frozen=True, eq=False)
class _Link:
    """A link with what the covariance along a chain needs."""

    result: AbilityLinkResult
    derivative: tuple[np.ndarray, np.ndarray]
    """Derivatives of ``(A, B)`` by the parameters of the source and of the target."""
    rows: tuple[np.ndarray, np.ndarray]
    """Positions of these parameters in the covariance matrices of the fits."""
    signs: tuple[int, int]
    """-1 for a fit whose ability was mirrored."""


def link_abilities(
    source: FitResult,
    target: FitResult,
    *,
    attributes: Iterable[str] | Mapping[str, str] | None = None,
    method: AbilityLinkMethod = "minimum_distance",
    source_group: str | None = None,
    target_group: str | None = None,
) -> AbilityLinkResult:
    r"""Link the ability of a higher-order model to the scale of another fit.

    In both fits :math:`\operatorname{logit} P(\alpha_k = 1 \mid \theta) = a_k\theta + d_k` with
    :math:`\theta \sim N(0, 1)`. If the attributes depend on the ability in the same way in both
    populations, the ability of the source on the scale of the target is
    :math:`\theta^* = A\theta + B \sim N(B, A^2)` with

    .. math::

        a_k^{s} = A\,a_k^{t}, \qquad d_k^{s} = d_k^{t} + B\,a_k^{t}.

    A polytomous attribute has the adjacent-category logits :math:`a_k\theta + d_{km}`, so the
    second equation holds for the intercept :math:`d_{km}` of every level :math:`m \ge 1`.

    - ``"minimum_distance"`` weights the differences of these equations by the inverse of their
      covariance :math:`\Sigma(A, B)`, which contains the errors of both fits:
      :math:`\min_{A, B} r^\top\Sigma^{-1}r`. The minimum tests the invariance of the attributes,
      :math:`\chi^2` with (number of equations - number of constants) degrees of freedom.
    - ``"haebara"`` (Haebara, 1980) minimises the squared differences of the curves
      :math:`P(\alpha_k = 1 \mid \theta^*)`, summed over the attributes, and ``"stocking_lord"``
      (Stocking & Lord, 1983) the squared difference of their sums, over the distribution of the
      ability in the target population. For polytomous attributes they compare the probabilities
      of all levels and the sums of the expected levels, as Kim and Lee (2006) for polytomous
      items. The squares of all levels are summed and halved, so that a binary attribute counts as
      in the criterion for binary attributes.

    The standard errors come from the delta method (Ogasawara, 2001).

    Parameters
    ----------
    source, target : FitResult
        EM fits with standard errors of models with ``HigherOrder`` and the same ``slopes``. The
        same multiple-group fit can be given for both; the covariance between its groups is then
        used. Different fits are taken as independent: they must have different persons, and the
        items of one must not be fixed at the estimates of the other.
    attributes : iterable of str or mapping of str to str, optional
        The attributes to link by; a mapping gives the name in the target of every attribute of the
        source. Default: all attributes with the same name in both.
    method : {"minimum_distance", "haebara", "stocking_lord"}
    source_group, target_group : str, optional
        The group, for a multiple-group fit.

    Returns
    -------
    AbilityLinkResult

    Warns
    -----
    FlexpydcmWarning
        If no minimum with a positive ``A`` was found; the constants are then NaN.

    Raises
    ------
    SpecificationError
        If a fit has another latent distribution, a hierarchy, mixture components or covariates, no
        usable covariance, or too few common attributes, or if a common attribute has another number
        of levels in the other fit.

    Notes
    -----
    Only the attributes carry information about the constants, not the items. With three or four
    attributes a few thousand persons are needed: in smaller samples the constants are imprecise,
    and ``"haebara"`` can fail when a slope diverges.

    References
    ----------
    Haebara, T. (1980). Equating logistic ability scales by a weighted least squares method.
    *Japanese Psychological Research*, 22(3), 144-149.

    Kim, S., & Lee, W.-C. (2006). An extension of four IRT linking methods for mixed-format tests.
    *Journal of Educational Measurement*, 43(1), 53-76.

    Ogasawara, H. (2001). Standard errors of item response theory equating/linking by response
    function methods. *Applied Psychological Measurement*, 25(1), 53-67.

    Stocking, M. L., & Lord, F. M. (1983). Developing a common metric in item response theory.
    *Applied Psychological Measurement*, 7(2), 201-210.
    """
    check_x64()
    return _link(source, target, attributes, method, source_group, target_group).result


def chain_ability_links(
    fits: Mapping[str, FitResult] | Sequence[FitResult],
    *,
    attributes: Sequence[Iterable[str] | Mapping[str, str] | None] | None = None,
    method: AbilityLinkMethod = "minimum_distance",
    groups: Sequence[str | None] | None = None,
) -> AbilityChainResult:
    r"""Link the ability of three or more forms or occasions through a chain.

    :func:`link_abilities` links every form to the next one,
    :math:`\theta_{i+1} = A_i\theta_i + B_i`, and the links are followed to the last form:

    .. math::

        A_i^* = A_{i+1}^* A_i, \qquad B_i^* = B_{i+1}^* + A_{i+1}^* B_i.

    Two neighbouring links use the estimates of the form between them, so they are dependent. With
    :math:`\gamma_i` the parameters of the attributes in form :math:`i` and :math:`V` the covariance
    of all of them, the covariance of the constants is (Battauz, 2013)

    .. math::

        \frac{\partial (A^*, B^*)}{\partial\gamma^\top}\, V\,
        \frac{\partial (A^*, B^*)^\top}{\partial\gamma}.

    Parameters
    ----------
    fits : mapping of str to FitResult, or sequence of FitResult
        The fits in the order of the chain, at least two; the last one gives the scale. The keys of
        a mapping name the forms in the table; otherwise they are numbered from 1. For the fits see
        :func:`link_abilities`: different fits must have different persons.
    attributes : sequence, optional
        For every link the attributes to link by, as in :func:`link_abilities` (``None``: all with
        the same name). Only neighbouring forms need common attributes.
    method : {"minimum_distance", "haebara", "stocking_lord"}
    groups : sequence of str or None, optional
        The group of every fit, ``None`` for a fit without groups. Groups of the same multiple-group
        fit can be parts of the chain; the covariance between them is then used.

    Returns
    -------
    AbilityChainResult

    Warns
    -----
    FlexpydcmWarning
        If a link has no minimum with a positive ``A``; the constants of the forms before it are
        then NaN.

    Raises
    ------
    SpecificationError
        If two neighbouring forms cannot be linked, a population occurs twice, or the lengths of the
        arguments do not match.

    Notes
    -----
    The errors of the links add up. If the first and the last form have enough attributes in common
    whose parameters are the same in both, :func:`link_abilities` links them directly.

    References
    ----------
    Battauz, M. (2013). IRT test equating in complex linkage plans. *Psychometrika*, 78(3), 464-480.
    """
    check_x64()
    if isinstance(fits, FitResult) or not isinstance(fits, Mapping | Sequence):
        raise SpecificationError("fits must be a sequence or a mapping of FitResult objects.")
    names = [str(name) for name in fits] if isinstance(fits, Mapping) else None
    chain = list(fits.values()) if isinstance(fits, Mapping) else list(fits)
    n = len(chain)
    if n < 2:
        raise SpecificationError("A chain needs at least two fits.")
    if names is None:
        names = [str(i + 1) for i in range(n)]
    by = [None] * (n - 1) if attributes is None else _per_part(attributes, n - 1, "attributes")
    group = [None] * n if groups is None else _per_part(groups, n, "groups")
    for i in range(n):
        for j in range(i):
            if chain[i] is chain[j] and group[i] == group[j]:
                raise SpecificationError(
                    f"Forms {names[j]} and {names[i]} are the same population."
                )

    links = []
    for i in range(n - 1):
        try:
            links.append(_link(chain[i], chain[i + 1], by[i], method, group[i], group[i + 1]))
        except SpecificationError as error:
            message = f"Link from form {names[i]} (source) to {names[i + 1]} (target): {error}"
            raise SpecificationError(message) from error

    # Sum the derivatives by the parameters of every form over the two links that use it.
    by_form = [np.zeros((2 * (n - 1), len(np.asarray(fit.vcov)))) for fit in chain]
    for i, link in enumerate(links):
        for side in (0, 1):
            by_form[i + side][np.ix_([2 * i, 2 * i + 1], link.rows[side])] += link.derivative[side]
    V = np.zeros((2 * (n - 1), 2 * (n - 1)))
    for i in range(n):
        for j in range(n):
            if chain[i] is chain[j]:
                V += by_form[i] @ np.asarray(chain[i].vcov) @ by_form[j].T

    constants = jnp.array([[link.result.A, link.result.B] for link in links])
    mirrored = [links[i].signs[1] * links[i + 1].signs[0] for i in range(n - 2)]
    signs = jnp.asarray(np.cumprod([1.0, *mirrored[::-1]])[::-1].copy())
    composed = np.asarray(compose_links(constants, signs))
    J = np.asarray(jax.jacfwd(compose_links)(constants, signs)).reshape(2 * (n - 1), 2 * (n - 1))
    vcov = np.zeros((2 * n, 2 * n))
    for i in range(n - 1):  # the constants of form i depend only on the links from i on
        for j in range(n - 1):
            left, right = J[2 * i : 2 * i + 2, 2 * i :], J[2 * j : 2 * j + 2, 2 * j :]
            vcov[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = left @ V[2 * i :, 2 * j :] @ right.T
    se = np.sqrt(np.diag(vcov)).reshape(n, 2)
    composed = np.vstack([composed, [1.0, 0.0]])
    table = pd.DataFrame(
        {
            "form": names,
            "A": composed[:, 0],
            "A_se": se[:, 0],
            "B": composed[:, 1],
            "B_se": se[:, 1],
        }
    )
    return AbilityChainResult(table=table, vcov=vcov, links=tuple(link.result for link in links))


def _per_part(values: Any, length: int, name: str) -> list[Any]:
    """Check an argument with one entry per link or per form."""
    if isinstance(values, str | Mapping) or len(entries := list(values)) != length:
        unit = "link" if name == "attributes" else "fit"
        raise SpecificationError(f"{name} must have one entry per {unit}, {length} in all.")
    return entries


def _link(
    source: FitResult,
    target: FitResult,
    attributes: Iterable[str] | Mapping[str, str] | None,
    method: AbilityLinkMethod,
    source_group: str | None,
    target_group: str | None,
) -> _Link:
    """Link two fits; the public functions call it directly (``stacklevel`` of the warning)."""
    if method not in METHODS:
        raise SpecificationError(f"Unknown method={method!r}; use {', '.join(METHODS)}.")
    for role, result in (("source", source), ("target", target)):
        _check_fit(result, role)
    groups = [
        max(_group_index(source, source_group, "source"), 0),
        max(_group_index(target, target_group, "target"), 0),
    ]
    if source is target and groups[0] == groups[1]:
        raise SpecificationError("source and target are the same population.")
    kinds = [source._design.latent_kind, target._design.latent_kind]
    if kinds[0] != kinds[1]:
        raise SpecificationError(
            "source and target must have the same slopes= of HigherOrder; they have "
            + " and ".join(repr(kind.removeprefix("higher_order_")) for kind in kinds)
            + "."
        )
    pairs = _common_attributes(attributes, source, target)
    K = len(pairs)
    n_slopes = {"free": K, "equal": 1, "fixed": 0}[kinds[0].removeprefix("higher_order_")]
    steps = [
        [
            int(result._design.patterns[:, result.spec.attribute_names.index(name)].max())
            for name in names
        ]
        for result, names in ((source, pairs), (target, pairs.values()))
    ]
    differ = [name for name, s, t in zip(pairs, *steps, strict=True) if s != t]
    if differ:
        raise SpecificationError(
            f"source and target have different numbers of levels of {', '.join(differ)}."
        )
    scale = AbilityScale(n_steps=tuple(steps[0]), n_slopes=n_slopes)
    T = scale.n_intercepts
    if T + n_slopes < scale.n_constants:
        raise SpecificationError("There are too few common attributes to estimate A and B.")

    values, rows = zip(
        _parameters(source, groups[0], list(pairs)),
        _parameters(target, groups[1], list(pairs.values())),
        strict=True,
    )
    x = np.concatenate(values)
    assert source.vcov is not None
    assert target.vcov is not None
    if source is target:
        V = source.vcov[np.ix_(np.concatenate(rows), np.concatenate(rows))]
    else:
        zero = np.zeros((len(rows[0]), len(rows[1])))
        V = np.block(
            [
                [source.vcov[np.ix_(rows[0], rows[0])], zero],
                [zero.T, target.vcov[np.ix_(rows[1], rows[1])]],
            ]
        )
    if not usable_covariance(V):
        raise SpecificationError(
            "The covariance of the parameters of the attributes is not positive definite: the "
            "higher-order model may not be identified or has diverging slopes; see "
            "FitResult.latent."
        )
    # The model is the same after changing the sign of the ability: make the slopes positive.
    m = T + n_slopes
    orientation = np.ones(2 * m)
    signs = [1, 1]
    if n_slopes:
        for side, start in enumerate((T, m + T)):
            block = slice(start, start + n_slopes)
            if x[block].sum() < 0:
                x[block] *= -1
                V[block] *= -1
                V[:, block] *= -1
                orientation[block] = -1
                signs[side] = -1

    design = target._design
    estimate = estimate_link(scale, x, V, method, design.nodes, np.exp(design.log_weights))
    if not estimate.converged:
        warnings.warn(
            "No minimum with a positive A was found, so the constants are NaN: the slopes may be "
            "near 0, too imprecise, or differ between the populations.",
            FlexpydcmWarning,
            stacklevel=3,
        )
    fixed = scale.n_constants == 1
    A, B = (1.0, estimate.constants[0]) if fixed else estimate.constants
    vcov = np.zeros((2, 2))
    vcov[int(fixed) :, int(fixed) :] = estimate.vcov
    df = T + n_slopes - scale.n_constants
    tested = method == "minimum_distance" and df > 0 and estimate.converged
    x2 = estimate.criterion if tested else np.nan
    A_se, B_se = np.sqrt(np.diag(vcov))
    derivative = np.zeros((2, 2 * m))
    derivative[int(fixed) :] = estimate.derivative * orientation
    linked = AbilityLinkResult(
        A=float(A),
        B=float(B),
        A_se=float(A_se),
        B_se=float(B_se),
        vcov=vcov,
        attributes=_attribute_table(scale, pairs, x, estimate.difference, estimate.difference_vcov),
        x2=float(x2),
        df=df,
        p=float(stats.chi2.sf(x2, df)) if tested else float("nan"),
        criterion=estimate.criterion,
        method=method,
    )
    return _Link(
        result=linked,
        derivative=(derivative[:, :m], derivative[:, m:]),
        rows=(rows[0], rows[1]),
        signs=(signs[0], signs[1]),
    )


def _check_fit(result: object, role: str) -> None:
    if not isinstance(result, FitResult):
        raise SpecificationError(f"{role} must be a FitResult, got {type(result).__name__}.")
    spec, design = result.spec, result._design
    for unsupported, what in [
        (bool(spec.components), "mixture models"),
        (spec.has_covariates, "models with covariates"),
        (
            spec.ability_reference is not None,
            "with_common_ability(), whose groups are on one scale already (FitResult.ability)",
        ),
        (not design.latent_kind.startswith("higher_order"), "distributions but HigherOrder"),
        (bool(spec.prerequisites), "attribute hierarchies"),
    ]:
        if unsupported:
            raise SpecificationError(f"link_abilities() is not available for {what} ({role}).")
    if result.vcov is None:
        raise SpecificationError(
            f"link_abilities() needs the covariance of the estimates; fit {role} with "
            "se='hessian', 'opg' or 'sandwich'."
        )


def _common_attributes(
    attributes: Iterable[str] | Mapping[str, str] | None, source: FitResult, target: FitResult
) -> dict[str, str]:
    """Map the common attributes in the source to those in the target."""
    ours, theirs = source.spec.attribute_names, target.spec.attribute_names
    if isinstance(attributes, str):
        raise SpecificationError(f"Attribute names must be given as a list, got {attributes!r}.")
    if attributes is None:
        pairs = {name: name for name in ours if name in theirs}
    elif isinstance(attributes, Mapping):
        pairs = {str(a): str(b) for a, b in attributes.items()}
    else:
        pairs = {str(name): str(name) for name in attributes}
    unknown = [name for name in pairs if name not in ours]
    unknown += [name for name in pairs.values() if name not in theirs]
    if unknown:
        raise SpecificationError(f"Unknown attributes: {', '.join(dict.fromkeys(unknown))}.")
    if len(set(pairs.values())) < len(pairs):
        raise SpecificationError("Two attributes are matched with the same attribute.")
    if not pairs:
        raise SpecificationError("There are no common attributes.")
    return pairs


def _parameters(
    result: FitResult, group: int, attributes: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the intercepts and free slopes of the attributes and their positions in ``vcov``."""
    design = result._design
    # The intercepts come first, attribute by attribute, then the slopes.
    steps = design.patterns.max(axis=0).astype(int)
    start = np.concatenate([[0], np.cumsum(steps)])
    chosen = [result.spec.attribute_names.index(name) for name in attributes]
    wanted = [np.arange(start[k], start[k + 1]) for k in chosen]
    if design.latent_kind == "higher_order_free":
        wanted.append(start[-1] + np.array(chosen))
    elif design.latent_kind == "higher_order_equal":
        wanted.append(start[-1:])
    index = np.concatenate(wanted)
    offset = result._parameterization.n_item_params + group * len(design.latent_param_names)
    return np.atleast_2d(result._latent_params)[group][index], offset + index


def _attribute_table(
    scale: AbilityScale,
    pairs: Mapping[str, str],
    x: np.ndarray,
    difference: np.ndarray,
    vcov: np.ndarray,
) -> pd.DataFrame:
    K, T, attribute = scale.n_attributes, scale.n_intercepts, scale.attribute
    rows = np.concatenate([attribute, np.arange(K)])
    d_source, a_source, d_target, a_target = (np.asarray(part) for part in scale.split(x))  # type: ignore[arg-type]
    target = np.concatenate([d_target, a_target])
    variance = np.diag(vcov)
    table = pd.DataFrame(
        {
            "attribute": np.array(list(pairs), dtype=object)[rows],
            "target_attribute": np.array(list(pairs.values()), dtype=object)[rows],
            "param": np.repeat(["intercept", "slope"], [T, K]),
            "source": np.concatenate([d_source, a_source]),
            "linked": target + difference,
            "target": target,
            "difference": difference,
            "se": np.sqrt(np.where(variance >= 0, variance, np.nan)),
        }
    )
    if T > K:
        level = [m for n in scale.n_steps for m in range(1, n + 1)]
        table.insert(3, "level", pd.Series([*level, *[None] * K], dtype="Int64"))
    return table if scale.n_slopes else table.iloc[:T]

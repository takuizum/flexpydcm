r"""Linking the ability scales of higher-order models (Shell layer).

Items need no transformation between forms (:mod:`flexpydcm.linking`), but the ability behind
:class:`~flexpydcm.HigherOrder` has no origin and unit of its own: every fit gives its population
the mean 0 and the standard deviation 1. :func:`link_abilities` uses the attributes, which have
the same meaning in all forms, as the common items of the scale.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from flexpydcm._ability_linking import METHODS, AbilityLinkMethod, AbilityScale, estimate_link
from flexpydcm._precision import check_x64
from flexpydcm._wald import usable_covariance
from flexpydcm.errors import FlexpydcmWarning, SpecificationError
from flexpydcm.linking import _group_index
from flexpydcm.result import FitResult

__all__ = ["AbilityLinkMethod", "AbilityLinkResult", "link_abilities"]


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
    ``target_attribute``, ``param`` (``"slope"`` or ``"intercept"``), ``source``, ``linked`` (the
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

    - ``"minimum_distance"`` weights the differences of these equations by the inverse of their
      covariance :math:`\Sigma(A, B)`, which contains the errors of both fits:
      :math:`\min_{A, B} r^\top\Sigma^{-1}r`. The minimum tests the invariance of the attributes,
      :math:`\chi^2` with (number of equations - number of constants) degrees of freedom.
    - ``"haebara"`` (Haebara, 1980) minimises the squared differences of the curves
      :math:`P(\alpha_k = 1 \mid \theta^*)`, summed over the attributes, and ``"stocking_lord"``
      (Stocking & Lord, 1983) the squared difference of their sums, over the distribution of the
      ability in the target population.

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
        If a fit has another latent distribution, polytomous attributes, a hierarchy, mixture
        components or covariates, no usable covariance, or too few common attributes.

    Notes
    -----
    Only the attributes carry information about the constants, not the items. With three or four
    attributes a few thousand persons are needed: in smaller samples the constants are imprecise, and
    ``"haebara"`` can fail when a slope diverges.

    References
    ----------
    Haebara, T. (1980). Equating logistic ability scales by a weighted least squares method.
    *Japanese Psychological Research*, 22(3), 144-149.

    Ogasawara, H. (2001). Standard errors of item response theory equating/linking by response
    function methods. *Applied Psychological Measurement*, 25(1), 53-67.

    Stocking, M. L., & Lord, F. M. (1983). Developing a common metric in item response theory.
    *Applied Psychological Measurement*, 7(2), 201-210.
    """
    check_x64()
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
    scale = AbilityScale(n_attributes=K, n_slopes=n_slopes)
    if K + n_slopes < scale.n_constants:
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
    if n_slopes:
        for start in (K, 2 * K + n_slopes):
            block = slice(start, start + n_slopes)
            if x[block].sum() < 0:
                x[block] *= -1
                V[block] *= -1
                V[:, block] *= -1

    design = target._design
    estimate = estimate_link(scale, x, V, method, design.nodes, np.exp(design.log_weights))
    if not estimate.converged:
        warnings.warn(
            "No minimum with a positive A was found, so the constants are NaN: the slopes may be "
            "near 0, too imprecise, or differ between the populations.",
            FlexpydcmWarning,
            stacklevel=2,
        )
    fixed = scale.n_constants == 1
    A, B = (1.0, estimate.constants[0]) if fixed else estimate.constants
    vcov = np.zeros((2, 2))
    vcov[int(fixed) :, int(fixed) :] = estimate.vcov
    df = K + n_slopes - scale.n_constants
    tested = method == "minimum_distance" and df > 0 and estimate.converged
    x2 = estimate.criterion if tested else np.nan
    A_se, B_se = np.sqrt(np.diag(vcov))
    return AbilityLinkResult(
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


def _check_fit(result: object, role: str) -> None:
    if not isinstance(result, FitResult):
        raise SpecificationError(f"{role} must be a FitResult, got {type(result).__name__}.")
    spec, design = result.spec, result._design
    for unsupported, what in [
        (bool(spec.components), "mixture models"),
        (spec.has_covariates, "models with covariates"),
        (not design.latent_kind.startswith("higher_order"), "distributions but HigherOrder"),
        (bool(spec.prerequisites), "attribute hierarchies"),
        (design.patterns.max() > 1, "polytomous attributes"),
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
    names = list(design.latent_param_names)
    wanted = [f"intercept[{name}]" for name in attributes]
    if design.latent_kind == "higher_order_free":
        wanted += [f"slope[{name}]" for name in attributes]
    elif design.latent_kind == "higher_order_equal":
        wanted += ["slope"]
    index = np.array([names.index(name) for name in wanted])
    offset = result._parameterization.n_item_params + group * len(names)
    return np.atleast_2d(result._latent_params)[group][index], offset + index


def _attribute_table(
    scale: AbilityScale,
    pairs: Mapping[str, str],
    x: np.ndarray,
    difference: np.ndarray,
    vcov: np.ndarray,
) -> pd.DataFrame:
    K = scale.n_attributes
    d_source, a_source, d_target, a_target = (np.asarray(part) for part in scale.split(x))  # type: ignore[arg-type]
    target = np.concatenate([d_target, a_target])
    variance = np.diag(vcov)
    table = pd.DataFrame(
        {
            "attribute": list(pairs) * 2,
            "target_attribute": list(pairs.values()) * 2,
            "param": np.repeat(["intercept", "slope"], K),
            "source": np.concatenate([d_source, a_source]),
            "linked": target + difference,
            "target": target,
            "difference": difference,
            "se": np.sqrt(np.where(variance >= 0, variance, np.nan)),
        }
    )
    return table if scale.n_slopes else table.iloc[:K]

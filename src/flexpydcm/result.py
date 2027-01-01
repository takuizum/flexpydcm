"""Estimation results."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import stats

from flexpydcm import _core
from flexpydcm._classification import ClassificationAccuracy, classification_statistics
from flexpydcm._covariates import CovariateDesign, prepare_covariates
from flexpydcm._data import expand_responses, person_index, prepare_groups, prepare_responses
from flexpydcm._design import Design, attribute_patterns, item_columns, pattern_labels
from flexpydcm._discrimination import (
    attribute_kl_discrimination,
    gdina_discrimination,
    kl_discrimination,
    probability_difference,
)
from flexpydcm._history import History
from flexpydcm._itemfit import ItemFitTables, item_fit_tables, sequential_item_fit_tables
from flexpydcm._json import JSONResult
from flexpydcm._mixture import component_sums, pattern_sums
from flexpydcm._padjust import PAdjust, adjust_p, check_p_adjust
from flexpydcm._params import FreeParameterization
from flexpydcm._personfit import appropriateness, lz_sequential, lz_statistic
from flexpydcm._polars import frame_to_pandas
from flexpydcm._precision import check_x64
from flexpydcm._problem import build_problem
from flexpydcm._qmatrix import QMatrixValidation
from flexpydcm._reliability import attribute_reliability
from flexpydcm._se import SEMethod
from flexpydcm._tables import option_posterior_frame, parameter_frame
from flexpydcm._unsupported import VB_RESULT, ExplainsUnsupported
from flexpydcm._wald import is_special_case
from flexpydcm.errors import FlexpydcmWarning, SpecificationError, UnsupportedResultError
from flexpydcm.items import ACDM, DINA, DINO, FAM, GDINA, LLM, RRUM, ItemModel
from flexpydcm.method import EM
from flexpydcm.model import Model
from flexpydcm.plausible import check_plausible_arguments, plausible_frame

if TYPE_CHECKING:
    from flexpydcm.bootstrap import BootstrapMethod, BootstrapResult

__all__ = [
    "ClassificationAccuracy",
    "FitResult",
    "QMatrixValidation",
    "ScoreMethod",
    "VBFitResult",
    "lr_test",
]

ScoreMethod = Literal["EAP", "MAP", "MLE", "PV"]
PointMethod = Literal["EAP", "MAP", "MLE"]
ItemModelTest = Literal["wald", "lr"]
QValidationMethod = Literal["pvaf", "stepwise_wald", "hull"]
HullIndex = Literal["pvaf", "r2"]

REDUCED_MODELS: tuple[ItemModel, ...] = (DINA(), DINO(), ACDM(), LLM(), RRUM())
"""Reduced models of a G-DINA item tested by :meth:`FitResult.item_model_tests` by default."""

LEVEL_REDUCED_MODELS: tuple[ItemModel, ...] = (GDINA(), FAM(), FAM(link="logit"), FAM(link="log"))
"""The same for an :class:`~flexpydcm.SPCDM` item that requires a polytomous attribute."""

LR_NOT_CHI_SQUARE = (
    "twice the difference of weighted log-likelihoods does not have a chi-square distribution. "
    "Fit with se='sandwich' and use Wald tests or its standard errors."
)
"""Why likelihood ratio tests are not available with sampling weights."""

_class_posterior = jax.jit(_core.class_posterior)


@dataclass(frozen=True, eq=False, repr=False)
class _BaseResult:
    """Fields and person-level methods shared by all results."""

    spec: Model
    """Model specification that was estimated."""
    item_class_probs: np.ndarray
    """Success probability of every item in every latent class, shape (n_items, n_classes)."""
    class_probs: np.ndarray
    """Latent class proportions, shape (n_classes,), or (n_groups, n_classes) for a
    multiple-group model."""
    posterior: np.ndarray
    """Posterior class membership of the fitted persons, shape (n_persons, n_classes); one row
    per row of the data, also for the persons with sampling weight 0."""
    n_persons: int
    """Number of persons (with sampling weights, those with a positive weight)."""
    n_iter: int
    """Number of iterations."""
    converged: bool
    """Whether the convergence criterion was met."""
    history: History | None = field(default=None, kw_only=True)
    """Log-likelihood (ELBO for VB) and parameters after every iteration, recorded with
    ``EM(track=True)`` or ``VB(track=True)``; ``None`` otherwise."""
    _design: Design = field(kw_only=True)
    _expected_logs: tuple[np.ndarray, np.ndarray, np.ndarray] = field(kw_only=True)
    _weights: np.ndarray | None = field(default=None, kw_only=True)
    """Sampling weights of ``fit(..., weights=...)``, one per row of the data, or ``None``."""

    @property
    def is_weighted(self) -> bool:
        """Whether the model was fitted with sampling weights (``fit(..., weights=...)``)."""
        return self._weights is not None

    @property
    def _sample_size(self) -> float:
        """Number of persons, or the sum of their sampling weights."""
        return self.n_persons if self._weights is None else float(self._weights.sum())

    def _unweighted(self, feature: str, reason: str = "") -> None:
        """Raise for a fit with sampling weights, which ``feature`` would ignore."""
        if self.is_weighted:
            reason = reason or "the statistic counts every person once."
            raise SpecificationError(
                f"{feature} is not available for a model fitted with sampling weights "
                f"(weights=): {reason}"
            )

    @property
    def groups(self) -> tuple[str, ...]:
        """Group names of a multiple-group model (empty for a single population)."""
        return self.spec.group_names

    def _single_group(self, feature: str) -> None:
        """Raise unless the class proportions are those of one population, shared by all."""
        if self.groups:
            raise SpecificationError(f"{feature} is not available for multiple-group models yet.")
        self._observed_groups_only(feature)

    def _observed_groups_only(self, feature: str) -> None:
        """Raise unless the class proportions are shared by all persons (of a group)."""
        if self.spec.components:
            raise SpecificationError(f"{feature} is not available for mixture models yet.")
        if self.spec.has_covariates:
            raise SpecificationError(
                f"{feature} is not available for models with covariates yet: it assumes class "
                "proportions shared by all persons."
            )

    @property
    def mixture_probs(self) -> pd.DataFrame:
        r"""Mixing proportions :math:`\omega_g` of a mixture model.

        Columns ``component`` and ``proportion``.

        Raises
        ------
        SpecificationError
            If the model is not a mixture model (:meth:`Model.with_mixture`).
        """
        if not self.spec.components:
            raise SpecificationError("mixture_probs needs a mixture model (with_mixture()).")
        return pd.DataFrame(
            {
                "component": list(self.spec.components),
                "proportion": component_sums(self._design, np.asarray(self.class_probs)),
            }
        )

    def component_membership(
        self, data: Any, *, item_names: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Posterior probabilities of the mixture components, one row per person.

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            Responses coded 0/1; NaN is missing.
        item_names : sequence of str, optional
            Column names when ``data`` is an array.

        Returns
        -------
        DataFrame
            One column per component.
        """
        if not self.spec.components:
            raise SpecificationError(
                "component_membership() needs a mixture model (with_mixture())."
            )
        check_x64()
        responses, observed, index = prepare_responses(self.spec, data, item_names=item_names)
        posterior = self._posterior(responses, observed, uniform_prior=False)
        return pd.DataFrame(
            component_sums(self._design, posterior),
            index=index,
            columns=list(self.spec.components),
        )

    def _covariate_log_priors(self, covariates: Any, n_persons: int, index: pd.Index | None) -> Any:
        """Log class proportions of persons with ``covariates``, (N, L), or ``None``."""
        if covariates is not None:
            raise SpecificationError(
                "covariates are given, but the model has none; use with_covariates()."
            )
        return None

    def _binary(self, feature: str) -> None:
        self._binary_responses(feature)
        self._binary_attributes(feature)

    def _binary_responses(self, feature: str) -> None:
        if self.spec.is_sequential:
            raise SpecificationError(
                f"{feature} is not available for {self.spec.polytomous_kind} yet."
            )

    def _scored_responses(self, feature: str) -> None:
        """Raise for a multiple-choice model, whose options are not ordered scores."""
        if self.spec.is_mc:
            self._binary_responses(feature)

    def _binary_attributes(self, feature: str) -> None:
        if self.spec.has_polytomous_attributes:
            raise SpecificationError(f"{feature} is not available for polytomous attributes yet.")

    def _unconstrained(self, feature: str) -> None:
        if self.spec.constrained_items:
            raise SpecificationError(
                f"{feature} is not available for models with fixed or equal item parameters yet."
            )

    def _per_reduced_pattern(self, columns: dict[str, np.ndarray]) -> pd.DataFrame:
        """Tabulate (n_items, n_classes) arrays by the reduced patterns of each item.

        Patterns that occur only in classes forbidden by an attribute hierarchy are NaN: no
        person has them, and the item parameters do not identify them.
        """
        design = self._design
        rows = []
        for j, (item, group) in enumerate(design.item_rows):
            labels, classes = design.reduced_patterns(j)
            occurs = np.isin(np.arange(len(labels)), design.reduced[j][design.class_mask])
            rows.append(
                pd.DataFrame(
                    {
                        "item": item,
                        **({"step": self._design.item_step[j]} if self._design.sequential else {}),
                        **({"group": group} if self.groups else {}),
                        "pattern": labels,
                        **{
                            name: np.where(occurs, values[j, classes], np.nan)
                            for name, values in columns.items()
                        },
                    }
                )
            )
        return pd.concat(rows, ignore_index=True)

    @property
    def item_probabilities(self) -> pd.DataFrame:
        r"""Success probability for each reduced attribute pattern of each item.

        Columns ``item``, ``pattern`` (over the item's required attributes in Q-matrix column
        order, e.g. ``"10"``) and ``probability``. A multiple-group model has a ``group``
        column after ``item``: the group of an item freed across groups, ``None`` for a shared
        item. A sequential model has a ``step`` column after ``item``, and the probability is
        that of the step (the processing function
        :math:`P(X_j \ge h \mid X_j \ge h - 1, \alpha)`). Under an attribute hierarchy
        (:meth:`Model.with_hierarchy`) the probability of a pattern that only forbidden
        classes have is NaN.
        """
        return self._per_reduced_pattern({"probability": self.item_class_probs})

    @property
    def category_probs(self) -> pd.DataFrame:
        r"""Probability of every response of every item in every latent class.

        .. math::

            P(X_j = h \mid \alpha_c) = \bigl[1 - S_{j,h+1}(\alpha_c)\bigr]
            \prod_{x=1}^{h} S_{jx}(\alpha_c)

        with the step probabilities :math:`S_{jh}` (Ma & de la Torre, 2016); for a binary item
        the rows are :math:`1 - P_j(\alpha_c)` and :math:`P_j(\alpha_c)`.

        Returns
        -------
        DataFrame
            Index (``item``, ``category``) with categories ``0, ..., H`` (the options of an
            MC-DINA item); one column per class (attribute pattern).

        Raises
        ------
        SpecificationError
            For a multiple-group model with items freed across groups.
        """
        if self.spec.free_items:
            raise SpecificationError(
                "category_probs is not available for items freed across groups yet."
            )
        design = self._design
        frames, keys = [], []
        for j, item in enumerate(self.spec.response_items):
            rows = np.flatnonzero(design.item_source == j)
            step_probs = self.item_class_probs[rows[np.argsort(design.item_step[rows])]]
            reach = np.vstack([np.ones(step_probs.shape[1]), np.cumprod(step_probs, axis=0)])
            stop = np.vstack([1 - step_probs, np.ones(step_probs.shape[1])])
            frames.append(reach * stop)
            codes = self.spec.options[j] if self.spec.is_mc else range(len(rows) + 1)
            keys += [(item, h) for h in codes]
        return pd.DataFrame(
            np.vstack(frames),
            index=pd.MultiIndex.from_tuples(keys, names=["item", "category"]),
            columns=pattern_labels(design.patterns),
        )

    def _levels(self) -> tuple[list[tuple[str, int]], np.ndarray]:
        """(attribute, level) keys and their indicators over the classes, shape (n_keys, L)."""
        patterns = self._design.patterns
        keys, rows = [], []
        for k, name in enumerate(self.spec.attribute_names):
            for m in range(self.spec.levels[k]):
                keys.append((name, m))
                rows.append(patterns[:, k] == m)
        return keys, np.array(rows, dtype=float)

    def _by_group(self, labels: Sequence[Any], columns: dict[str, np.ndarray]) -> pd.DataFrame:
        """Long table of (n_groups, n) arrays with a leading ``group`` column, or of (n,)."""
        if not self.groups:
            return pd.DataFrame(columns)
        n = len(labels)
        return pd.DataFrame(
            {
                "group": np.repeat(self.groups, n),
                **{name: np.ravel(values) for name, values in columns.items()},
            }
        )

    @property
    def classes(self) -> pd.DataFrame:
        r"""Latent class proportions: columns ``pattern`` and ``proportion``.

        A multiple-group model has a leading ``group`` column; a mixture model a leading
        ``component`` column (the proportions are :math:`\omega_g\pi_{c \mid g}` and sum
        to 1 over all rows).
        """
        labels = pattern_labels(self._design.patterns)
        if self.spec.components:
            return pd.DataFrame(
                {
                    "component": np.repeat(self.spec.components, self._design.n_patterns),
                    "pattern": labels,
                    "proportion": self.class_probs,
                }
            )
        n_groups = len(self.groups) or 1
        return self._by_group(
            labels,
            {"pattern": np.tile(labels, n_groups), "proportion": self.class_probs},
        )

    @property
    def attributes(self) -> pd.DataFrame:
        """Attribute prevalences: columns ``attribute`` and ``prevalence``.

        With polytomous attributes, the proportion of every level: columns ``attribute``,
        ``level`` and ``proportion``. A multiple-group model has a leading ``group`` column.
        """
        names = self.spec.attribute_names
        n_groups = len(self.groups) or 1
        if self.spec.has_polytomous_attributes:
            keys, indicator = self._levels()
            return self._by_group(
                keys,
                {
                    "attribute": np.tile([name for name, _ in keys], n_groups),
                    "level": np.tile([m for _, m in keys], n_groups),
                    "proportion": self.class_probs @ indicator.T,
                },
            )
        return self._by_group(
            names,
            {
                "attribute": np.tile(names, n_groups),
                "prevalence": self.class_probs @ self._design.patterns,
            },
        )

    def score(
        self,
        data: Any,
        *,
        group: Any = None,
        covariates: Any = None,
        item_names: Sequence[str] | None = None,
        method: ScoreMethod = "EAP",
        n_draws: int = 5,
        key: jax.Array | None = None,
    ) -> pd.DataFrame:
        """Estimate the attribute profiles of persons.

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            Responses coded 0/1; NaN is missing. Columns must be exactly the model's items.
        group : array-like of shape (n_persons,), optional
            Group of every person, for a multiple-group model (required there). The data
            need not contain every group.
        covariates : DataFrame, optional
            Covariates of every person, for a model with covariates
            (:meth:`Model.with_covariates`), as for :func:`~flexpydcm.fit`; required there for
            ``"EAP"``, ``"MAP"`` and ``"PV"``, whose prior is the persons' class proportions.
        item_names : sequence of str, optional
            Column names when ``data`` is an array.
        method : {"EAP", "MAP", "MLE", "PV"}
            ``"EAP"``: posterior mastery probability of each attribute. ``"MAP"`` / ``"MLE"``:
            the 0/1 attribute pattern of the class with the highest posterior probability /
            likelihood. With polytomous attributes, ``"EAP"`` gives the posterior probability
            of every level and ``"MAP"`` / ``"MLE"`` the levels. ``"PV"``: ``n_draws`` plausible
            values, independent draws of each person's attribute pattern from its posterior
            (:mod:`flexpydcm.plausible`); analyse every set and combine the results with
            :func:`~flexpydcm.pool_plausible_values`.
        n_draws : int, default 5
            Number of plausible values per person (``"PV"`` only).
        key : JAX PRNG key, optional
            E.g. ``jax.random.key(0)``; required for ``"PV"`` and only used by it. The same
            key, data and model give the same draws.

        Returns
        -------
        DataFrame
            One row per person and one column per attribute (per attribute and level, a
            MultiIndex, for ``"EAP"`` with polytomous attributes). ``"PV"``: 0/1 (or level)
            values with MultiIndex columns (``draw`` = 1, ..., ``n_draws``; ``attribute``), so
            that ``scores[1]`` is the first set.
        """
        check_x64()
        if method not in get_args(ScoreMethod):
            raise SpecificationError(f"Unknown method={method!r}; use 'EAP', 'MAP', 'MLE' or 'PV'.")
        check_plausible_arguments(method, n_draws, key)
        responses, observed, index = prepare_responses(self.spec, data, item_names=item_names)
        group_index = prepare_groups(
            self.spec, group, responses.shape[0], require_all=False, index=person_index(data)
        )
        log_priors = (
            self._covariate_log_priors(
                covariates, responses.shape[0], index if isinstance(data, pd.DataFrame) else None
            )
            if method != "MLE" or covariates is not None
            else None
        )
        posterior = self._posterior(
            responses,
            observed,
            uniform_prior=method == "MLE",
            group_index=group_index,
            log_priors=log_priors,
        )
        patterns = self._design.patterns
        if self.spec.components:  # the posterior of the patterns, summed over the components
            posterior = pattern_sums(self._design, posterior)
            patterns = patterns[: self._design.n_patterns]
        if key is not None:  # method="PV"
            return plausible_frame(
                posterior,
                patterns,
                n_draws=n_draws,
                key=key,
                index=index,
                attribute_names=self.spec.attribute_names,
            )
        if method == "EAP" and self.spec.has_polytomous_attributes:
            keys, indicator = self._levels()
            return pd.DataFrame(
                posterior @ indicator.T,
                index=index,
                columns=pd.MultiIndex.from_tuples(keys, names=["attribute", "level"]),
            )
        values = (
            posterior @ patterns if method == "EAP" else patterns[posterior.argmax(1)].astype(int)
        )
        return pd.DataFrame(values, index=index, columns=list(self.spec.attribute_names))

    def _posterior(
        self,
        responses: np.ndarray,
        observed: np.ndarray,
        *,
        uniform_prior: bool,
        group_index: np.ndarray | None = None,
        log_priors: np.ndarray | None = None,
    ) -> np.ndarray:
        """Posterior class probabilities of persons, shape (n_persons, n_classes).

        ``responses`` and ``observed`` are in model item order and ``group_index`` gives the
        group of every person (default: the first). With ``uniform_prior`` the class
        proportions are replaced by a uniform distribution over the permitted classes, so that
        the posterior is the normalised likelihood; otherwise ``log_priors`` (N, L), if given,
        are the log class proportions of every person.
        """
        if group_index is None:
            group_index = np.zeros(responses.shape[0], dtype=int)
        responses, observed = expand_responses(self._design, responses, observed, group_index)
        log_p, log_1mp, log_class_probs = self._expected_logs
        if uniform_prior:
            with np.errstate(divide="ignore"):
                log_class_probs = np.log(self._design.class_mask.astype(float))
        elif log_priors is not None:
            log_class_probs = log_priors
        elif log_class_probs.ndim == 2:
            log_class_probs = log_class_probs[group_index]
        return np.asarray(
            _class_posterior(
                jnp.asarray(log_p),
                jnp.asarray(log_1mp),
                jnp.asarray(log_class_probs),
                jnp.asarray(responses),
                jnp.asarray(observed),
            )[0]
        )

    def classification_accuracy(
        self,
        data: Any,
        *,
        item_names: Sequence[str] | None = None,
        method: Literal["MAP", "MLE"] = "MAP",
    ) -> ClassificationAccuracy:
        r"""Estimate the accuracy and consistency of classifying persons.

        Each person is classified into the class with the highest posterior probability
        (``"MAP"``) or likelihood (``"MLE"``), as by :meth:`score`. With posterior class
        probabilities :math:`r_{ic}` (under the estimated class proportions :math:`\pi_c`):

        .. math::

            \hat P(\hat c = c' \mid c) = \frac{\sum_i r_{ic}\,1[\hat c_i = c']}{\sum_i r_{ic}},
            \qquad
            \tau = \frac1N \sum_i r_{i \hat c_i}, \qquad
            \gamma = \sum_c \pi_c \sum_{c'} \hat P(\hat c = c' \mid c)^2

        :math:`\tau` estimates the probability that a person is classified correctly and
        :math:`\gamma` the probability that two independent administrations classify a person
        alike (Cui, Gierl & Chang, 2012; Wang, Song, Chen, Meng & Ding, 2015). For attribute
        :math:`k` the same with the classified :math:`\hat\alpha_{ik}` and the posterior
        mastery probabilities. These are the ``Pa_est`` and ``Pc_est`` of R CDM's
        ``cdm.est.class.accuracy()``; the accuracies are also ``tau`` and ``tau_k`` of R
        GDINA's ``CA()``. For :class:`VBFitResult` the posterior uses the variational
        expectations.

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            Responses coded 0/1, :math:`0, \dots, H_j` for a sequential model, or the option
            codes of a multiple-choice model; NaN is missing.
        item_names : sequence of str, optional
            Column names when ``data`` is an array.
        method : {"MAP", "MLE"}
            How persons are classified.

        Returns
        -------
        ClassificationAccuracy
            Tables ``patterns``, ``attributes``, ``classes`` and ``confusion``.
        """
        check_x64()
        self._unweighted("classification_accuracy()")
        self._single_group("classification_accuracy()")
        self._binary_attributes("classification_accuracy()")
        if method not in ("MAP", "MLE"):
            raise SpecificationError(f"Unknown method={method!r}; use 'MAP' or 'MLE'.")
        responses, observed, _ = prepare_responses(self.spec, data, item_names=item_names)
        posterior = self._posterior(responses, observed, uniform_prior=False)
        ranking = (
            self._posterior(responses, observed, uniform_prior=True)
            if method == "MLE"
            else posterior
        )
        patterns = self._design.patterns
        (
            accuracy,
            consistency,
            attribute_accuracy,
            attribute_consistency,
            class_accuracy,
            confusion,
        ) = classification_statistics(posterior, ranking.argmax(axis=1), self.class_probs, patterns)
        labels = pattern_labels(patterns)
        return ClassificationAccuracy(
            patterns=pd.DataFrame({"accuracy": [accuracy], "consistency": [consistency]}),
            attributes=pd.DataFrame(
                {
                    "attribute": list(self.spec.attribute_names),
                    "accuracy": attribute_accuracy,
                    "consistency": attribute_consistency,
                }
            ),
            classes=pd.DataFrame(
                {"pattern": labels, "proportion": self.class_probs, "accuracy": class_accuracy}
            ),
            confusion=pd.DataFrame(
                confusion,
                index=pd.Index(labels, name="true"),
                columns=pd.Index(labels, name="classified"),
            ),
        )

    def discrimination(self) -> pd.DataFrame:
        r"""Discrimination indices of the items and the test.

        **GDI**, the variance of the success probabilities over the classes with the estimated
        class proportions :math:`\pi_c` (de la Torre & Chiu, 2016),

        .. math::

            \varsigma^2_j = \sum_c \pi_c \bigl(P_{jc} - \bar P_j\bigr)^2, \qquad
            \bar P_j = \sum_c \pi_c P_{jc}.

        **CDI**, the mean Kullback-Leibler information between two classes, weighted by the
        inverse of the Hamming distance :math:`h_{uv}` of their patterns (Henson & Douglas,
        2005),

        .. math::

            \mathrm{CDI}_j = \frac{\sum_{u \ne v} h_{uv}^{-1} D_{juv}}
                                 {\sum_{u \ne v} h_{uv}^{-1}}, \qquad
            D_{juv} = P_{ju}\log\frac{P_{ju}}{P_{jv}}
                + (1 - P_{ju})\log\frac{1 - P_{ju}}{1 - P_{jv}},

        and for every attribute the unweighted mean of :math:`D_{juv}` over the ordered pairs
        of classes that differ in that attribute only (Henson, Roussos, Douglas & He, 2008; the
        first of their two indices, which does not depend on the class proportions). The CDI of
        the test is the sum over the items.

        These are the ``GDI`` and ``P(1)-P(0)`` of R GDINA's ``extract(fit, "discrim")`` and
        the values of R CDM's ``cdi.kli()``, whose source the formulas of the CDI were checked
        against (not the text of the articles). As in CDM, the success probabilities enter
        :math:`D` as :math:`(P + \epsilon)/(1 + 2\epsilon)` with :math:`\epsilon = 10^{-7}`, so
        that it is finite at 0 and 1: the CDI of an item with an estimate on the boundary is
        large and reflects :math:`\epsilon`. Under an attribute hierarchy only the permitted
        classes count. For :class:`VBFitResult` the posterior means are used.

        Returns
        -------
        DataFrame
            One row per item and a last row ``"(test)"``: ``item``; ``gdi``;
            ``probability_difference``, :math:`P_j(\mathbf 1) - P_j(\mathbf 0)`, which is
            :math:`1 - s_j - g_j` for DINA and DINO items; ``cdi``; and ``cdi_<attribute>``
            for every attribute (0 when the item does not require it, NaN when a hierarchy
            permits no two classes that differ in it only). The test has no ``gdi`` and
            ``probability_difference`` (NaN).

        Raises
        ------
        SpecificationError
            For sequential, MC-DINA and MC-rDINA models, polytomous attributes, multiple
            groups, mixtures and models with covariates.

        References
        ----------
        de la Torre, J., & Chiu, C.-Y. (2016). A general method of empirical Q-matrix
        validation. *Psychometrika*, 81(2), 253-273.

        Henson, R., & Douglas, J. (2005). Test construction for cognitive diagnosis. *Applied
        Psychological Measurement*, 29(4), 262-277.

        Henson, R., Roussos, L., Douglas, J., & He, X. (2008). Cognitive diagnostic
        attribute-level discrimination indices. *Applied Psychological Measurement*, 32(4),
        275-288.
        """
        self._binary("discrimination()")
        self._single_group("discrimination()")
        permitted = self._design.class_mask
        probs = self.item_class_probs[:, permitted]
        patterns = self._design.patterns[permitted]
        cdi = np.column_stack(
            [kl_discrimination(probs, patterns), attribute_kl_discrimination(probs, patterns)]
        )
        names = ["cdi", *(f"cdi_{name}" for name in self.spec.attribute_names)]
        return pd.DataFrame(
            {
                "item": [*self.spec.item_names, "(test)"],
                "gdi": np.append(gdina_discrimination(probs, self.class_probs[permitted]), np.nan),
                "probability_difference": np.append(
                    probability_difference(probs, patterns), np.nan
                ),
                **dict(zip(names, np.vstack([cdi, cdi.sum(axis=0)]).T, strict=True)),
            }
        )

    def person_fit(
        self,
        data: Any,
        *,
        item_names: Sequence[str] | None = None,
        method: Literal["MAP", "MLE"] = "MAP",
        likelihood: Literal["marginal", "conditional"] = "marginal",
    ) -> pd.DataFrame:
        r"""Person fit: the :math:`l_z` statistic and appropriateness likelihood ratio tests.

        **Appropriateness** (Liu, Douglas & Henson, 2009). A person's success probabilities
        are mixed with a target, :math:`P^*_{jc} = (1 - \rho)P_{jc} + \rho t`: :math:`t = 1`
        for spuriously high responding (e.g. cheating, items known in advance) and
        :math:`t = 0` for spuriously low responding (e.g. carelessness). The marginal
        likelihood

        .. math::

            L_i(\rho) = \sum_c \pi_c \prod_j P^{*x_{ij}}_{jc} (1 - P^*_{jc})^{1 - x_{ij}}

        is maximized over :math:`\rho \in [0, 1]`, and :math:`\rho = 0` is tested by
        :math:`T = 2[\log L_i(\hat\rho) - \log L_i(0)]` with
        :math:`p = \tfrac12 P(\chi^2_1 > T)`, since the null value is on the boundary. This
        is R CDM's ``personfit.appropriateness()``; CDM maximizes by finite-difference Newton
        steps on :math:`[2h, 1 - 2h]` and evaluates the null at :math:`\rho = h / 2`.

        .. warning::

            The tests reject too often under the true model: with 24 items ``p_high`` is below
            0.05 for 9% to 18% of regular persons and ``p_low`` for 7% to 13%. Nearly all of them
            belong to one class: persons who master every attribute for ``p_high`` (48% to 99% of
            them), persons who master none for ``p_low`` (19% to 78%). The reference distribution
            holds when the class is known. Here the class is summed out, and at a large
            :math:`\rho` other classes explain the same responses, which raises :math:`T` by up
            to about :math:`2\log(1 / \pi_c)` for a person of class :math:`c`. Do not read a
            small ``p_high`` of a person classified as master of all attributes, or a small
            ``p_low`` of one classified as master of none, as misfit. The excess shrinks only
            slowly with the number of items.

        **The tests within the classified class** (``likelihood="conditional"``). The likelihood
        is that of the class :math:`\hat c_i` person :math:`i` is classified into (``method``),

        .. math::

            L_i(\rho) = \prod_j P^{*x_{ij}}_{j\hat c_i} (1 - P^*_{j\hat c_i})^{1 - x_{ij}},

        with the same :math:`T` and reference distribution. This variant is flexpydcm's own and
        has no reference implementation. It treats the class as known and ignores the
        uncertainty of the classification. In simulations it rejected at most 5% of all regular
        persons, and at most 11% (``high``) and 17% (``low``) of those who master all attributes
        or none.

        .. warning::

            To find aberrant persons use the default. The tests within the class miss most
            strongly aberrant persons, and **their power can fall as the aberrance grows**: the
            aberrant responses move the person to another class, which explains them. With the
            DINA model, 48 items and a share :math:`\rho` of the responses replaced by correct
            ones, ``p_high`` was below 0.05 for 65% of the persons at :math:`\rho = 0.3` but
            for only 35% at :math:`\rho = 0.5` (default: 87% and 95%), while the share of
            persons classified correctly fell from 63% to 23%. A large p-value is no evidence
            of regular responding.

        **lz** (Drasgow, Levine & Williams, 1985; Cui & Li, 2015). With :math:`P_{ij}` the
        success probability of item :math:`j` in the class the person is classified into
        (``method``):

        .. math::

            l_z = \frac{l_0 - E[l_0]}{\sqrt{\mathrm{Var}[l_0]}}, \qquad
            l_0 = \sum_j x_{ij}\log P_{ij} + (1 - x_{ij})\log(1 - P_{ij}),

        with :math:`E[l_0] = \sum_j P_{ij}\log P_{ij} + (1 - P_{ij})\log(1 - P_{ij})` and
        :math:`\mathrm{Var}[l_0] = \sum_j P_{ij}(1 - P_{ij})[\log\{P_{ij}/(1 - P_{ij})\}]^2`.
        Large negative values flag misfit. Neither R GDINA nor CDM computes :math:`l_z`, so
        it is not checked against a reference implementation.

        All sums run over the items the person answered. Probabilities are clipped to
        :math:`[10^{-10}, 1 - 10^{-10}]`. For :class:`VBFitResult` the posterior means are
        used.

        **Sequential models.** Only :math:`l_z`, in its polytomous form (Drasgow, Levine &
        Williams, 1985), with the probabilities :math:`P_{ijh} = P(X_j = h \mid \alpha)` of the
        scores :math:`h = 0, \dots, H_j` in the person's class:

        .. math::

            l_0 = \sum_j \log P_{ij x_{ij}}, \quad
            E[l_0] = \sum_j \sum_h P_{ijh} \log P_{ijh}, \quad
            \mathrm{Var}[l_0] = \sum_j \Bigl[\sum_h P_{ijh} (\log P_{ijh})^2
            - \Bigl(\sum_h P_{ijh} \log P_{ijh}\Bigr)^2\Bigr]

        With one step per item it is the :math:`l_z` above. The appropriateness tests are
        defined for binary responses and are not reported.

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            Responses coded 0/1, or :math:`0, \dots, H_j` for a sequential model; NaN is
            missing.
        item_names : sequence of str, optional
            Column names when ``data`` is an array.
        method : {"MAP", "MLE"}
            Classification used by :math:`l_z` and by ``likelihood="conditional"``, as in
            :meth:`score`.
        likelihood : {"marginal", "conditional"}
            Likelihood of the appropriateness tests: summed over the classes (Liu, Douglas &
            Henson, 2009), or that of the class the person is classified into. Sequential
            models have no appropriateness tests and accept only the default.

        Returns
        -------
        DataFrame
            One row per person (index of ``data``): ``lz`` and ``p_lz`` (lower-tail normal
            p-value), then, except for a sequential model, for ``high`` and ``low``:
            ``rho_<type>``, ``se_rho_<type>``
            (from the curvature at :math:`\hat\rho`; NaN where it is not negative),
            ``x2_<type>`` and ``p_<type>``.

        References
        ----------
        Cui, Y., & Li, J. (2015). Evaluating person fit for cognitive diagnostic assessment.
        *Applied Psychological Measurement*, 39(3), 223-238.

        Drasgow, F., Levine, M. V., & Williams, E. A. (1985). Appropriateness measurement
        with polychotomous item response models and standardized indices. *British Journal
        of Mathematical and Statistical Psychology*, 38(1), 67-86.

        Liu, Y., Douglas, J. A., & Henson, R. A. (2009). Testing person fit in cognitive
        diagnosis. *Applied Psychological Measurement*, 33(8), 579-598.
        """
        check_x64()
        self._scored_responses("person_fit()")
        self._binary_attributes("person_fit()")
        self._single_group("person_fit()")
        if method not in ("MAP", "MLE"):
            raise SpecificationError(f"Unknown method={method!r}; use 'MAP' or 'MLE'.")
        if likelihood not in ("marginal", "conditional"):
            raise SpecificationError(
                f"Unknown likelihood={likelihood!r}; use 'marginal' or 'conditional'."
            )
        if likelihood == "conditional" and self.spec.is_sequential:
            raise SpecificationError(
                "likelihood='conditional' selects a variant of the appropriateness tests, which "
                "are defined for binary responses; person_fit() of a sequential model reports "
                "only lz."
            )
        responses, observed, index = prepare_responses(self.spec, data, item_names=item_names)
        posterior = self._posterior(responses, observed, uniform_prior=method == "MLE")
        classes = posterior.argmax(axis=1)
        if self.spec.is_sequential:
            design = self._design
            lz, p_lz = lz_sequential(
                self.item_class_probs,
                design.item_source,
                design.item_step,
                classes,
                responses,
                observed,
            )
            return pd.DataFrame({"lz": lz, "p_lz": p_lz}, index=index)
        lz, p_lz = lz_statistic(self.item_class_probs[:, classes].T, responses, observed)
        columns: dict[str, np.ndarray] = {"lz": lz, "p_lz": p_lz}
        for name, target in (("high", 1.0), ("low", 0.0)):
            test = appropriateness(
                self.item_class_probs,
                self.class_probs,
                responses,
                observed,
                target=target,
                classes=classes if likelihood == "conditional" else None,
            )
            columns |= {
                f"rho_{name}": test["rho"],
                f"se_rho_{name}": test["se"],
                f"x2_{name}": test["x2"],
                f"p_{name}": test["p"],
            }
        return pd.DataFrame(columns, index=index)

    def reliability(
        self,
        data: Any,
        *,
        item_names: Sequence[str] | None = None,
        method: PointMethod = "EAP",
    ) -> pd.DataFrame:
        r"""Reliability of every attribute.

        **Test-retest reliability** (Templin & Bradshaw, 2013). With the posterior mastery
        probabilities :math:`p_{ik}`, the persons' mastery status at two hypothetical
        occasions with the same posterior has the 2 x 2 table

        .. math::

            \hat P(1, 1) = \frac1N\sum_i p_{ik}^2, \qquad
            \hat P(1, 0) = \hat P(0, 1) = \frac1N\sum_i p_{ik}(1 - p_{ik}), \qquad
            \hat P(0, 0) = \frac1N\sum_i (1 - p_{ik})^2,

        and its tetrachoric correlation is the reliability. It does not depend on ``method``.

        **Agreement of the classification** (Johnson & Sinharay, 2018). The estimated status
        :math:`\hat\alpha_{ik}` is compared with the true one (accuracy) and with the one
        estimated from a second, independent administration of the test (consistency). With
        the posterior class probabilities :math:`r_{ic}` and class proportions :math:`\pi_c`,
        the tables are

        .. math::

            A_{k,ab} = \frac1N \sum_i 1[\hat\alpha_{ik} = a]
                \sum_{c: \alpha_{ck} = b} r_{ic}, \qquad
            C_{k,ab} = \sum_c \pi_c \hat P(\hat\alpha_k = a \mid c)
                \hat P(\hat\alpha_k = b \mid c),

        with :math:`\hat P(\hat\alpha_k = a \mid c)` as in :meth:`classification_accuracy`. For
        a table :math:`p_{ab}` with agreement :math:`P = p_{00} + p_{11}`,

        .. math::

            \kappa = \frac{P - \sum_a p_{a\cdot}p_{\cdot a}}
                          {1 - \sum_a p_{a\cdot}p_{\cdot a}}, \qquad
            \lambda = \frac{P - \max_b p_{\cdot b}}{1 - \max_b p_{\cdot b}},

        the agreement beyond chance (Cohen, 1960) and beyond assigning everybody the more
        frequent status (Goodman & Kruskal, 1954).

        The formulas were checked against the source of the R package measr 2.1.0, not against
        the text of the two articles. For :class:`VBFitResult` the posterior uses the variational
        expectations.

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            Responses coded 0/1, :math:`0, \dots, H_j` for a sequential model, or the option
            codes of a multiple-choice model; NaN is missing.
        item_names : sequence of str, optional
            Column names when ``data`` is an array.
        method : {"EAP", "MAP", "MLE"}
            How an attribute is classified: ``"EAP"``, mastered when its posterior probability
            is at least 0.5; ``"MAP"`` / ``"MLE"``, as in the attribute pattern with the highest
            posterior probability / likelihood. With the last two ``accuracy`` and
            ``consistency`` are those of :meth:`classification_accuracy`.

        Returns
        -------
        DataFrame
            One row per attribute: ``attribute``; ``retest_reliability``; for the accuracy
            ``accuracy`` (:math:`P`), ``accuracy_kappa``, ``accuracy_lambda``,
            ``accuracy_youden`` (``sensitivity`` + ``specificity`` - 1),
            ``accuracy_tetrachoric`` (the correlation, not squared), ``sensitivity`` and
            ``specificity`` (the proportions of masters and of non-masters classified as such);
            for the consistency ``consistency`` (:math:`P`), ``consistency_kappa`` (also its
            Youden index, as the table is symmetric), ``consistency_lambda`` and
            ``consistency_tetrachoric``. NaN where a measure is undefined, e.g. when everybody
            is classified alike. Tetrachoric correlations are bounded by 0.9999.

        Raises
        ------
        SpecificationError
            If ``method`` is unknown, or for polytomous attributes, multiple groups, mixtures
            and models with covariates.

        References
        ----------
        Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and
        Psychological Measurement*, 20(1), 37-46.

        Goodman, L. A., & Kruskal, W. H. (1954). Measures of association for cross
        classifications. *Journal of the American Statistical Association*, 49(268), 732-764.

        Johnson, M. S., & Sinharay, S. (2018). Measures of agreement to assess
        attribute-level classification accuracy and consistency for cognitive diagnostic
        assessments. *Journal of Educational Measurement*, 55(4), 635-664.

        Templin, J., & Bradshaw, L. (2013). Measuring the reliability of diagnostic
        classification model examinee estimates. *Journal of Classification*, 30(2), 251-275.
        """
        check_x64()
        self._unweighted("reliability()")
        self._single_group("reliability()")
        self._binary_attributes("reliability()")
        if method not in get_args(PointMethod):
            raise SpecificationError(f"Unknown method={method!r}; use 'EAP', 'MAP' or 'MLE'.")
        responses, observed, _ = prepare_responses(self.spec, data, item_names=item_names)
        posterior = self._posterior(responses, observed, uniform_prior=False)
        patterns = self._design.patterns
        if method == "EAP":
            estimated = (posterior @ patterns >= 0.5).astype(float)
        else:
            ranking = (
                self._posterior(responses, observed, uniform_prior=True)
                if method == "MLE"
                else posterior
            )
            estimated = patterns[ranking.argmax(axis=1)]
        return pd.DataFrame(
            {
                "attribute": list(self.spec.attribute_names),
                **attribute_reliability(posterior, estimated, self.class_probs, patterns),
            }
        )

    def _header(self, title: str) -> list[str]:
        models = ", ".join(sorted({type(model).__name__ for _, model in self.spec.items}))
        groups = (
            [f"  groups: {', '.join(self.groups)}  freed items: {len(self.spec.free_items)}"]
            if self.groups
            else []
        )
        weighted = f" (sum of weights {self._sample_size:.6g})" if self.is_weighted else ""
        return [
            f"{title} ({models})",
            f"  persons: {self.n_persons}{weighted}  items: {self.spec.n_items}  "
            f"attributes: {self.spec.n_attributes}",
            *groups,
            *(
                [f"  covariates: {', '.join(self.spec.covariate_names)}"]
                if self.spec.has_covariates
                else []
            ),
            f"  latent distribution: {type(self.spec.latent).__name__}  "
            f"permitted patterns: {int(self._design.class_mask.sum())} of {self.spec.n_classes}",
            f"  iterations: {self.n_iter}  converged: {self.converged}",
        ]

    def _prevalence_line(self) -> str:
        if self.spec.has_polytomous_attributes:
            table = self.attributes
            keys = ["group", "attribute"] if self.groups else ["attribute"]
            return "\n".join(
                f"  level proportions of {key[-1]}{f' ({key[0]})' if self.groups else ''}: "
                + ", ".join(
                    f"{m}={p:.3f}" for m, p in zip(rows["level"], rows["proportion"], strict=True)
                )
                for key, rows in table.groupby(keys, sort=False)
            )
        prevalence = self.attributes
        groups = prevalence["group"] if self.groups else [""] * len(prevalence)
        lines = []
        for group in dict.fromkeys(groups):
            rows = prevalence[np.asarray(groups) == group]
            label = f" ({group})" if group else ""
            lines.append(
                f"  attribute prevalence{label}: "
                + ", ".join(
                    f"{name}={value:.3f}"
                    for name, value in zip(rows["attribute"], rows["prevalence"], strict=True)
                )
            )
        return "\n".join(lines)


def _model_label(model: ItemModel) -> str:
    """Name of an item model with its options that are not the default."""
    options = [
        f"{f.name}={getattr(model, f.name)!r}"
        for f in fields(model)
        if f.name != "monotone" and getattr(model, f.name) != f.default
    ]
    return type(model).__name__ + (f"({', '.join(options)})" if options else "")


@dataclass(frozen=True, eq=False, repr=False)
class FitResult(JSONResult, _BaseResult):
    """Result of marginal maximum likelihood estimation (:class:`flexpydcm.EM`)."""

    parameters: pd.DataFrame
    """Item parameters: columns ``item``, ``param``, ``estimate`` and ``se``.

    For an MC-DINA model (:meth:`Model.mc_dina`): ``item``, ``group`` (the options coded for
    the group), ``option``, ``estimate`` (the option probability) and ``se`` (delta method).
    """
    latent: pd.DataFrame
    """Parameters of the latent distribution: columns ``param``, ``estimate`` and ``se``.

    Log-odds and interactions for ``Independent`` / ``LogLinear``, intercepts and slopes for
    ``HigherOrder``, conditional probabilities of mastery given the parents' pattern for
    ``BayesNet`` (rows ``A2|A1=1``; standard errors by the delta method), thresholds and
    correlations (``corr[A1,A2]``) or loadings for ``Tetrachoric`` (standard errors by the
    delta method; the estimated parameters are in :attr:`free_parameters`); empty for
    ``Saturated``, whose proportions are in ``classes``. With a common ability
    (:meth:`Model.with_common_ability`) the intercepts and slopes that the groups share; their
    means and standard deviations are in :attr:`ability`. With
    covariates (:meth:`Model.with_covariates`) the structural coefficients, with a
    ``covariate`` column after ``param`` (``"(intercept)"`` for the constant): for
    ``Saturated`` the log-odds ``log(<class>/000)`` against the pattern of no mastered
    attribute, for ``Independent`` / ``LogLinear`` the main effects and interactions. The
    class proportions in ``classes`` are then the means over the fitted persons.
    """
    loglik: float
    """Marginal log-likelihood."""
    vcov: np.ndarray | None
    """Covariance matrix of the free parameters, or ``None`` when fitted with ``se=None``.

    Rows and columns follow :attr:`free_parameters`. Those of parameters that are not identified
    are 0.
    """
    se_method: SEMethod | None
    """How :attr:`vcov` was computed (``"hessian"``), or ``None``."""
    free_parameters: pd.DataFrame
    """The free parameters indexing :attr:`vcov`: columns ``block``, ``item``, ``param``,
    ``estimate``.

    ``block`` is ``"item"`` for the item parameters (``item`` is the item name; same rows and
    order as :attr:`parameters`) and ``"latent"`` for the latent distribution (``item`` is
    ``None``). For ``Saturated`` the latent rows are the log-odds of the permitted classes
    against the largest estimated class, named like ``log(101/000)``; for other distributions
    they are the rows of :attr:`latent`, on the logit scale for ``BayesNet``; for
    ``Tetrachoric`` they are the thresholds and the entries of the Cholesky factor
    (``chol[A2,A1]``) of the unstructured model, or the intercepts and slopes of the probit
    higher-order form of the one-factor model. With a common ability
    (:meth:`Model.with_common_ability`) the shared parameters come first (``group`` is
    ``None``), then ``mean`` and ``log(sd)`` of every group but the reference.
    """
    starts: pd.DataFrame | None = field(default=None, kw_only=True)
    """Every starting point of a multi-start fit (``EM(n_starts > 1)``), or ``None``.

    Columns ``start`` (0 is the default start), ``screen_loglik`` (after ``screen_iter``
    iterations), ``loglik`` (at convergence; NaN for starts not refined), ``converged``,
    ``n_iter`` and ``selected`` (the start whose maximum is reported).
    """
    _parameterization: FreeParameterization = field(kw_only=True)
    _delta: np.ndarray = field(kw_only=True)
    _latent_params: np.ndarray = field(kw_only=True)
    _covariates: CovariateDesign | None = field(default=None, kw_only=True)
    _method: EM = field(kw_only=True)
    _refit: Callable[..., FitResult] = field(kw_only=True)
    """:func:`flexpydcm.fit`, which made this result; the tests that fit a model again
    (:meth:`item_model_tests`, :meth:`dif`) call it. Passed in so that this module does not
    import :mod:`flexpydcm.fit`, which imports this one."""
    _n_fixed_latent: int = field(default=0, kw_only=True)
    """Latent parameters fixed by ``EM(fixed_mastery=...)``, left out of :attr:`n_params`."""

    def _covariate_log_priors(self, covariates: Any, n_persons: int, index: pd.Index | None) -> Any:
        if self._covariates is None:
            return super()._covariate_log_priors(covariates, n_persons, index)
        matrix = prepare_covariates(self.spec, covariates, n_persons, index=index, full_rank=False)
        return self._covariates.log_priors(self._latent_params, matrix, self._design.class_mask)

    @property
    def ability(self) -> pd.DataFrame:
        r"""Mean and standard deviation of the ability in every group.

        Only for a model with a common ability (:meth:`Model.with_common_ability`). Columns
        ``group``, ``mean``, ``mean_se``, ``sd`` and ``sd_se``; a standard error is NaN where the
        value is fixed (the reference group, and every standard deviation with
        ``HigherOrder(slopes="fixed")``). The standard deviation is estimated as its logarithm,
        and its standard error follows by the delta method,
        :math:`\mathrm{SE}(\hat\sigma_g) = \hat\sigma_g\,\mathrm{SE}(\log\hat\sigma_g)`. The
        slopes are positive on the whole, so that a higher ability means more attributes.
        """
        entry = self._design.shared_latent
        if entry is None:
            raise UnsupportedResultError(
                "FitResult has ability only for a model with a common ability of its groups; see "
                "Model.with_common_ability()."
            )
        se = np.full(entry.shape, np.nan)
        if self.vcov is not None:
            variance = np.diag(self.vcov)[self._parameterization.n_item_params :]
            root = np.sqrt(np.where(variance > 0, variance, np.nan))
            se = np.where(entry < 0, np.nan, root[entry])
        mean, sd = self._latent_params[:, -2], np.exp(self._latent_params[:, -1])
        return pd.DataFrame(
            {
                "group": self.groups,
                "mean": mean,
                "mean_se": se[:, -2],
                "sd": sd,
                "sd_se": sd * se[:, -1],
            }
        )

    def prior_class_probs(self, covariates: Any) -> pd.DataFrame:
        r"""Class proportions :math:`\pi_{ic}` of persons with given covariates.

        Only for a model with covariates (:meth:`Model.with_covariates`).

        Parameters
        ----------
        covariates : DataFrame
            One row per person with a numeric column for every covariate of the model.

        Returns
        -------
        DataFrame
            One row per person (the index of ``covariates``) and one column per attribute
            pattern.
        """
        if self._covariates is None:
            raise SpecificationError("prior_class_probs() needs a model with covariates.")
        covariates = frame_to_pandas(covariates)
        if not isinstance(covariates, pd.DataFrame):
            raise SpecificationError(
                f"covariates must be a DataFrame, got {type(covariates).__name__}."
            )
        log_priors = self._covariate_log_priors(covariates, len(covariates), covariates.index)
        return pd.DataFrame(
            np.exp(log_priors),
            index=covariates.index,
            columns=pattern_labels(self._design.patterns),
        )

    @property
    def n_params(self) -> int:
        """Number of free parameters (item parameters and latent distribution).

        A fixed item parameter is not counted and equal item parameters count once, nor is the
        class proportion that ``EM(fixed_mastery=...)`` fixes.
        """
        return self._parameterization.n_params - self._n_fixed_latent

    @property
    def deviance(self) -> float:
        """Deviance, ``-2 * loglik``."""
        return -2 * self.loglik

    @property
    def aic(self) -> float:
        """Akaike information criterion."""
        return self.deviance + 2 * self.n_params

    @property
    def bic(self) -> float:
        """Bayesian information criterion."""
        return float(self.deviance + np.log(self._sample_size) * self.n_params)

    def m2(
        self, data: Any, *, item_names: Sequence[str] | None = None, ci: float = 0.90
    ) -> pd.DataFrame:
        r"""Limited-information fit: :math:`M_2`, RMSEA2, SRMSR, TLI and CFI.

        .. math::

            M_2 = N\,e_2^\top \Delta_c(\Delta_c^\top \Xi_2 \Delta_c)^{-1}\Delta_c^\top e_2,
            \qquad df = \frac{J(J + 1)}{2} - \operatorname{rank}\Delta_2,
            \qquad \mathrm{RMSEA}_2 = \sqrt{\max\Bigl(0, \frac{M_2 - df}{N\,df}\Bigr)}

        where :math:`e_2` are the residuals of the proportions correct and of the joint
        proportions correct of item pairs, :math:`\Delta_c` spans the orthogonal complement of
        their Jacobian :math:`\Delta_2` with respect to the free parameters and :math:`\Xi_2` is
        their asymptotic covariance (Maydeu-Olivares & Joe, 2005, 2006; Hansen, Cai, Monroe &
        Li, 2016; Liu, Tian & Xin, 2016). The rank of :math:`\Delta_2` is the number of free
        parameters unless the margins do not identify the model locally (for example ACDM items,
        or G-DINA items that require all of three attributes, under the saturated latent
        distribution); R GDINA then keeps :math:`df = J(J+1)/2 - q` and reports other values.
        The RMSEA2 interval inverts the noncentral :math:`\chi^2` distribution (MacCallum,
        Browne & Sugawara, 1996). SRMSR is the root mean square of the differences between the
        sample and the model-implied inter-item correlations. All model-implied margins use the
        estimated class proportions of the latent model (R GDINA uses the posterior mean class
        proportions, which differ for structured latent distributions). With missing responses
        each sample margin and correlation uses the persons who answered its items.

        TLI and CFI compare :math:`M_2` with its value :math:`M_{2,0}` for the model of mutually
        independent items fitted to the same data, with :math:`df_0 = J(J - 1)/2`:

        .. math::

            \mathrm{TLI} = \frac{M_{2,0}/df_0 - M_2/df}{M_{2,0}/df_0 - 1}, \qquad
            \mathrm{CFI} = 1 - \frac{M_2 - df}{M_{2,0} - df_0}

        (Tucker & Lewis, 1973; Bentler, 1990; Maydeu-Olivares & Joe, 2014), with CFI truncated
        to :math:`[0, 1]`. They are computed for binary responses only.

        For a sequential model (:meth:`Model.sequential`; Ma & de la Torre, 2016) the statistic
        is the one for polytomous scores :math:`X_j \in \{0, \dots, H_j\}` of Maydeu-Olivares
        & Joe (2014), :math:`M_{ord}`: the margins are the mean scores :math:`E[X_j]` and the
        cross-products :math:`E[X_j X_k]` of the :math:`J` items (not of the steps), and SRMSR
        compares the correlations of the scores, as R GDINA's ``modelfit()``; see
        :func:`flexpydcm._m2.m2_statistic`. These margins do not identify the steps of an item
        with several steps locally, so the rank of :math:`\Delta_2` is below the number of
        parameters and ``m2`` and ``df`` differ from GDINA's, which keeps
        :math:`df = J(J+1)/2 - q`; SRMSR is the same.

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            The responses the model was fitted to (0/1, NaN missing).
        item_names : sequence of str, optional
            Column names when ``data`` is an array.
        ci : float
            Level of the RMSEA2 confidence interval, in (0, 1).

        Returns
        -------
        DataFrame
            One row with columns ``m2``, ``df``, ``p``, ``rmsea``, the interval limits (named
            by percentile, ``rmsea_5`` and ``rmsea_95`` for ``ci=0.90``), ``srmsr``, ``tli`` and
            ``cfi`` (NaN for a sequential model with an item of more than two categories).

        Raises
        ------
        SpecificationError
            If ``ci`` is not in (0, 1), there are fewer than two items or the data do not
            match the model.

        Warns
        -----
        FlexpydcmWarning
            If the degrees of freedom are not positive; ``m2``, ``p``, ``tli``, ``cfi`` and the
            RMSEA2 columns are then NaN. If :math:`M_{2,0}` is not above both :math:`M_2` and
            :math:`df_0`; ``tli`` and ``cfi`` are then NaN.
        """
        from flexpydcm import _m2

        check_x64()
        self._unweighted("m2()")
        if self.spec.is_mc:
            raise SpecificationError("m2() is not available for MC-DINA models yet.")
        self._binary_attributes("m2()")
        self._single_group("m2()")
        if not 0.0 < ci < 1.0:
            raise SpecificationError(f"ci must be in (0, 1), got {ci}.")
        if self.spec.n_items < 2:
            raise SpecificationError("M2 needs at least two items.")
        responses, observed, _ = prepare_responses(self.spec, data, item_names=item_names)
        problem = build_problem(self._design, responses, observed)
        theta = self.free_parameters["estimate"].to_numpy()
        design = self._design
        steps = _m2.step_rows(design.item_source, design.item_step) if design.sequential else None
        values = _m2.m2_statistic(self._parameterization, theta, problem, level=ci, steps=steps)
        lower, upper = _m2.ci_column_names(ci)
        return pd.DataFrame(
            {
                "m2": [values.m2],
                "df": [values.df],
                "p": [values.p],
                "rmsea": [values.rmsea],
                lower: [values.rmsea_lower],
                upper: [values.rmsea_upper],
                "srmsr": [values.srmsr],
                "tli": [values.tli],
                "cfi": [values.cfi],
            }
        )

    def bootstrap(
        self,
        data: Any,
        *,
        n_replicates: int = 200,
        method: BootstrapMethod = "nonparametric",
        key: jax.Array,
        group: Any = None,
        item_names: Sequence[str] | None = None,
        level: float = 0.95,
        batch_size: int | None = None,
        progress: bool = False,
        verbose: bool | int = False,
    ) -> BootstrapResult:
        r"""Bootstrap standard errors and percentile intervals.

        Every replicate is a data set with as many persons as the data of the fit (in every
        group of a multiple-group model):

        - ``"nonparametric"``: persons drawn with replacement, with their missing responses
          (Efron & Tibshirani, 1993, ch. 6);
        - ``"parametric"``: attribute patterns drawn from the estimated class proportions and
          responses from the estimated item probabilities, as :func:`flexpydcm.simulate` does,
          with the missing responses of the data.

        The model is estimated on every replicate with the settings of the fit (one start; the
        priors and the fixed mastery proportion of :class:`~flexpydcm.EM` included),
        from the estimates of the fit so that the replicates stay at the same maximum. The
        proportions of the saturated distribution start with a weight of 0.01 on the uniform
        distribution, because EM cannot move a proportion away from 0. With :math:`B`
        converged replicates :math:`\hat\theta^{*}_b`,

        .. math::

            \widehat{\mathrm{se}} = \sqrt{\frac{1}{B - 1}
            \sum_b \bigl(\hat\theta^{*}_b - \bar\theta^{*}\bigr)^2},

        and the interval at level :math:`1 - \alpha` runs from the :math:`\alpha / 2` to the
        :math:`1 - \alpha / 2` quantile of the :math:`\hat\theta^{*}_b` (Efron & Tibshirani,
        1993, ch. 13). The replicates keep the order constraints of monotone items, which the
        asymptotic standard errors ignore. When an estimate is at the boundary of the parameter
        space the bootstrap distribution is not consistent either (Andrews, 2000), so its
        intervals are only a rough guide there.

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            The responses the model was fitted to.
        n_replicates : int
            Number of replicates, at least 2. Intervals need more than standard errors (1000
            or more).
        method : {"nonparametric", "parametric"}
            How the replicates are drawn.
        key : jax.Array
            JAX PRNG key, e.g. ``jax.random.key(0)``; the same key gives the same replicates.
        group : array-like of shape (n_persons,), optional
            Group of every person, as in :func:`flexpydcm.fit`.
        item_names : sequence of str, optional
            Column names when ``data`` is an array.
        level : float
            Level of the percentile intervals, in (0, 1).
        batch_size : int, optional
            Replicates estimated together (default: up to 16, fewer for large data). It changes
            the speed and the memory use, not the draws.
        progress : bool
            Show the number of finished replicates on ``sys.stderr``.
        verbose : bool or int
            Log to the ``flexpydcm`` logger, as in :func:`flexpydcm.fit`.

        Returns
        -------
        BootstrapResult
            Tables of the item parameters, class proportions and attribute prevalences.

        Raises
        ------
        SpecificationError
            If an argument is invalid, the data do not match the fit, the fit has sampling
            weights, or the model has covariates, mixture components or multiple-choice items, or
            attributes whose labels are interchangeable (the same items require them).

        Warns
        -----
        ConvergenceWarning
            If replicates did not converge or had an item (step) without responses. They are
            left out; see :attr:`BootstrapResult.converged`.
        """
        from flexpydcm.bootstrap import bootstrap

        return bootstrap(
            self,
            data,
            n_replicates=n_replicates,
            method=method,
            key=key,
            group=group,
            item_names=item_names,
            level=level,
            batch_size=batch_size,
            progress=progress,
            verbose=verbose,
        )

    def _item_fit_tables(
        self, data: Any, item_names: Sequence[str] | None, p_adjust: PAdjust
    ) -> ItemFitTables:
        check_x64()
        self._unweighted("Item fit")
        self._scored_responses("Item fit")
        self._single_group("Item fit")
        check_p_adjust(p_adjust)
        if self.spec.n_items < 2:
            raise SpecificationError("Item fit needs at least two items.")
        responses, observed, _ = prepare_responses(self.spec, data, item_names=item_names)
        if self.spec.is_sequential:
            return sequential_item_fit_tables(
                self.item_class_probs,
                self.class_probs,
                self._design.item_source,
                self._design.item_step,
                responses,
                observed,
                p_adjust=p_adjust,
            )
        return item_fit_tables(
            self.item_class_probs, self.class_probs, responses, observed, p_adjust=p_adjust
        )

    def item_fit(
        self,
        data: Any,
        *,
        item_names: Sequence[str] | None = None,
        p_adjust: PAdjust = "holm",
    ) -> pd.DataFrame:
        r"""Item-level fit: proportion correct and the worst-fitting pair of each item.

        The residual of the proportion correct, and of the Fisher-transformed correlation and
        the log odds ratio with every other item, each divided by its standard error under the
        model (Chen, de la Torre & Zhang, 2013):

        .. math::

            z_j = \frac{p_j - \hat p_j}{\sqrt{\hat p_j (1 - \hat p_j) / N_j}}, \qquad
            z^{(r)}_{jk} = \frac{Z(r_{jk}) - Z(\hat r_{jk})}{\sqrt{1 / (N_{jk} - 3)}}, \qquad
            z^{(l)}_{jk} = \frac{l_{jk} - \hat l_{jk}}
            {\sqrt{\sum_{a, b} 1 / (N_{jk} \hat p^{ab}_{jk})}}

        with :math:`Z(r) = \tfrac12\log\tfrac{1 + r}{1 - r}` and model-implied values (hats)
        from the estimated item and class probabilities, computed exactly. R GDINA's
        ``itemfit()`` approximates them by simulating responses. :math:`N_j` and
        :math:`N_{jk}` count the persons who answered the item(s); R GDINA uses all persons.
        The statistics compare the responses with the probabilities of the latent classes, so
        they are the same for binary and polytomous attributes.

        **Sequential models.** The same statistics for the indicators
        :math:`1\{X_j \ge h\}` of the steps and for the scores :math:`X_j = 0, \dots, H_j`:
        the proportion is that of :math:`X_j \ge h` for every step :math:`h`, over all persons
        who answered the item; the correlation of a pair is that of the scores; the log odds
        ratio of a pair is that of :math:`1\{X_j \ge h\}` and :math:`1\{X_k \ge h'\}` for the
        steps :math:`h, h'` with the largest :math:`|z|`, and its p-value is multiplied by the
        number of pairs of steps, :math:`H_j H_k` (Bonferroni; without those with an empty
        cell). With one step per item these are the statistics above. Chen, de la Torre & Zhang
        (2013) treat binary responses only: this extension is flexpydcm's own, not defined in
        the literature, and it is not checked against a reference implementation. R GDINA's
        ``itemfit()`` for sequential models is experimental and differs.

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            The responses the model was fitted to (0/1, or :math:`0, \dots, H_j` for a
            sequential model; NaN missing).
        item_names : sequence of str, optional
            Column names when ``data`` is an array.
        p_adjust : {"holm", "BH", "none"}
            Adjustment of the pair p-values for multiple tests, over the :math:`J - 1` pairs of
            each item.

        Returns
        -------
        DataFrame
            One row per item (per item and ``step`` for a sequential model, with the values of
            the pairs repeated on the steps of an item): ``item``, ``proportion``,
            ``expected_proportion``,
            ``z_proportion``, ``p_proportion``, then for ``correlation`` and
            ``log_odds_ratio``: ``max_z_<statistic>`` (the largest :math:`|z|` over the item's
            pairs), ``p_max_z_<statistic>`` and ``adj_p_max_z_<statistic>`` (its p-value,
            unadjusted and adjusted). A pair with an empty cell has no log odds ratio (NaN).
        """
        tables = self._item_fit_tables(data, item_names, p_adjust)
        if self.spec.is_sequential:
            names = np.asarray(self.spec.response_items, dtype=object)
            steps = {"step": self._design.item_step}
            return pd.DataFrame({"item": names[self._design.item_source], **steps, **tables.items})
        return pd.DataFrame({"item": list(self.spec.item_names), **tables.items})

    def item_pair_fit(
        self,
        data: Any,
        *,
        item_names: Sequence[str] | None = None,
        p_adjust: PAdjust = "holm",
    ) -> pd.DataFrame:
        r"""Fit of every item pair: correlation and log odds ratio residuals.

        The statistics of :meth:`item_fit` for each pair, with signed :math:`z`
        (observed minus expected).

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            The responses the model was fitted to (0/1, or :math:`0, \dots, H_j` for a
            sequential model; NaN missing).
        item_names : sequence of str, optional
            Column names when ``data`` is an array.
        p_adjust : {"holm", "BH", "none"}
            Adjustment of the p-values for multiple tests, over all pairs.

        Returns
        -------
        DataFrame
            One row per pair: ``item_1``, ``item_2``, ``n`` (persons who answered both),
            ``correlation``, ``expected_correlation``, ``z_correlation``, ``p_correlation``,
            ``adj_p_correlation``, ``log_odds_ratio``, ``expected_log_odds_ratio``,
            ``z_log_odds_ratio``, ``p_log_odds_ratio``, ``adj_p_log_odds_ratio``. A sequential
            model has ``step_1`` and ``step_2`` before ``log_odds_ratio``: the steps it is for.
        """
        tables = self._item_fit_tables(data, item_names, p_adjust)
        names = np.asarray(self.spec.response_items, dtype=object)
        table = pd.DataFrame(
            {
                "item_1": names[tables.first_item],
                "item_2": names[tables.second_item],
                **tables.pairs,
            }
        )
        if self.spec.is_sequential:
            table = table.astype({"step_1": "Int64", "step_2": "Int64"})
        return table

    def parameter_table(self) -> pd.DataFrame:
        """Return :meth:`Model.parameter_table` of the fitted model with the estimates as values.

        Pass it to ``fit(..., table=...)`` to continue from this fit, or copy values into the
        table of another model by row name, e.g. to fix the items of an item bank.

        Returns
        -------
        DataFrame
            ``value`` holds the estimates (and the fixed values), ``prior`` the item priors of
            the fit.
        """
        from flexpydcm._parameter_table import check_supported, design_table

        check_supported(self.spec)
        return design_table(self._design, self._delta, self._latent_params, self._method.item_prior)

    def free_parameter_names(self) -> list[str]:
        r"""Names of the free parameters, in the order of :attr:`vcov`.

        The names follow a fixed convention, which :meth:`wald` accepts:

        - ``item.param`` for an item parameter, with ``param`` as in :attr:`free_parameters`
          (``intercept``, ``A1``, ``A1:A2``, ``A1|A2``): ``"q3.A1:A2"``.
        - ``item.step2.param`` for step 2 of an item of a sequential or MC-DINA model.
        - ``group.item.param`` for an item freed across groups (or mixture components). An item
          shared by the groups has no group: ``item.param``.
        - ``latent.param`` for the latent distribution: ``"latent.slope[A1]"``. For
          ``Saturated`` the log-odds against the largest estimated class,
          ``"latent.log(101/000)"``; the reference class, and so the name, depends on the
          estimates. In a mixture model a class is a pattern of a component,
          ``101[component]``.
        - ``group.latent.param`` in a multiple-group model. With a common ability
          (:meth:`Model.with_common_ability`) the shared parameters have no group,
          ``"latent.slope[A1]"``, and the groups ``"g2.latent.mean"`` and
          ``"g2.latent.log(sd)"``.

        A fixed parameter has no name here, as it is not free. Equal parameters
        (:meth:`Model.equal_across_items`) are one free parameter, named by the first item that
        has it.

        Returns
        -------
        list of str
            One name per row of :attr:`free_parameters`.
        """
        from flexpydcm._hypothesis import free_parameter_names

        return free_parameter_names(self)

    def wald(self, hypothesis: Any, *, rhs: Any = None) -> pd.DataFrame:
        r"""Wald test of a linear or nonlinear hypothesis about the free parameters.

        .. math::

            H_0:\ g(\theta) = c, \qquad
            W = \bigl(g(\hat\theta) - c\bigr)^\top \bigl(G \hat V G^\top\bigr)^{-1}
            \bigl(g(\hat\theta) - c\bigr) \sim \chi^2_r, \qquad
            G = \frac{\partial g}{\partial\theta^\top}(\hat\theta)

        with :math:`\hat V` = :attr:`vcov`, computed as ``se=`` of :func:`~flexpydcm.fit` asked
        (Wald, 1943). A linear hypothesis has :math:`g(\theta) = L\theta` and :math:`G = L`;
        for a function, :math:`G` comes from automatic differentiation (the delta method). The
        tests of :meth:`item_model_tests` (de la Torre & Lee, 2013) and :meth:`dif` are special
        cases.

        Parameters
        ----------
        hypothesis : array-like, mapping, list of mappings or callable
            - an ``(r, n_params)`` matrix :math:`L`, with the columns in the order of
              :meth:`free_parameter_names` (a vector is one row);
            - ``{"q1.intercept": 1, "q2.intercept": -1}``: one linear combination, by name;
            - a list of such mappings: the rows of :math:`L`, tested jointly;
            - a function of the parameters, called with a mapping from name to value (a JAX
              scalar) and returning a value or a 1-D array, written with ``jax.numpy``: for
              example ``lambda p: p["q1.A1"] / p["q1.A2"]``.

            Any item with an equal parameter can name it (:meth:`Model.equal_across_items`).
        rhs : float or array-like of shape (r,), optional
            The value :math:`c` (default 0).

        Returns
        -------
        DataFrame
            One row: ``x2``, ``df`` (:math:`r`) and ``p``. ``x2`` and ``p`` are NaN, with a
            warning, if the hypothesis involves an item with a success probability at the bound
            of the EM (``probability_bound``), a latent class estimated with proportion 0, or
            parameters whose covariance is not positive definite. Compare the models with
            :func:`lr_test` then.

        Warns
        -----
        FlexpydcmWarning
            If the statistic is NaN for this reason.

        Raises
        ------
        SpecificationError
            Without :attr:`vcov`, for an unknown name, a matrix or ``rhs`` of the wrong shape,
            redundant restrictions, or a hypothesis that is not finite at the estimates.
        """
        from flexpydcm._hypothesis import wald_test

        check_x64()
        x2, df, p, reason = wald_test(self, hypothesis, rhs)
        if reason is not None:
            warnings.warn(
                f"The Wald statistic of the hypothesis is not valid: {reason}. x2 and p are NaN; "
                "fit the restricted model and use lr_test() instead.",
                FlexpydcmWarning,
                stacklevel=2,
            )
        return pd.DataFrame({"x2": [x2], "df": [df], "p": [p]})

    def lagrange(
        self,
        data: Any,
        *,
        release: Literal["fixed", "equal", "group", "item_model"] | Sequence[str | Sequence[str]],
        items: Sequence[str] | None = None,
        group: Any = None,
        item_names: Sequence[str] | None = None,
        information: Literal["hessian", "opg"] = "opg",
        p_adjust: PAdjust = "holm",
    ) -> pd.DataFrame:
        r"""Lagrange multiplier (score) tests of releasing constraints, without fitting again.

        With the score :math:`s` and the information :math:`I` of the model in which the
        constraint is released, both at the estimates of this fit,

        .. math::

            LM = s^\top I^{-1} s \sim \chi^2_{df}

        with :math:`df` the number of parameters the release adds (Rao, 1948). In large samples
        and under small violations it agrees with the likelihood ratio and Wald tests of the
        same constraint, which need the released model to be fitted. What is left of the score
        of the other parameters when EM stops is removed to first order. After a fit with priors
        (``EM(item_prior=..., class_prior=...)``) the log posterior takes the place of the
        log-likelihood.

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            The responses the model was fitted to.
        release : {"fixed", "equal", "group", "item_model"} or list
            The constraints to release, one test each:

            - ``"fixed"``: every fixed item parameter (:meth:`Model.fix`);
            - ``"equal"``: every item parameter equal to another one
              (:meth:`Model.equal_across_items`), which gets a value of its own;
            - ``"group"``: every item shared across groups, freed with all its parameters (DIF,
              as :meth:`dif`);
            - ``"item_model"``: every reduced item model (DINA, DINO, ACDM, LLM, RRUM),
              replaced by the G-DINA model with the same link. In a sequential model, every
              step by itself.
            - a list of names of fixed or equal parameters (``"q3.intercept"``, as in
              :meth:`free_parameter_names`). A list of names in the list releases them together
              in one test: all parameters of an equality constraint give the test of the whole
              constraint.
        items : sequence of str, optional
            With one of the four kinds, the items whose constraints are tested (default: all).
        group : array-like of shape (n_persons,), optional
            The persons' groups, for a multiple-group fit.
        item_names : sequence of str, optional
            Column names when ``data`` is an array.
        information : {"opg", "hessian"}
            The outer product of the persons' scores (default), or the observed information.
            Both agree when the constraint nearly holds. When it is clearly wrong, the observed
            information at the restricted estimates can be far too small in the released
            directions, or indefinite, and the statistic is then inflated or NaN (Freedman,
            2007; Morgan, Palmer & Ridout, 2007).
        p_adjust : {"holm", "BH", "none"}
            Adjustment of the p-values for multiple tests, over all rows.

        Returns
        -------
        DataFrame
            One row per test: ``released`` (the parameter names, or the item, with
            ``.step2`` for step 2 of a sequential item), ``x2``, ``df``, ``p``, ``adj_p`` and
            ``expected_change``, a dictionary from the name of every released parameter to the
            change of its value expected on release (one Newton step from this fit's
            estimates; Saris, Satorra & Sörbom, 1987). For ``"group"`` and ``"item_model"``
            it has all parameters of the item in the released model.

            ``x2``, ``p`` and the changes are NaN, with a warning, for an item with a success
            probability at the bound of the EM (``probability_bound``) or an information matrix
            that is not positive definite. Other probabilities at the bound are held there.

        Warns
        -----
        FlexpydcmWarning
            If a statistic is NaN for this reason.

        Raises
        ------
        SpecificationError
            If the model has no such constraint, a name is not a constrained parameter, or
            ``data`` are not those of the fit. Also for ``"group"`` and ``"item_model"`` with an
            item that has a prior, which does not determine the prior of the released
            parameters. Not available yet for MC-DINA models, mixture models, covariates,
            monotone items and ``EM(fixed_mastery=...)``.
        """
        from flexpydcm.lagrange import lagrange

        self._unweighted("lagrange()")
        return lagrange(
            self,
            data,
            release=release,
            items=items,
            group=group,
            item_names=item_names,
            information=information,
            p_adjust=p_adjust,
        )

    def profile_ci(
        self,
        data: Any,
        *,
        parameters: Sequence[str] | None = None,
        level: float = 0.95,
        group: Any = None,
        item_names: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        r"""Profile-likelihood confidence intervals of item parameters and mastery proportions.

        The interval of a parameter :math:`\psi` holds the values that the likelihood ratio test
        does not reject,

        .. math::

            \{v : 2\,[\ell(\hat\theta) - \max_{\theta: \psi = v} \ell(\theta)]
            \le \chi^2_{1,\,\text{level}}\}

        (Venzon & Moolgavkar, 1988). Unlike an interval from the standard error it need not be
        symmetric, stays in the range of the parameter and exists for an estimate at or near a
        probability of 0 or 1. Every end point takes several EM fits with the parameter fixed
        (as with :meth:`Model.fix` and ``EM(fixed_mastery=...)``), started from the estimates.

        For a true value at the boundary, :math:`\chi^2_1` is not the limiting distribution of the
        likelihood ratio, so the coverage is not exactly ``level`` there.

        Parameters
        ----------
        data : DataFrame or array-like
            The responses the model was fitted to.
        parameters : sequence of str, optional
            Item parameters named as in :meth:`free_parameter_names`, and ``"mastery.<attribute>"``
            for the mastery proportion of an attribute (a single group with binary attributes and
            the ``Saturated`` distribution). Default: all of these, except the parameters of
            monotone items, which are not available yet. Nor are the parameters of the latent
            distribution (``latent.*``).
        level : float
            Confidence level.
        group : array-like, optional
            Group labels, for a multiple-group model.
        item_names : sequence of str, optional
            Column names when ``data`` is an array.

        Returns
        -------
        DataFrame
            Columns ``parameter``, ``estimate`` (of a fit with a tighter tolerance), ``lower``,
            ``upper``, ``lower_at_bound`` and ``upper_at_bound``. An end point is at the bound if
            the test rejects no value on that side; it is then the end of the range: 0 or 1 for a
            mastery proportion, and for an item parameter the last value that keeps the success
            probabilities inside ``probability_bound``.

        Warns
        -----
        ConvergenceWarning
            If an interval is NaN, because a fit did not converge or found a larger likelihood
            than the estimates.

        Raises
        ------
        SpecificationError
            For an unknown or unavailable parameter, or if ``data`` are not those of the fit. Not
            available for fits with sampling weights, nor yet for sequential, MC-DINA and mixture
            models, covariates, and fits with
            ``EM(item_prior=..., class_prior=..., fixed_mastery=...)``.
        """
        from flexpydcm._profile import profile_ci

        self._unweighted("profile_ci()", LR_NOT_CHI_SQUARE)
        return profile_ci(
            self, data, parameters=parameters, level=level, group=group, item_names=item_names
        )

    def item_model_tests(
        self,
        data: Any | None = None,
        *,
        group: Any = None,
        test: ItemModelTest = "wald",
        items: Sequence[str] | None = None,
        models: Sequence[ItemModel] | None = None,
        p_adjust: PAdjust = "holm",
        item_names: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        r"""Test whether reduced models can replace the saturated G-DINA model item by item.

        For every item fitted with :class:`~flexpydcm.GDINA` that requires at least two
        attributes, and every reduced model (DINA, DINO, ACDM, LLM, RRUM by default). In a
        sequential model (:meth:`Model.sequential`) the tests are per step: :math:`p_j` below
        are the probabilities :math:`S_{jh}` of passing step :math:`h` of the item, whose
        processing function is the G-DINA model (Ma & de la Torre, 2016):

        - ``test="wald"``: with the success probabilities :math:`p_j` of the item's
          :math:`2^{K_j^*}` reduced patterns, the reduced model with link :math:`h` and design
          matrix :math:`D` holds when :math:`R\,h(p_j) = 0` for rows :math:`R` spanning the
          orthogonal complement of the columns of :math:`D`, and

          .. math::

              W_j = h(\hat p_j)^\top R^\top \bigl(R J \hat V_{\delta_j} J^\top R^\top\bigr)^{+}
              R\,h(\hat p_j) \sim \chi^2_{2^{K_j^*} - \operatorname{rank} D}

          with the delta-method Jacobian :math:`J = \partial h(p_j) / \partial \delta_j`
          (de la Torre & Lee, 2013; Ma, Iaconangelo & de la Torre, 2016). The covariance
          :math:`\hat V_{\delta_j}` is the item's block of :attr:`vcov`; R GDINA's
          ``modelcomp()`` uses the outer product of gradients, by default without the class
          proportions (``SE.type = 2``); ``se="opg"`` is its ``SE.type = 3``.
        - ``test="lr"``: the model is fitted again with only item :math:`j` replaced by the
          reduced model, and :math:`LR_j = 2(\ell - \ell_{j}) \sim \chi^2_{df}` with
          :math:`df` the difference in the number of item parameters (Sorrel, Abad, Olea, de
          la Torre & Barrada, 2017). The latent distribution, the hierarchy and the
          estimation settings stay those of this fit. In a sequential model only the step
          is replaced; the other steps of the item stay G-DINA. Not available with sampling
          weights.

        In a multiple-group fit (:meth:`Model.with_groups`) an item shared across groups is
        tested once, with the information of all groups, as R GDINA's ``modelcomp()``. An item
        freed across groups (:meth:`Model.free_across_groups`) is also tested once: the reduced
        model holds in every group, against G-DINA in every group. The Wald test stacks the
        groups' parameters :math:`(\delta^{(1)}_j, \dots, \delta^{(G)}_j)` with their joint
        covariance, the likelihood ratio test replaces the item in every group, and both have
        :math:`G` times the degrees of freedom.

        With polytomous attributes a :class:`~flexpydcm.GDINA` item is the pG-DINA model (Chen &
        de la Torre, 2013): its reduced patterns are those of the indicators :math:`1\{\alpha_k
        \ge q_{jk}\}`, and the same reduced models of these indicators are tested, as by R
        GDINA. An :class:`~flexpydcm.SPCDM` item has one probability per combination of the
        levels of its attributes, :math:`\prod_k M_k` in place of :math:`2^{K_j^*}`. Its
        reduced models by default are those one step below it: :class:`~flexpydcm.GDINA` (only
        reaching the required levels matters) and :class:`~flexpydcm.FAM` with the three links
        (no interactions between the attributes); any other special case can be given in
        ``models``: the reduced models of the pG-DINA, ``FAM(required_level=...)`` and
        :class:`~flexpydcm.GDM` (de la Torre, Qiu & Santos, 2025). An sp-CDM item that requires
        a single polytomous attribute is tested too, against the models that restrict it.

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items), optional
            The responses the model was fitted to; needed for ``test="lr"`` only.
        group : array-like of shape (n_persons,), optional
            The persons' groups, as given to :func:`~flexpydcm.fit`; needed for ``test="lr"``
            of a multiple-group fit only.
        test : {"wald", "lr"}
            Wald tests (from :attr:`vcov`) or likelihood ratio tests (by refitting).
        items : sequence of str, optional
            Items to test (default: every G-DINA item with at least two attributes and every
            sp-CDM item of which a model is a special case). An item of a sequential model
            stands for all its steps that can be tested.
        models : sequence of ItemModel, optional
            Reduced models (default: DINA, DINO, ACDM, LLM and RRUM for G-DINA items; G-DINA
            and FAM with the three links for sp-CDM items that require a polytomous
            attribute). A model is tested for the items of which it is a special case with
            fewer parameters. Not with ``monotone=True`` (see Notes).
        p_adjust : {"holm", "BH", "none"}
            Adjustment of the p-values for multiple tests, over all rows (as R GDINA).
        item_names : sequence of str, optional
            Column names when ``data`` is an array.

        Returns
        -------
        DataFrame
            One row per item and model: ``item``, ``model`` (with the options that are not the
            default, such as ``"FAM(link='logit')"``), ``x2``, ``df``, ``p``, ``adj_p``;
            for a sequential model one row per item, step and model, with a ``step`` column
            after ``item``. With ``test="wald"``, ``x2`` and ``p`` are NaN, with a warning, for
            an item with a success probability at the bound of the EM (``probability_bound``),
            where the derivatives of the logit and log links diverge, or a covariance of its
            parameters that is not finite and positive semidefinite; use ``test="lr"`` for it.
            With ``test="lr"`` they are NaN, with a warning, when the reduced model reverses the
            order of an item fitted with ``monotone=True`` and fits better (see Notes).

        Warns
        -----
        FlexpydcmWarning
            If a statistic is NaN for one of these reasons, or a tested item was fitted with
            ``monotone=True`` (see Notes).

        Raises
        ------
        SpecificationError
            If no item can be tested, a requested item is not a G-DINA item with at least two
            attributes (or an sp-CDM item) of which a model is a special case, a model is not
            a special case of any tested item or has ``monotone=True``, ``test="wald"``
            without :attr:`vcov` or ``test="lr"`` without ``data`` (or ``group``, for a
            multiple-group fit).

        Notes
        -----
        A reduced model with ``monotone=True`` adds inequalities to the equations
        :math:`R\,h(p_j) = 0`. The Wald statistic measures the equations only. The likelihood
        ratio statistic is that of the model without the constraint as long as its estimates
        are in order; otherwise it also contains the violation of the order, and where the
        inequalities hold with equality its distribution is a mixture of chi-square
        distributions (Self & Liang, 1987). So test the model without the constraint, and look
        at the order of the success probabilities of its fit.

        If the tested item itself was fitted with ``monotone=True``, the chi-square distribution
        holds only when the true success probabilities are strictly ordered. Under the DINA and
        the DINO model some are equal, so the p-values tend to be too large. A reduced model that
        reverses the order can even fit better: the models are not nested, the likelihood ratio
        statistic would be negative, and ``x2`` and ``p`` are NaN. (A negative statistic of a
        reduced model in order only comes from the convergence criterion and is returned.) A
        warning names these items. Fit the items without the constraint for these tests.

        References
        ----------
        Self, S. G., & Liang, K.-Y. (1987). Asymptotic properties of maximum likelihood
        estimators and likelihood ratio tests under nonstandard conditions. *Journal of the
        American Statistical Association*, 82(398), 605-610.
        """
        check_x64()
        self._unconstrained("item_model_tests()")
        if self.spec.is_mc:
            raise SpecificationError(
                f"item_model_tests() is not available for {self.spec.polytomous_kind} yet."
            )
        self._observed_groups_only("item_model_tests()")
        check_p_adjust(p_adjust)
        if test not in get_args(ItemModelTest):
            raise SpecificationError(f"Unknown test={test!r}; use 'wald' or 'lr'.")
        design = self._design
        names = self.spec.item_names  # one per Q-matrix row: an item, or a step of an item
        if items is not None:
            unknown = [name for name in items if name not in names]
            if unknown:
                raise SpecificationError(f"Unknown items: {', '.join(map(str, unknown))}.")
        tests = self._reduced_models(None if models is None else list(models))
        if items is not None:
            chosen = list(dict.fromkeys(items))
            wrong = [name for name in chosen if not any(names[j] == name for j in tests)]
            if wrong:
                raise SpecificationError(
                    "Only GDINA items with at least two attributes, and SPCDM items, can be "
                    "tested, against models that are special cases of theirs; not "
                    f"{', '.join(wrong)}."
                )
            tests = {j: tests[j] for name in chosen for j in tests if names[j] == name}
        if not tests:
            raise SpecificationError("No GDINA item with at least two attributes to test.")
        for model in models or ():
            if not any(model == other for pairs in tests.values() for other, _ in pairs):
                raise SpecificationError(
                    f"{_model_label(model)} is not a special case of the model of a tested item."
                )

        if test == "wald":
            rows = self._wald_rows(tests)
        else:
            self._unweighted("item_model_tests(test='lr')", LR_NOT_CHI_SQUARE)
            if data is None:
                raise SpecificationError("test='lr' fits the model again and needs data.")
            rows = self._lr_rows(tests, data, group, item_names)
        ordered = [j for j in tests if self.spec.items[j][1].monotone]
        if ordered:
            better = [
                f"{label} ({model})"
                for j, label in zip(ordered, self._test_labels(ordered), strict=True)
                for row, model, x2, _, _ in rows
                if test == "lr" and row == j and np.isnan(x2)
            ]
            not_nested = (
                " x2 and p are NaN where the reduced model reverses the order and fits better: "
                f"{', '.join(better)}."
                if better
                else ""
            )
            warnings.warn(
                f"The p-values may be too large for {', '.join(self._test_labels(ordered))}: "
                "with monotone=True the statistics have the chi-square distribution only if the "
                "true success probabilities are strictly ordered, which they are not under the "
                f"DINA and DINO models.{not_nested} Fit the model without monotone=True for "
                "these tests.",
                FlexpydcmWarning,
                stacklevel=2,
            )
        table = pd.DataFrame(rows, columns=["row", "model", "x2", "df", "p"])
        table["adj_p"] = adjust_p(table["p"].to_numpy(dtype=float), p_adjust)
        tested = table.pop("row").to_numpy()
        if design.sequential:
            table.insert(0, "step", [design.item_step[self._design_rows(j)[0]] for j in tested])
        table.insert(0, "item", [names[j] for j in tested])
        return table

    def _reduced_models(
        self, models: list[ItemModel] | None
    ) -> dict[int, list[tuple[ItemModel, np.ndarray]]]:
        """Reduced models to test for every row of the Q-matrix that has any.

        Every model comes with its design matrix over the latent classes. A model is left out
        for an item of which it is not a special case with fewer parameters.
        """
        for model in models or ():
            if not isinstance(model, ItemModel):
                raise SpecificationError(
                    f"models must be reduced item models such as DINA(), got {model!r}."
                )
        spec, design = self.spec, self._design
        patterns = attribute_patterns(spec.levels)

        def columns(model: ItemModel, j: int) -> np.ndarray:
            q_row = spec.q_matrix[j]
            return item_columns(model, q_row, spec.attribute_names, spec.levels, patterns).design

        has_levels = False
        tests: dict[int, list[tuple[ItemModel, np.ndarray]]] = {}
        for j, (_, item_model) in enumerate(spec.items):
            row = self._design_rows(j)[0]
            if design.structures[row] != "saturated":
                continue
            by_level = len(design.reduced_labels[row]) > 2 ** int(design.n_required[row])
            has_levels |= by_level
            default = LEVEL_REDUCED_MODELS if by_level else REDUCED_MODELS
            own = columns(item_model, j)
            candidates = [(model, columns(model, j)) for model in models or default]
            pairs = [(model, D) for model, D in candidates if is_special_case(D, own)]
            if pairs:
                tests[j] = pairs
        for model in models or ():
            if model.structure == "saturated" and (model.uses_levels or not has_levels):
                raise SpecificationError(
                    f"models must be reduced item models such as DINA(), got {model!r}."
                )
            if model.monotone:
                name = type(model).__name__
                raise SpecificationError(
                    f"item_model_tests() does not support {name}(monotone=True): with an order "
                    "constraint the statistic does not always have the chi-square distribution. "
                    f"Use {name}(), and check the order in the item_probabilities of a fit "
                    f"with {name}()."
                )
        return tests

    def _design_rows(self, j: int) -> np.ndarray:
        """Design rows of row ``j`` of the Q-matrix: one, or one per group if it is freed."""
        spec, design = self.spec, self._design
        column = spec.response_items.index(spec.item_names[j])
        step = spec.steps[j] if spec.steps else 1
        return np.flatnonzero((design.item_source == column) & (design.item_step == step))

    def _test_labels(self, rows: Sequence[int]) -> list[str]:
        """Names of rows of the Q-matrix in a message: the item, with its step if sequential."""
        names, design = self.spec.item_names, self._design
        if not design.sequential:
            return [names[j] for j in rows]
        return [f"{names[j]} (step {design.item_step[self._design_rows(j)[0]]})" for j in rows]

    def _wald_rows(
        self, tests: dict[int, list[tuple[ItemModel, np.ndarray]]]
    ) -> list[tuple[Any, ...]]:
        from flexpydcm._wald import item_wald_tests, usable_covariance

        if self.vcov is None:
            raise SpecificationError(
                "Wald tests need the covariance of the estimates; fit with se='opg' (as R "
                "GDINA) or another se."
            )
        item_index, param_index = self._parameterization.free
        bound = self._method.probability_bound
        margin = 1e-6 * bound
        rows = []
        invalid = []
        for j, pairs in tests.items():
            models = [model for model, _ in pairs]
            design_rows = self._design_rows(j)
            position = np.concatenate([np.flatnonzero(item_index == row) for row in design_rows])
            delta = self._delta[item_index[position], param_index[position]]
            vcov = self.vcov[np.ix_(position, position)]
            results = item_wald_tests(
                self._design,
                design_rows[0],
                delta,
                vcov,
                models,
                n_groups=len(design_rows),
                reduced_designs=[D for _, D in pairs],
            )
            _, classes = self._design.reduced_patterns(design_rows[0])
            # Under an attribute hierarchy, only the patterns that permitted classes have.
            design = self._design
            occurs = np.isin(
                np.arange(len(classes)), design.reduced[design_rows[0]][design.class_mask]
            )
            probabilities = self.item_class_probs[np.ix_(design_rows, classes[occurs])]
            at_bound = (probabilities <= bound + margin) | (probabilities >= 1 - bound - margin)
            if at_bound.any() or not usable_covariance(vcov):
                invalid.append(j)
                results = [(np.nan, df, np.nan) for _, df, _ in results]
            for model, (x2, df, p) in zip(models, results, strict=True):
                rows.append((j, _model_label(model), x2, df, p))
        if invalid:
            warnings.warn(
                f"The Wald statistics are not valid for "
                f"{', '.join(self._test_labels(invalid))}: a success "
                "probability is at the bound of the EM or the covariance of the item's "
                "parameters is not positive semidefinite; x2 and p are NaN. Use test='lr' for "
                "these items.",
                FlexpydcmWarning,
                stacklevel=3,
            )
        return rows

    def _lr_rows(
        self,
        tests: dict[int, list[tuple[ItemModel, np.ndarray]]],
        data: Any,
        group: Any,
        item_names: Sequence[str] | None,
    ) -> list[tuple[Any, ...]]:
        rows = []
        for j, pairs in tests.items():
            monotone = self.spec.items[j][1].monotone
            for model, _ in pairs:
                items = tuple(
                    (name, model if row == j else item_model)
                    for row, (name, item_model) in enumerate(self.spec.items)
                )
                reduced = self._refit(
                    replace(self.spec, items=items),
                    data,
                    group=group,
                    item_names=item_names,
                    method=replace(self._method, track=False, init=None),
                    se=None,
                )
                x2 = 2 * (self.loglik - reduced.loglik)
                if monotone and x2 < 0 and self._reverses_order(j, reduced):
                    x2 = np.nan
                df = len(self.parameters) - len(reduced.parameters)
                rows.append((j, _model_label(model), x2, df, float(stats.chi2.sf(x2, df))))
        return rows

    def _reverses_order(self, j: int, reduced: FitResult) -> bool:
        """Whether ``reduced`` breaks the order of the monotone item in row ``j``.

        If it does not, it is a special case of this fit, whose maximum is at least as high.
        """
        design = self._design
        for row in self._design_rows(j):
            lower = design.lower_sets[row].astype(bool)
            # Pattern g comes before h if every lower set that has h has g.
            before = (lower[:, :, None] | ~lower[:, None, :]).all(axis=0)
            patterns = design.reduced[row][design.class_mask]
            probs = reduced.item_class_probs[row][design.class_mask]
            falls = probs[:, None] > probs[None, :] + 1e-6
            if (falls & before[np.ix_(patterns, patterns)]).any():
                return True
        return False

    def dif(
        self,
        data: Any,
        *,
        group: Any,
        items: Sequence[str] | None = None,
        anchors: Sequence[str] | None = None,
        test: ItemModelTest = "wald",
        p_adjust: PAdjust = "holm",
        item_names: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        r"""Test every item for differential item functioning (DIF) across groups.

        ``self`` is a multiple-group fit (:meth:`Model.with_groups`) whose items are shared
        across groups. For every tested item the model is fitted again with only that item
        freed across groups (:meth:`Model.free_across_groups`), the other items serving as
        anchors. With ``anchors`` only the named items are shared: every other item is free
        across groups in all the fits, and the tested item is compared between the model that
        frees it too and the model that shares it. :func:`~flexpydcm.dif_screen` chooses the
        anchors from the data. The tests are

        - ``test="wald"``: its group-specific parameters
          :math:`\beta_j = (\delta^{(1)}_j, \dots, \delta^{(G)}_j)` are compared,

          .. math::

              W_j = (R\hat\beta_j)^\top \bigl(R\hat\Sigma_{\beta_j}R^\top\bigr)^{+}
              (R\hat\beta_j) \sim \chi^2_{p_j(G - 1)}

          with :math:`R` contrasting every group with the first (Hou, de la Torre &
          Nandakumar, 2014). :math:`\hat\Sigma_{\beta_j}` is the refit's covariance with this
          fit's ``se`` (``"opg"`` if it has none), including the covariances between groups;
          R GDINA's ``dif()`` uses ``SE.type = 2`` by default (``"opg"`` is ``SE.type = 3``)
          and leaves out the covariances between groups.
        - ``test="lr"``: :math:`X^2 = 2(\ell_j - \ell)` against this fit (with ``anchors``,
          against the fit that shares item :math:`j`), with :math:`df` the number of added
          parameters (Ma, Terzi & de la Torre, 2021). Not available with sampling weights.

        A fit with sampling weights is fitted again with the same weights (and
        ``se="sandwich"`` if it has none).

        An item of a sequential model (:meth:`Model.sequential`; Ma & de la Torre, 2016) is
        freed with all its steps and tested once: :math:`\delta^{(g)}_j` stacks the parameters
        of the steps and :math:`p_j` is their total number. R GDINA's
        ``dif(sequential = TRUE)`` tests every step by itself instead.

        With polytomous attributes :math:`\delta^{(g)}_j` are the parameters of the item's model
        in group :math:`g`: effects of the indicators :math:`1\{\alpha_k \ge q_{jk}\}` for the
        pG-DINA, of the levels for :class:`~flexpydcm.SPCDM`, :class:`~flexpydcm.FAM` and
        :class:`~flexpydcm.GDM`.

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            The responses the model was fitted to.
        group : array-like of shape (n_persons,)
            The persons' groups, as given to :func:`~flexpydcm.fit`.
        items : sequence of str, optional
            Items to test (default: every item shared across groups; with ``anchors``, those
            that are not anchors). An anchor can be tested too; the other anchors then serve.
        anchors : sequence of str, optional
            The items that are shared across groups (default: every item but the tested one). As
            the Q-matrix gives the attributes their meaning in every group, the list may be
            empty: every item is then free across groups.
        test : {"wald", "lr"}
            Wald or likelihood ratio tests.
        p_adjust : {"holm", "BH", "none"}
            Adjustment of the p-values for multiple tests, over the tested items.
        item_names : sequence of str, optional
            Column names when ``data`` is an array.

        Returns
        -------
        DataFrame
            One row per item: ``item``, ``converged`` (of the fits compared), ``x2``, ``df``, ``p``,
            ``adj_p``. With ``test="wald"``, ``x2`` and ``p`` are NaN, with a warning, for an
            item whose refit has a success probability at the bound of the EM
            (``probability_bound``) or a covariance of the item's parameters that is not
            finite and positive semidefinite; use ``test="lr"`` for it.

        Warns
        -----
        FlexpydcmWarning
            If a Wald statistic is NaN for this reason.

        Raises
        ------
        SpecificationError
            If the fit has no groups, a requested item or anchor is unknown or already freed
            across groups, or ``test`` is unknown.
        """
        from flexpydcm._dif import DIFTests, check_dif_model, invalid_wald_message, select_items

        check_x64()
        check_dif_model(self.spec, "dif()")
        check_p_adjust(p_adjust)
        if test not in get_args(ItemModelTest):
            raise SpecificationError(f"Unknown test={test!r}; use 'wald' or 'lr'.")
        shared = [name for name in self.spec.response_items if name not in self.spec.free_items]
        if anchors is None:
            free: frozenset[str] = frozenset()
        else:
            free = frozenset(shared) - frozenset(select_items(self.spec, anchors, "be anchors"))
        if items is None:
            selected = shared if anchors is None else [name for name in shared if name in free]
        else:
            selected = select_items(self.spec, items, "be tested")
        if not selected:
            raise SpecificationError("No item shared across groups to test.")
        if test == "lr":
            self._unweighted("dif(test='lr')", LR_NOT_CHI_SQUARE)
        default_se: SEMethod = "sandwich" if self.is_weighted else "opg"

        def refit(spec: Model, se: SEMethod | None) -> FitResult:
            return self._refit(
                spec,
                data,
                group=group,
                item_names=item_names,
                weights=self._weights,
                method=replace(self._method, track=False, init=None),
                se=se,
            )

        tests = DIFTests(
            self.spec,
            refit,
            test,
            (self.se_method or default_se) if test == "wald" else None,
            {(frozenset(), None): self},
        )
        table = pd.DataFrame([tests.run(name, free) for name in selected])
        table["adj_p"] = adjust_p(table["p"].to_numpy(dtype=float), p_adjust)
        invalid = table.loc[table["x2"].isna(), "item"].tolist()
        if test == "wald" and invalid:
            warnings.warn(invalid_wald_message(invalid), FlexpydcmWarning, stacklevel=2)
        return table

    def validate_q_matrix(
        self,
        data: Any,
        *,
        method: QValidationMethod = "pvaf",
        pvaf_cutoff: float = 0.95,
        alpha: float = 0.05,
        hull_index: HullIndex = "pvaf",
        item_names: Sequence[str] | None = None,
    ) -> QMatrixValidation:
        r"""Suggest a Q-matrix from the proportion of variance accounted for (PVAF).

        With the posterior class probabilities :math:`r_{ic}` of this fit, the success
        probabilities :math:`\hat p_{jc} = \sum_i x_{ij} r_{ic} / \sum_i r_{ic}` (over the
        persons who answered the item) and the class proportions :math:`\pi_c`, every
        candidate q-vector :math:`q` of item :math:`j` groups the classes by the attributes it
        requires, and

        .. math::

            \varsigma^2_{jq} = \sum_g w_g\bigl(\hat P_{jg} - \bar P_j\bigr)^2, \qquad
            \mathrm{PVAF}_{jq} = \varsigma^2_{jq} \big/ \varsigma^2_{j\mathbf 1}

        with group weights :math:`w_g = \sum_{c \in g}\pi_c`, group probabilities
        :math:`\hat P_{jg} = \sum_{c \in g}\pi_c \hat p_{jc} / w_g` and their mean
        :math:`\bar P_j` (de la Torre & Chiu, 2016). The suggested q-vector has the fewest
        attributes among those with :math:`\mathrm{PVAF} > \epsilon`, the largest PVAF among
        those with the same number, as R GDINA's ``Qval(method = "PVAF")``.

        ``method="stepwise_wald"`` (Ma & de la Torre, 2020; R GDINA's ``Qval(method =
        "wald")``) starts every item from the attribute with the largest PVAF and, while the
        PVAF of the current q-vector is below :math:`\epsilon`, adds the attribute whose effect
        is significant at level ``alpha`` by a Wald test and whose q-vector has the largest
        PVAF, removing attributes whose effect is no longer significant. The Wald tests use the
        covariance of the item's pooled success probabilities from the outer product of the
        per-person scores of all items' success probabilities, at the posterior of this fit
        (the latent distribution left out, as GDINA's default ``SE.type = 2``); see
        :func:`flexpydcm._qmatrix.stepwise_wald`.

        ``method="hull"`` (Nájera, Sorrel, de la Torre & Abad, 2021; R cdmTools'
        ``valQ(iterative = "none")``) needs no cutoff. For every item it takes the q-vector with
        the largest fit index among those with :math:`k = 1, \dots, K` attributes, removes the
        points :math:`(2^k, f_k)` below the upper convex hull that starts at the origin, and
        suggests the q-vector at the vertex with the largest ratio of the slope before it to the
        slope after it; see :func:`flexpydcm._qmatrix.hull_statistics`. The fit index is the
        PVAF or McFadden's pseudo :math:`R^2` (:func:`flexpydcm._qmatrix.mcfadden_r2`).

        All methods assume a saturated G-DINA fit; refit with the suggested Q-matrix to
        iterate.

        For a sequential model (:meth:`Model.sequential`; Ma & de la Torre, 2016) every step
        is validated as the binary item it is in the likelihood: its response is
        :math:`1\{X_j \ge h\}` and only the persons who reached the step
        (:math:`X_j \ge h - 1`) count, so that :math:`\hat p_{jhc}` estimates the processing
        function :math:`S_{jh}`. The suggested Q-matrix has one row per step, indexed by
        (item, step), and the tables have a ``step`` column (as R GDINA's ``Qval()`` for
        ``sequential = TRUE``). ``method="hull"`` is not available for sequential models.

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            The responses the model was fitted to.
        method : {"pvaf", "stepwise_wald", "hull"}
            How the q-vectors are chosen.
        pvaf_cutoff : float
            :math:`\epsilon`, in (0, 1).
        alpha : float
            Significance level of the Wald tests of ``"stepwise_wald"``, in (0, 1).
        hull_index : {"pvaf", "r2"}
            Fit index of ``"hull"``.
        item_names : sequence of str, optional
            Column names when ``data`` is an array.

        Returns
        -------
        QMatrixValidation
            ``q_matrix`` (suggested), ``changed`` (entries that differ), ``pvaf`` (every
            item and candidate q-vector) and, for ``"hull"``, ``hull``.

        Raises
        ------
        SpecificationError
            If ``method`` or ``hull_index`` is unknown, ``pvaf_cutoff`` or ``alpha`` is not in
            (0, 1), the fit
            has groups, polytomous attributes or is an MC-DINA model, ``method="hull"`` is
            used with a sequential model, or for ``"stepwise_wald"`` an item is not a G-DINA
            item or the attributes have a hierarchy.
        """
        from flexpydcm._qmatrix import (
            AdditionTests,
            hull_table,
            mcfadden_r2,
            pvaf,
            stepwise_wald,
            suggest_by_hull,
            validation_tables,
        )

        check_x64()
        self._unweighted("validate_q_matrix()")
        self._unconstrained("validate_q_matrix()")
        if self.spec.is_mc:
            raise SpecificationError("validate_q_matrix() is not available for MC-DINA models yet.")
        self._binary_attributes("validate_q_matrix()")
        self._single_group("validate_q_matrix()")
        if method not in get_args(QValidationMethod):
            raise SpecificationError(
                f"Unknown method={method!r}; use 'pvaf', 'stepwise_wald' or 'hull'."
            )
        if method == "hull" and self.spec.is_sequential:
            raise SpecificationError(
                "method='hull' is not available for the sequential model yet; "
                "use 'pvaf' or 'stepwise_wald'."
            )
        if hull_index not in get_args(HullIndex):
            raise SpecificationError(f"Unknown hull_index={hull_index!r}; use 'pvaf' or 'r2'.")
        if not 0.0 < pvaf_cutoff < 1.0:
            raise SpecificationError(f"pvaf_cutoff must be in (0, 1), got {pvaf_cutoff}.")
        if not 0.0 < alpha < 1.0:
            raise SpecificationError(f"alpha must be in (0, 1), got {alpha}.")
        design = self._design
        if method == "stepwise_wald":
            if any(structure != "saturated" for structure in design.structures):
                raise SpecificationError(
                    "method='stepwise_wald' needs every item fitted with GDINA()."
                )
            if not design.class_mask.all():
                raise SpecificationError(
                    "method='stepwise_wald' is not available with an attribute hierarchy."
                )
        responses, observed, _ = prepare_responses(self.spec, data, item_names=item_names)
        posterior = self._posterior(responses, observed, uniform_prior=False)
        # One column per row of the Q-matrix: a step is answered by those who reached it.
        responses, observed = expand_responses(
            design, responses, observed, np.zeros(responses.shape[0], dtype=int)
        )
        variances, pvaf_values = pvaf(
            posterior, responses, observed, self.class_probs, design.patterns
        )
        suggested = None
        if method == "stepwise_wald":
            tests = AdditionTests.from_fit(
                posterior,
                responses,
                observed,
                design.patterns,
                design.reduced,
                self.item_class_probs,
            )
            suggested = stepwise_wald(tests, pvaf_values, cutoff=pvaf_cutoff, alpha=alpha)
        hull = None
        if method == "hull":
            n_attributes = len(self.spec.attribute_names)
            index_values = (
                pvaf_values
                if hull_index == "pvaf"
                else mcfadden_r2(posterior, responses, observed, design.patterns)
            )
            suggested, position, best, statistics = suggest_by_hull(index_values, n_attributes)
            hull = hull_table(
                self.spec.item_names, n_attributes, suggested, position, best, statistics
            )
        return validation_tables(
            self.spec.item_names,
            self.spec.attribute_names,
            self.spec.q_matrix,
            variances,
            pvaf_values,
            pvaf_cutoff,
            suggested=suggested,
            hull=hull,
            steps=design.item_step if design.sequential else None,
        )

    def summary(self) -> str:
        """Return a short text summary of the fit."""
        return "\n".join(
            [
                *self._header("Diagnostic classification model, EM"),
                f"  log-likelihood: {self.loglik:.4f}  parameters: {self.n_params}",
                f"  AIC: {self.aic:.2f}  BIC: {self.bic:.2f}",
                self._prevalence_line(),
            ]
        )

    def __repr__(self) -> str:
        """Return the summary."""
        return self.summary()


@dataclass(frozen=True, eq=False, repr=False)
class VBFitResult(ExplainsUnsupported, JSONResult, _BaseResult):
    """Result of variational Bayes estimation (:class:`flexpydcm.VB`).

    ``item_class_probs`` and ``class_probs`` are posterior means.
    """

    _unsupported = VB_RESULT

    elbo: float
    """Evidence lower bound, a lower bound of the log marginal likelihood."""
    beta_a: np.ndarray
    """First shape parameter of the Beta posteriors, shape (n_items, n_groups)."""
    beta_b: np.ndarray
    """Second shape parameter of the Beta posteriors, shape (n_items, n_groups)."""
    dirichlet: np.ndarray
    """Parameters of the Dirichlet posterior of the class proportions, shape (n_classes,), or
    (n_groups, n_classes) for a multiple-group model."""

    def _group_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and variance of the group success probabilities."""
        a, b = self.beta_a, self.beta_b
        return a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))

    @property
    def item_probabilities(self) -> pd.DataFrame:
        """Posterior of the success probability for each reduced pattern of each item.

        Columns ``item``, ``pattern``, ``probability`` (posterior mean) and ``sd``; a
        multiple-group model has a ``group`` column after ``item`` (``None`` for a shared item).
        """
        variance = np.einsum("jg,jlg->jl", self._group_moments()[1], self._design.H)
        return self._per_reduced_pattern(
            {"probability": self.item_class_probs, "sd": np.sqrt(variance)}
        )

    @property
    def classes(self) -> pd.DataFrame:
        """Posterior of the class proportions: ``pattern``, ``proportion`` (mean) and ``sd``.

        A multiple-group model has a leading ``group`` column.
        """
        mean, total = self.class_probs, self.dirichlet.sum(axis=-1, keepdims=True)
        return super().classes.assign(sd=np.ravel(np.sqrt(mean * (1 - mean) / (total + 1))))

    @property
    def parameters(self) -> pd.DataFrame:
        """Posterior of the item parameters: columns ``item``, ``param``, ``mean`` and ``sd``.

        A multiple-group model has a ``group`` column (``None`` for a shared item). Exact for the
        identity link, where the parameters are linear in the success probabilities. For an MC-DINA
        model (:meth:`Model.mc_dina`): ``item``, ``group`` (the options coded for the group),
        ``option``, ``mean`` and ``sd`` of the option probabilities, whose posterior is Dirichlet.

        Raises
        ------
        SpecificationError
            If an item uses a logit or log link.
        """
        design = self._design
        if self.spec.is_mc:
            return option_posterior_frame(self.spec, design, self.beta_a, self.beta_b)
        if any(link != "identity" for link in design.links):
            hint = (
                ", or fit GDINA(link='logit') with VB(logit_prior='normal')"
                if "logit" in design.links
                else ""
            )
            raise SpecificationError(
                f"parameters is only available for the identity link; use item_probabilities{hint}."
            )
        weights = np.einsum("jpl,jlg->jpg", design.M_pinv, design.H)  # delta_j = weights_j @ p_j
        group_mean, group_variance = self._group_moments()
        mean = np.einsum("jpg,jg->jp", weights, group_mean)
        sd = np.sqrt(np.einsum("jpg,jg->jp", weights**2, group_variance))
        return parameter_frame(design, {"mean": mean, "sd": sd})

    def summary(self) -> str:
        """Return a short text summary of the fit."""
        return "\n".join(
            [
                *self._header("Diagnostic classification model, variational Bayes"),
                f"  ELBO: {self.elbo:.4f}",
                self._prevalence_line(),
            ]
        )

    def __repr__(self) -> str:
        """Return the summary."""
        return self.summary()


def lr_test(restricted: FitResult, full: FitResult) -> pd.DataFrame:
    r"""Likelihood ratio test of two nested models fitted to the same data.

    .. math::

        X^2 = 2(\ell_{\text{full}} - \ell_{\text{restricted}}) \sim \chi^2_{q_{\text{full}} -
        q_{\text{restricted}}}

    with :math:`q` the numbers of free parameters (Wilks, 1938). Whether the models are nested
    is not checked: ``restricted`` must be a special case of ``full``. When the restriction puts
    parameters on the boundary of the parameter space (for example class proportions of zero)
    the :math:`\chi^2` distribution does not hold. Nor does it hold for a weighted
    log-likelihood, so fits with sampling weights are refused.

    Parameters
    ----------
    restricted : FitResult
        The model with fewer parameters.
    full : FitResult
        The model with more parameters.

    Returns
    -------
    DataFrame
        Index ``restricted`` and ``full``; columns ``loglik``, ``n_params``, ``aic``, ``bic``,
        and ``x2``, ``df``, ``p`` in the ``full`` row (NaN in the ``restricted`` row).

    Raises
    ------
    SpecificationError
        If the results are not :class:`FitResult`, have sampling weights, differ in persons or
        items, or ``restricted`` does not have fewer parameters than ``full``.
    """
    if not isinstance(restricted, FitResult) or not isinstance(full, FitResult):
        raise SpecificationError("lr_test compares two FitResult objects (EM fits).")
    for result in (restricted, full):
        result._unweighted("lr_test()", LR_NOT_CHI_SQUARE)
    if restricted.n_persons != full.n_persons:
        raise SpecificationError(
            f"The fits have {restricted.n_persons} and {full.n_persons} persons; "
            "they must be fitted to the same data."
        )
    if restricted.spec.item_names != full.spec.item_names:
        raise SpecificationError("The fits must have the same items in the same order.")
    df = full.n_params - restricted.n_params
    if df <= 0:
        raise SpecificationError(
            f"restricted has {restricted.n_params} parameters and full {full.n_params}; "
            "restricted must have fewer."
        )
    x2 = 2 * (full.loglik - restricted.loglik)
    return pd.DataFrame(
        {
            "loglik": [restricted.loglik, full.loglik],
            "n_params": [restricted.n_params, full.n_params],
            "aic": [restricted.aic, full.aic],
            "bic": [restricted.bic, full.bic],
            "x2": [np.nan, x2],
            "df": [np.nan, df],
            "p": [np.nan, float(stats.chi2.sf(x2, df))],
        },
        index=["restricted", "full"],
    )

"""Estimation results."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpydcm import _core
from flexpydcm._classification import ClassificationAccuracy, classification_statistics
from flexpydcm._data import prepare_responses
from flexpydcm._design import Design, pattern_labels
from flexpydcm._itemfit import ItemFitTables, item_fit_tables
from flexpydcm._padjust import PAdjust, check_p_adjust
from flexpydcm._params import FreeParameterization
from flexpydcm._precision import check_x64
from flexpydcm.errors import SpecificationError
from flexpydcm.method import EM
from flexpydcm.model import Model

__all__ = ["ClassificationAccuracy", "FitResult", "ScoreMethod", "VBFitResult"]

ScoreMethod = Literal["EAP", "MAP", "MLE"]

_class_posterior = jax.jit(_core.class_posterior)


@dataclass(frozen=True, eq=False, repr=False)
class _BaseResult:
    """Fields and person-level methods shared by all results."""

    spec: Model
    """Model specification that was estimated."""
    item_class_probs: np.ndarray
    """Success probability of every item in every latent class, shape (n_items, n_classes)."""
    class_probs: np.ndarray
    """Latent class proportions, shape (n_classes,)."""
    posterior: np.ndarray
    """Posterior class membership of the fitted persons, shape (n_persons, n_classes)."""
    n_persons: int
    """Number of persons."""
    n_iter: int
    """Number of iterations."""
    converged: bool
    """Whether the convergence criterion was met."""
    _design: Design = field(kw_only=True)
    _expected_logs: tuple[np.ndarray, np.ndarray, np.ndarray] = field(kw_only=True)

    def _per_reduced_pattern(self, columns: dict[str, np.ndarray]) -> pd.DataFrame:
        """Tabulate (n_items, n_classes) arrays by the reduced patterns of each item."""
        rows = []
        for j, item in enumerate(self.spec.item_names):
            labels, classes = self._design.reduced_patterns(j)
            rows.append(
                pd.DataFrame(
                    {
                        "item": item,
                        "pattern": labels,
                        **{name: values[j, classes] for name, values in columns.items()},
                    }
                )
            )
        return pd.concat(rows, ignore_index=True)

    @property
    def item_probabilities(self) -> pd.DataFrame:
        """Success probability for each reduced attribute pattern of each item.

        Columns ``item``, ``pattern`` (over the item's required attributes in Q-matrix column
        order, e.g. ``"10"``) and ``probability``.
        """
        return self._per_reduced_pattern({"probability": self.item_class_probs})

    @property
    def classes(self) -> pd.DataFrame:
        """Latent class proportions: columns ``pattern`` and ``proportion``."""
        return pd.DataFrame(
            {"pattern": pattern_labels(self._design.patterns), "proportion": self.class_probs}
        )

    @property
    def attributes(self) -> pd.DataFrame:
        """Attribute prevalences: columns ``attribute`` and ``prevalence``."""
        return pd.DataFrame(
            {
                "attribute": self.spec.attribute_names,
                "prevalence": self.class_probs @ self._design.patterns,
            }
        )

    def score(
        self,
        data: Any,
        *,
        item_names: Sequence[str] | None = None,
        method: ScoreMethod = "EAP",
    ) -> pd.DataFrame:
        """Estimate the attribute profiles of persons.

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            Responses coded 0/1; NaN is missing. Columns must be exactly the model's items.
        item_names : sequence of str, optional
            Column names when ``data`` is an array.
        method : {"EAP", "MAP", "MLE"}
            ``"EAP"``: posterior mastery probability of each attribute. ``"MAP"`` / ``"MLE"``:
            the 0/1 attribute pattern of the class with the highest posterior probability /
            likelihood.

        Returns
        -------
        DataFrame
            One row per person and one column per attribute.
        """
        check_x64()
        if method not in get_args(ScoreMethod):
            raise SpecificationError(f"Unknown method={method!r}; use 'EAP', 'MAP' or 'MLE'.")
        responses, observed, index = prepare_responses(self.spec, data, item_names=item_names)
        posterior = self._posterior(responses, observed, uniform_prior=method == "MLE")
        patterns = self._design.patterns
        values = (
            posterior @ patterns if method == "EAP" else patterns[posterior.argmax(1)].astype(int)
        )
        return pd.DataFrame(values, index=index, columns=list(self.spec.attribute_names))

    def _posterior(
        self, responses: np.ndarray, observed: np.ndarray, *, uniform_prior: bool
    ) -> np.ndarray:
        """Posterior class probabilities of persons, shape (n_persons, n_classes).

        With ``uniform_prior`` the class proportions are replaced by a uniform distribution
        over the permitted classes, so that the posterior is the normalised likelihood.
        """
        log_p, log_1mp, log_class_probs = self._expected_logs
        if uniform_prior:
            with np.errstate(divide="ignore"):
                log_class_probs = np.log(self._design.class_mask.astype(float))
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
            Responses coded 0/1; NaN is missing.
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

    def _header(self, title: str) -> list[str]:
        models = ", ".join(sorted({type(model).__name__ for _, model in self.spec.items}))
        return [
            f"{title} ({models})",
            f"  persons: {self.n_persons}  items: {self.spec.n_items}  "
            f"attributes: {self.spec.n_attributes}",
            f"  latent distribution: {type(self.spec.latent).__name__}  "
            f"permitted patterns: {int(self._design.class_mask.sum())} of {self.spec.n_classes}",
            f"  iterations: {self.n_iter}  converged: {self.converged}",
        ]

    def _prevalence_line(self) -> str:
        prevalence = self.attributes
        return "  attribute prevalence: " + ", ".join(
            f"{name}={value:.3f}"
            for name, value in zip(prevalence["attribute"], prevalence["prevalence"], strict=True)
        )


@dataclass(frozen=True, eq=False, repr=False)
class FitResult(_BaseResult):
    """Result of marginal maximum likelihood estimation (:class:`flexpydcm.EM`)."""

    parameters: pd.DataFrame
    """Item parameters: columns ``item``, ``param``, ``estimate`` and ``se``."""
    latent: pd.DataFrame
    """Parameters of the latent distribution: columns ``param``, ``estimate`` and ``se``.

    Log-odds and interactions for ``Independent`` / ``LogLinear``, intercepts and slopes for
    ``HigherOrder``; empty for ``Saturated``, whose proportions are in ``classes``.
    """
    loglik: float
    """Marginal log-likelihood."""
    vcov: np.ndarray | None
    """Covariance matrix of the free parameters, or ``None`` when fitted with ``se=None``.

    Rows and columns follow :attr:`free_parameters`.
    """
    se_method: str | None
    """How :attr:`vcov` was computed (``"hessian"``), or ``None``."""
    free_parameters: pd.DataFrame
    """The free parameters indexing :attr:`vcov`: columns ``block``, ``item``, ``param``,
    ``estimate``.

    ``block`` is ``"item"`` for the item parameters (``item`` is the item name; same rows and
    order as :attr:`parameters`) and ``"latent"`` for the latent distribution (``item`` is
    ``None``). For ``Saturated`` the latent rows are the log-odds of the permitted classes
    against the largest estimated class, named like ``log(101/000)``; for other distributions
    they are the rows of :attr:`latent`.
    """
    _parameterization: FreeParameterization = field(kw_only=True)
    _delta: np.ndarray = field(kw_only=True)
    _latent_params: np.ndarray = field(kw_only=True)
    _method: EM = field(kw_only=True)

    @property
    def n_params(self) -> int:
        """Number of free parameters (item parameters and latent distribution)."""
        return len(self.parameters) + self._design.n_latent_params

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
        return float(self.deviance + np.log(self.n_persons) * self.n_params)

    def m2(
        self, data: Any, *, item_names: Sequence[str] | None = None, ci: float = 0.90
    ) -> pd.DataFrame:
        r"""Limited-information fit: :math:`M_2`, RMSEA2 and SRMSR.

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
            by percentile, ``rmsea_5`` and ``rmsea_95`` for ``ci=0.90``) and ``srmsr``.

        Raises
        ------
        SpecificationError
            If ``ci`` is not in (0, 1), there are fewer than two items or the data do not
            match the model.

        Warns
        -----
        FlexpydcmWarning
            If the degrees of freedom are not positive; ``m2``, ``p`` and the RMSEA2 columns are
            then NaN.
        """
        from flexpydcm import _m2
        from flexpydcm.fit import build_problem

        check_x64()
        if not 0.0 < ci < 1.0:
            raise SpecificationError(f"ci must be in (0, 1), got {ci}.")
        if self.spec.n_items < 2:
            raise SpecificationError("M2 needs at least two items.")
        responses, observed, _ = prepare_responses(self.spec, data, item_names=item_names)
        problem = build_problem(self._design, responses, observed)
        theta = self.free_parameters["estimate"].to_numpy()
        values = _m2.m2_statistic(self._parameterization, theta, problem, level=ci)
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
            }
        )

    def _item_fit_tables(
        self, data: Any, item_names: Sequence[str] | None, p_adjust: PAdjust
    ) -> ItemFitTables:
        check_x64()
        check_p_adjust(p_adjust)
        if self.spec.n_items < 2:
            raise SpecificationError("Item fit needs at least two items.")
        responses, observed, _ = prepare_responses(self.spec, data, item_names=item_names)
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

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            The responses the model was fitted to (0/1, NaN missing).
        item_names : sequence of str, optional
            Column names when ``data`` is an array.
        p_adjust : {"holm", "BH", "none"}
            Adjustment of the pair p-values for multiple tests, over the :math:`J - 1` pairs of
            each item.

        Returns
        -------
        DataFrame
            One row per item: ``item``, ``proportion``, ``expected_proportion``,
            ``z_proportion``, ``p_proportion``, then for ``correlation`` and
            ``log_odds_ratio``: ``max_z_<statistic>`` (the largest :math:`|z|` over the item's
            pairs), ``p_max_z_<statistic>`` and ``adj_p_max_z_<statistic>`` (its p-value,
            unadjusted and adjusted). A pair with an empty cell has no log odds ratio (NaN).
        """
        tables = self._item_fit_tables(data, item_names, p_adjust)
        return pd.DataFrame({"item": list(self.spec.item_names), **tables.items})

    def item_pair_fit(
        self,
        data: Any,
        *,
        item_names: Sequence[str] | None = None,
        p_adjust: PAdjust = "holm",
    ) -> pd.DataFrame:
        """Fit of every item pair: correlation and log odds ratio residuals.

        The statistics of :meth:`item_fit` for each pair, with signed :math:`z`
        (observed minus expected).

        Parameters
        ----------
        data : DataFrame or array-like, shape (n_persons, n_items)
            The responses the model was fitted to (0/1, NaN missing).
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
            ``z_log_odds_ratio``, ``p_log_odds_ratio``, ``adj_p_log_odds_ratio``.
        """
        tables = self._item_fit_tables(data, item_names, p_adjust)
        names = np.asarray(self.spec.item_names, dtype=object)
        return pd.DataFrame(
            {
                "item_1": names[tables.first_item],
                "item_2": names[tables.second_item],
                **tables.pairs,
            }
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
class VBFitResult(_BaseResult):
    """Result of variational Bayes estimation (:class:`flexpydcm.VB`).

    ``item_class_probs`` and ``class_probs`` are posterior means.
    """

    elbo: float
    """Evidence lower bound, a lower bound of the log marginal likelihood."""
    beta_a: np.ndarray
    """First shape parameter of the Beta posteriors, shape (n_items, n_groups)."""
    beta_b: np.ndarray
    """Second shape parameter of the Beta posteriors, shape (n_items, n_groups)."""
    dirichlet: np.ndarray
    """Parameters of the Dirichlet posterior of the class proportions, shape (n_classes,)."""

    def _group_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and variance of the group success probabilities."""
        a, b = self.beta_a, self.beta_b
        return a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))

    @property
    def item_probabilities(self) -> pd.DataFrame:
        """Posterior of the success probability for each reduced pattern of each item.

        Columns ``item``, ``pattern``, ``probability`` (posterior mean) and ``sd``.
        """
        variance = np.einsum("jg,jlg->jl", self._group_moments()[1], self._design.H)
        return self._per_reduced_pattern(
            {"probability": self.item_class_probs, "sd": np.sqrt(variance)}
        )

    @property
    def classes(self) -> pd.DataFrame:
        """Posterior of the class proportions: ``pattern``, ``proportion`` (mean) and ``sd``."""
        mean, total = self.class_probs, self.dirichlet.sum()
        return super().classes.assign(sd=np.sqrt(mean * (1 - mean) / (total + 1)))

    @property
    def parameters(self) -> pd.DataFrame:
        """Posterior of the item parameters: columns ``item``, ``param``, ``mean`` and ``sd``.

        Exact for the identity link, where the parameters are linear in the success
        probabilities.

        Raises
        ------
        SpecificationError
            If an item uses a logit or log link.
        """
        design = self._design
        if any(link != "identity" for link in design.links):
            raise SpecificationError(
                "parameters is only available for the identity link; use item_probabilities."
            )
        weights = np.einsum("jpl,jlg->jpg", design.M_pinv, design.H)  # delta_j = weights_j @ p_j
        group_mean, group_variance = self._group_moments()
        mean = np.einsum("jpg,jg->jp", weights, group_mean)
        sd = np.sqrt(np.einsum("jpg,jg->jp", weights**2, group_variance))
        return parameter_frame(self.spec, design, {"mean": mean, "sd": sd})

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


def parameter_frame(spec: Model, design: Design, columns: dict[str, np.ndarray]) -> pd.DataFrame:
    """Tabulate padded (n_items, n_params) arrays as a long ``item``, ``param``, ... table."""
    item_index, param_index = np.nonzero(design.mask)
    return pd.DataFrame(
        {
            "item": [spec.item_names[j] for j in item_index],
            "param": [
                design.param_names[j][p] for j, p in zip(item_index, param_index, strict=True)
            ],
            **{name: values[item_index, param_index] for name, values in columns.items()},
        }
    )

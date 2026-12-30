"""Estimation method settings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, get_args

from flexpydcm.errors import SpecificationError
from flexpydcm.priors import BetaPrior, DirichletPrior, NormalPrior

if TYPE_CHECKING:
    from flexpydcm.result import FitResult

__all__ = ["EM", "VB"]

LogitPriorKind = Literal["beta", "normal"]


def _check_iteration_settings(tol: float, max_iter: int) -> None:
    if not tol > 0:
        raise SpecificationError(f"tol must be positive, got {tol}.")
    if max_iter < 1:
        raise SpecificationError(f"max_iter must be >= 1, got {max_iter}.")


def _check_item_prior(prior: Any) -> None:
    """Validate ``EM.item_prior``: Beta priors with shapes of at least 1."""
    if prior is None:
        return
    priors = prior.values() if isinstance(prior, Mapping) else [prior]
    for value in priors:
        if not isinstance(value, BetaPrior):
            raise SpecificationError(
                f"item_prior must be a BetaPrior or a mapping of items to BetaPrior, got {value!r}."
            )
        if value.a < 1 or value.b < 1:
            raise SpecificationError(
                "EM needs Beta prior shapes of at least 1 (a mode inside (0, 1)), got "
                f"a={value.a}, b={value.b}."
            )


@dataclass(frozen=True)
class EM:
    r"""Settings of marginal maximum likelihood estimation by the EM algorithm.

    Parameters
    ----------
    tol : float
        Convergence when the maximum absolute change of the item success probabilities and
        class proportions between successive iterations is below ``tol``.
    max_iter : int
        Maximum number of EM iterations (EM steps, with and without SQUAREM).
    m_step_newton_steps : int
        Newton steps per M-step for additive item models (ACDM, LLM, RRUM), whose M-step has
        no closed form. Each step never decreases the expected complete-data log-likelihood,
        so EM stays monotone (generalized EM).
    probability_bound : float
        Item success probabilities are kept in ``[probability_bound, 1 - probability_bound]``
        (GDINA's ``lower.p`` / ``upper.p``).
    n_starts : int
        Number of starting points. The first is the default start; the others draw the item
        success probabilities and the class proportions at random (see :func:`fit`). Every
        start runs ``screen_iter`` EM iterations, the ``n_refine`` with the highest
        log-likelihood continue to convergence, and the highest maximum is kept. Useful when
        the likelihood has several local maxima (e.g. the GDM on polytomous attributes).
    seed : int
        Seed of the random starts, so that a fit is reproducible.
    screen_iter : int
        EM iterations of every start before the best ones are selected.
    n_refine : int
        Number of starts that continue to convergence.
    track : bool
        Record the log-likelihood and the parameters after every iteration in the result's
        ``history`` (:class:`~flexpydcm.History`). The kernel holds ``max_iter + 1`` copies
        of the parameters, so keep ``max_iter`` moderate for large models. With SQUAREM the
        history has no rows for the extrapolated points; use ``squarem=False`` for every
        iteration of plain EM.
    squarem : bool, optional
        Accelerate EM by SQUAREM (Varadhan & Roland, 2008, scheme S3): after two EM steps the
        success probabilities of the items and the class proportions are extrapolated and one
        more EM step follows. When the log-likelihood (the log posterior with ``item_prior`` or
        ``class_prior``) is then below that of the first step, EM continues from the second
        step instead, so it never decreases. By default (``None``) every model that SQUAREM
        supports is accelerated and the others use plain EM: monotone items, mixture,
        multilevel and longitudinal models, and covariates. ``True`` raises an error for those
        models, ``False`` always uses plain EM.
        The convergence criterion is the same (the change of one EM step), and ``max_iter``,
        ``screen_iter`` and ``n_iter`` count EM steps in both cases. Where the likelihood has
        several local maxima, SQUAREM can stop at another one than plain EM (see ``n_starts``).
    item_prior : BetaPrior or mapping of str to BetaPrior, optional
        Beta prior on every success probability of an item (each probability that the item's
        model estimates: one per reduced attribute pattern for G-DINA, the guessing and
        non-slip probabilities for DINA and DINO), so that EM finds the posterior mode (MAP)
        instead of the maximum likelihood. One prior for all items, or a mapping from item
        names to priors (items left out get none). The M-step adds :math:`a - 1` successes and
        :math:`b - 1` failures to the expected counts of every probability, so the shapes must
        be at least 1. ``loglik`` stays the log-likelihood at the mode; the standard errors
        (``se="hessian"`` and the Hessian of ``"sandwich"``) use the log posterior. Only for
        items with a closed-form M-step (G-DINA with any link, DINA, DINO), not for fixed or
        equal parameters, MC-DINA models, covariates, multilevel or longitudinal models.
    class_prior : DirichletPrior, optional
        Symmetric Dirichlet prior on the class proportions of the saturated distribution (each
        group), for the posterior mode: the M-step adds :math:`\alpha - 1` to the expected
        count of every permitted class, so the concentration must be at least 1. With
        ``item_prior``, :math:`\alpha = 1 + L/C` and
        :math:`\mathrm{Beta}(1 + \bar p_j L / H_j,\ 1 + (1 - \bar p_j) L / H_j)` give the
        Bayes constant :math:`L` of Latent GOLD (Galindo Garre & Vermunt, 2006) on the
        :math:`C` classes and the :math:`H_j` reduced patterns of item :math:`j`.
    init : FitResult, optional
        Starting values: the estimates of an earlier EM fit of the same model (the same items,
        parameters, attributes and structural model), e.g. to start a constrained fit from an
        unconstrained one. With ``n_starts > 1`` it replaces the default first start. Not for
        covariates, multilevel or longitudinal models.
    fixed_mastery : mapping of str to float, optional
        Fix the mastery proportion of one attribute, e.g. ``{"A4": 0.4}``: the class
        proportions are estimated under :math:`\sum_{c:\,\alpha_{ck} = 1} \pi_c = p`. The
        latent M-step is then the closed form
        :math:`\pi_c = p\,\bar r_c / \sum_{c' \in S}\bar r_{c'}` for the classes
        :math:`S` that master the attribute and
        :math:`(1 - p)\,\bar r_c / \sum_{c' \notin S}\bar r_{c'}` for the others, so a fit
        for each :math:`p` gives the profile log-likelihood of the mastery proportion. The
        constraint removes one free parameter (``n_params``, AIC, BIC). Only for a single
        group with the saturated distribution and binary attributes; no standard errors (pass
        ``se=None``).
    """

    tol: float = 1e-5
    max_iter: int = 2000
    m_step_newton_steps: int = 5
    probability_bound: float = 1e-4
    n_starts: int = 1
    seed: int = 0
    screen_iter: int = 100
    n_refine: int = 3
    track: bool = False
    squarem: bool | None = None
    item_prior: BetaPrior | Mapping[str, BetaPrior] | None = None
    class_prior: DirichletPrior | None = None
    init: FitResult | None = field(default=None, compare=False)
    fixed_mastery: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        """Validate settings."""
        _check_iteration_settings(self.tol, self.max_iter)
        if self.m_step_newton_steps < 1:
            raise SpecificationError(
                f"m_step_newton_steps must be >= 1, got {self.m_step_newton_steps}."
            )
        if not 0 < self.probability_bound < 0.5:
            raise SpecificationError(
                f"probability_bound must be in (0, 0.5), got {self.probability_bound}."
            )
        for name in ("n_starts", "screen_iter", "n_refine"):
            if getattr(self, name) < 1:
                raise SpecificationError(f"{name} must be >= 1, got {getattr(self, name)}.")
        if self.squarem is not None and not isinstance(self.squarem, bool):
            raise SpecificationError(f"squarem must be a bool or None, got {self.squarem!r}.")
        _check_item_prior(self.item_prior)
        if self.class_prior is not None and (
            not isinstance(self.class_prior, DirichletPrior) or self.class_prior.concentration < 1
        ):
            raise SpecificationError(
                "class_prior must be a DirichletPrior with a concentration of at least 1 (a mode "
                f"inside the simplex), got {self.class_prior!r}."
            )
        if self.fixed_mastery is not None:
            if not isinstance(self.fixed_mastery, Mapping) or len(self.fixed_mastery) != 1:
                raise SpecificationError(
                    "fixed_mastery must map one attribute to its mastery proportion, e.g. "
                    f"{{'A1': 0.4}}; got {self.fixed_mastery!r}."
                )
            (value,) = self.fixed_mastery.values()
            if not (isinstance(value, int | float) and 0 < value < 1):
                raise SpecificationError(
                    f"The fixed mastery proportion must be in (0, 1), got {value!r}."
                )


@dataclass(frozen=True)
class VB:
    r"""Settings of mean-field variational Bayes by coordinate ascent.

    The posterior is approximated by :math:`q(Z)\,q(\theta)\,q(\pi)` with conjugate priors, so
    every update is closed form and the algorithm is deterministic (Yamaguchi & Okada, 2020).
    Supported item models: ``GDINA``, ``DINA`` and ``DINO``, and the MC-DINA model of
    :meth:`Model.mc_dina` (Yamaguchi, 2020). In a multiple-group model
    (:meth:`Model.with_groups`; not for MC-DINA) every group :math:`g` has its own factor
    :math:`q(\pi_g)`, and a shared item pools the persons of all groups. For the MC-rDINA model of
    :meth:`Model.mc_rdina` the option utilities get normal posteriors through stick-breaking and
    Pólya-Gamma augmentation (see :func:`flexpydcm._core.utility_cavi`). For a longitudinal model
    (:meth:`Model.longitudinal`) the class memberships of a person at the time points stay
    dependent in :math:`q(Z)` and the rows of the transition matrices get Dirichlet posteriors
    (Yamaguchi & Martinez, 2024). :class:`LLM` items, and with ``logit_prior="normal"`` also
    ``GDINA(link="logit")``, get normal posteriors by Pólya-Gamma augmentation (Polson, Scott &
    Windle, 2013), in a single-group model with binary attributes in which every item has the
    logit link; the result is a :class:`LogitVBFitResult`.

    Parameters
    ----------
    tol : float
        Convergence when the maximum absolute change of the posterior means of the item
        success probabilities (for normal posteriors, of the parameters) and class proportions
        is below ``tol``.
    max_iter : int
        Maximum number of iterations.
    item_prior : BetaPrior
        Prior on every item success probability.
    class_prior : DirichletPrior
        Prior on the latent class proportions (of every group of a multiple-group model, at
        the first time point of a longitudinal model).
    option_prior : DirichletPrior
        Prior on the option probabilities of every group of every item of an MC-DINA model
        (symmetric over the options); not used by other models.
    transition_prior : DirichletPrior
        Prior on every row of every transition matrix of a longitudinal model; not used by
        other models.
    track : bool
        Record the ELBO and the posterior means after every iteration in the result's
        ``history`` (:class:`~flexpydcm.History`). The kernel holds ``max_iter + 1`` copies
        of the variational parameters, so keep ``max_iter`` moderate for large models.
    intercept_prior : NormalPrior
        Prior on the baseline utility :math:`b_{jh}` of every distractor of an MC-rDINA model
        (:meth:`Model.mc_rdina`) and on the intercept of every item with
        a normal prior on the logit scale (see ``logit_prior``); not used by other models.
    discrimination_prior : NormalPrior
        Prior on the effects :math:`d_{jh}` of the key's attributes on the utilities of
        the distractors of an MC-rDINA model; not used by other models.
    effect_prior : NormalPrior
        Prior on every main effect and interaction of the items with a normal prior on the logit
        scale (see ``logit_prior``); not used by other models.
    logit_prior : {"beta", "normal"}
        Prior of the saturated items with the logit link, ``GDINA(link="logit")``. ``"beta"``
        (default) puts ``item_prior`` on the success probabilities, as for the identity link,
        whose fit it gives; the updates need no augmentation. ``"normal"`` puts
        ``intercept_prior`` and ``effect_prior`` on the parameters on the logit scale, as
        :func:`~flexpydcm.experimental.fit_gibbs` does, and reports their posterior. An
        :class:`LLM` with an item that requires several attributes always has the normal priors;
        without one it is the saturated model, and ``logit_prior`` applies.
    """

    tol: float = 1e-5
    max_iter: int = 2000
    item_prior: BetaPrior = field(default_factory=BetaPrior)
    class_prior: DirichletPrior = field(default_factory=DirichletPrior)
    option_prior: DirichletPrior = field(default_factory=DirichletPrior)
    transition_prior: DirichletPrior = field(default_factory=DirichletPrior)
    track: bool = False
    intercept_prior: NormalPrior = field(default_factory=NormalPrior)
    discrimination_prior: NormalPrior = field(default_factory=NormalPrior)
    effect_prior: NormalPrior = field(default_factory=NormalPrior)
    logit_prior: LogitPriorKind = field(default="beta", kw_only=True)

    def __post_init__(self) -> None:
        """Validate settings."""
        _check_iteration_settings(self.tol, self.max_iter)
        for name in ("intercept_prior", "discrimination_prior", "effect_prior"):
            if not isinstance(getattr(self, name), NormalPrior):
                raise SpecificationError(f"{name} must be a NormalPrior.")
        if self.logit_prior not in get_args(LogitPriorKind):
            raise SpecificationError(
                f"Unknown logit_prior {self.logit_prior!r}; use 'beta' or 'normal'."
            )
        if not isinstance(self.item_prior, BetaPrior):
            raise SpecificationError("item_prior must be a BetaPrior.")
        if not isinstance(self.class_prior, DirichletPrior):
            raise SpecificationError("class_prior must be a DirichletPrior.")
        if not isinstance(self.option_prior, DirichletPrior):
            raise SpecificationError("option_prior must be a DirichletPrior.")
        if not isinstance(self.transition_prior, DirichletPrior):
            raise SpecificationError("transition_prior must be a DirichletPrior.")

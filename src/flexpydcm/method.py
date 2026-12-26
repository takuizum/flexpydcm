"""Estimation method settings."""

from __future__ import annotations

from dataclasses import dataclass, field

from flexpydcm.errors import SpecificationError
from flexpydcm.priors import BetaPrior, DirichletPrior, NormalPrior

__all__ = ["EM", "VB"]


def _check_iteration_settings(tol: float, max_iter: int) -> None:
    if not tol > 0:
        raise SpecificationError(f"tol must be positive, got {tol}.")
    if max_iter < 1:
        raise SpecificationError(f"max_iter must be >= 1, got {max_iter}.")


@dataclass(frozen=True)
class EM:
    r"""Settings of marginal maximum likelihood estimation by the EM algorithm.

    Parameters
    ----------
    tol : float
        Convergence when the maximum absolute change of the item success probabilities and
        class proportions between successive iterations is below ``tol``.
    max_iter : int
        Maximum number of EM iterations.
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
        of the parameters, so keep ``max_iter`` moderate for large models.
    squarem : bool
        Accelerate EM by SQUAREM (Varadhan & Roland, 2008, scheme S3) with a safeguard that
        keeps the log-likelihood from decreasing. Helps where plain EM converges slowly (the
        G-DINA model on many classes). The convergence criterion is the same (the change of one
        EM step), ``max_iter``, ``screen_iter`` and ``n_iter`` count SQUAREM iterations (three or
        four EM steps each), and ``track=True`` records one row per SQUAREM iteration. Not for
        monotone items, mixture, multilevel and longitudinal models, or covariates.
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
    squarem: bool = False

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
        if not isinstance(self.squarem, bool):
            raise SpecificationError(f"squarem must be a bool, got {self.squarem!r}.")


@dataclass(frozen=True)
class VB:
    r"""Settings of mean-field variational Bayes by coordinate ascent.

    The posterior is approximated by :math:`q(Z)\,q(\theta)\,q(\pi)` with conjugate priors, so
    every update is closed form and the algorithm is deterministic (Yamaguchi & Okada, 2020).
    Supported item models: ``GDINA``, ``DINA`` and ``DINO``, and the MC-DINA model of
    :meth:`Model.mc_dina` (Yamaguchi, 2020). For the MC-rDINA model of :meth:`Model.mc_rdina`
    the option utilities get normal posteriors through stick-breaking and Pólya-Gamma
    augmentation (see :func:`flexpydcm._core.utility_cavi`). For a longitudinal model
    (:meth:`Model.longitudinal`) the class memberships of a person at the time points stay
    dependent in :math:`q(Z)` and the rows of the transition matrices get Dirichlet posteriors
    (Yamaguchi & Martinez, 2024).

    Parameters
    ----------
    tol : float
        Convergence when the maximum absolute change of the posterior means of the item
        success probabilities and class proportions is below ``tol``.
    max_iter : int
        Maximum number of iterations.
    item_prior : BetaPrior
        Prior on every item success probability.
    class_prior : DirichletPrior
        Prior on the latent class proportions (at the first time point of a longitudinal
        model).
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
        (:meth:`Model.mc_rdina`); not used by other models.
    discrimination_prior : NormalPrior
        Prior on the effects :math:`d_{jh}` of the key's attributes on the utilities of
        the distractors of an MC-rDINA model; not used by other models.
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

    def __post_init__(self) -> None:
        """Validate settings."""
        _check_iteration_settings(self.tol, self.max_iter)
        for name in ("intercept_prior", "discrimination_prior"):
            if not isinstance(getattr(self, name), NormalPrior):
                raise SpecificationError(f"{name} must be a NormalPrior.")
        if not isinstance(self.item_prior, BetaPrior):
            raise SpecificationError("item_prior must be a BetaPrior.")
        if not isinstance(self.class_prior, DirichletPrior):
            raise SpecificationError("class_prior must be a DirichletPrior.")
        if not isinstance(self.option_prior, DirichletPrior):
            raise SpecificationError("option_prior must be a DirichletPrior.")
        if not isinstance(self.transition_prior, DirichletPrior):
            raise SpecificationError("transition_prior must be a DirichletPrior.")

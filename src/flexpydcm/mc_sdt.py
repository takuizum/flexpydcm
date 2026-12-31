r"""Multiple-choice signal detection model estimated by stick-breaking variational Bayes.

The multiple-choice signal detection (MC-SDT) model of DeCarlo (2021) has no attributes: person
:math:`i` either knows the answer to item :math:`j` (:math:`S_{ij} = 1`) or does not, with a
probability :math:`\lambda_i` of their own, and the knowledge state shifts the utility of the
key. It is not a model of :class:`flexpydcm.Model`, so it has its own entry point,
:func:`fit_mc_sdt`, and result, :class:`MCSDTResult`.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpydcm import _core, _progress, _verbose
from flexpydcm._json import JSONResult
from flexpydcm._polars import frame_to_pandas
from flexpydcm._precision import check_x64
from flexpydcm._report import run_reported
from flexpydcm.errors import ConvergenceWarning, SpecificationError
from flexpydcm.method import VB
from flexpydcm.priors import BetaPrior, NormalPrior

__all__ = ["MCSDTResult", "fit_mc_sdt"]

_mc_sdt_cavi = jax.jit(_core.mc_sdt_cavi, static_argnames=("collapsed", "on_iteration"))

START_DISCRIMINATION = 1.0
"""Starting effect of knowing the answer on the key's utility; positive, so that
:math:`S_{ij} = 1` means knowing the answer."""
START_VARIANCE = 0.1
"""Starting posterior variance of the parameters."""
START_KNOWLEDGE = 0.5
"""Starting probability that a person knows the answer."""


@dataclass(frozen=True)
class _Design:
    """Branch design of the items (see :func:`_design`)."""

    items: tuple[str, ...]
    options: tuple[tuple[int, ...], ...]
    branch_design: np.ndarray  # (J, T, 2, P)
    offsets: np.ndarray  # (J, T)
    labels: tuple[tuple[tuple[str, int | None], ...], ...]
    kinds: np.ndarray  # (J, P): 0 intercept, 1 discrimination, -1 padding


def _design(items: tuple[str, ...], options: tuple[tuple[int, ...], ...]) -> _Design:
    r"""Compile the branch logits :math:`\psi_{jt}(s) = c_{jt} + x_{jts}^\top\theta_j`.

    The options are in stick-breaking order, the key first. The utilities relative to the key
    are :math:`u_{jh}(s) = b_{jh} - d_j s` for the distractors and 0 for the key; branch
    :math:`t` compares :math:`o_{jt}` with :math:`o_{j,t+1}`.
    """
    n_options = [len(codes) for codes in options]
    n_branches, n_params = max(n_options) - 1, max(n_options)
    branch_design = np.zeros((len(items), n_branches, 2, n_params))
    offsets = np.zeros((len(items), n_branches))
    kinds = np.full((len(items), n_params), -1)
    labels = []
    for j, codes in enumerate(options):
        h_count = len(codes)
        utilities = np.zeros((h_count, 2, h_count))  # option, state, parameter
        for h in range(1, h_count):
            utilities[h, :, h - 1] = 1.0  # b_h
            utilities[h, 1, h_count - 1] = -1.0  # -d s
        for t in range(h_count - 1):
            branch_design[j, t, :, :h_count] = utilities[t] - utilities[t + 1]
            offsets[j, t] = -np.log(h_count - 1 - t)
        kinds[j, : h_count - 1] = 0
        kinds[j, h_count - 1] = 1
        labels.append((*(("intercept", code) for code in codes[1:]), ("discrimination", None)))
    return _Design(items, options, branch_design, offsets, tuple(labels), kinds)


def _check_options(
    data: pd.DataFrame, keys: Any, options: Any
) -> tuple[tuple[str, ...], tuple[tuple[int, ...], ...]]:
    """Validate ``keys`` and ``options``; return the items and their options, key first."""
    if not isinstance(keys, Mapping | pd.Series):
        raise SpecificationError(
            f"keys must map every item to the code of its key, got {type(keys).__name__}."
        )
    keys = dict(keys)
    items = tuple(data.columns)
    if set(keys) != set(items):
        missing = sorted(map(str, set(items) - set(keys)))
        extra = sorted(map(str, set(keys) - set(items)))
        raise SpecificationError(
            f"keys must name exactly the items of the data; missing {missing}, unknown {extra}."
        )
    if options is not None and not isinstance(options, Mapping):
        raise SpecificationError(
            f"options must map items to their option codes, got {type(options).__name__}."
        )
    ordered = []
    for item in items:
        key = keys[item]
        if options is not None and item in options:
            listed = options[item]
            if not isinstance(listed, Iterable):
                raise SpecificationError(f"options of item {item!r} must be a list of codes.")
            codes = [_code(item, code) for code in listed]
        else:
            values = data[item].dropna().unique()
            codes = sorted({_code(item, value) for value in values} | {_code(item, key)})
        if len(set(codes)) != len(codes) or len(codes) < 2:
            raise SpecificationError(f"Item {item!r} needs at least two options, each listed once.")
        if _code(item, key) not in codes:
            raise SpecificationError(f"The key {key!r} of item {item!r} is not one of its options.")
        key_code = _code(item, key)
        ordered.append((key_code, *sorted(code for code in codes if code != key_code)))
    if options is not None:
        unknown = sorted(map(str, set(options) - set(items)))
        if unknown:
            raise SpecificationError(f"options names items that are not in the data: {unknown}.")
    return items, tuple(ordered)


def _code(item: str, value: Any) -> int:
    """Return an option code as an int, or raise."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = np.nan
    if not np.isfinite(number) or number != round(number):
        raise SpecificationError(
            f"Item {item!r} has the option code {value!r}; option codes must be integers."
        )
    return int(number)


def _responses(data: pd.DataFrame, design: _Design) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``reached``, ``chosen`` (N, J, T) and ``observed`` (N, J)."""
    n_persons, n_branches = len(data), design.offsets.shape[1]
    reached = np.zeros((n_persons, len(design.items), n_branches))
    chosen = np.zeros_like(reached)
    observed = data.notna().to_numpy()
    for j, (item, codes) in enumerate(zip(design.items, design.options, strict=True)):
        column = data[item]
        position = np.full(n_persons, -1)
        for h, code in enumerate(codes):
            position[(column == code).to_numpy()] = h
        bad = observed[:, j] & (position < 0)
        if bad.any():
            value = column[bad].iloc[0]
            raise SpecificationError(
                f"Every response to item {item!r} must be one of its options {sorted(codes)} "
                f"or missing; got {value!r}."
            )
        for t in range(len(codes) - 1):
            reached[:, j, t] = observed[:, j] & (position >= t)
            chosen[:, j, t] = position == t
    return reached, chosen, observed


def _prepare(
    data: Any, keys: Any, options: Any
) -> tuple[pd.Index, _Design, np.ndarray, np.ndarray, np.ndarray]:
    """Validate the arguments; return the person index, the design and :func:`_responses`."""
    data = frame_to_pandas(data)
    if not isinstance(data, pd.DataFrame):
        raise SpecificationError(f"data must be a DataFrame, got {type(data).__name__}.")
    if len(data) == 0 or data.shape[1] == 0:
        raise SpecificationError("data must have at least one person and one item.")
    if len(set(data.columns)) != data.shape[1]:
        raise SpecificationError("The item names (columns of data) must be unique.")
    design = _design(*_check_options(data, keys, options))
    return data.index, design, *_responses(data, design)


def fit_mc_sdt(
    data: pd.DataFrame,
    *,
    keys: Mapping[Any, int] | pd.Series,
    options: Mapping[Any, Iterable[int]] | None = None,
    method: VB | None = None,
    ability_prior: BetaPrior | None = None,
    inference: Literal["collapsed", "mean_field"] = "collapsed",
    progress: bool = False,
) -> MCSDTResult:
    r"""Estimate the multiple-choice signal detection model by variational Bayes.

    Person :math:`i` knows the answer to item :math:`j` (:math:`S_{ij} = 1`) with probability
    :math:`\lambda_i`, and chooses option :math:`h` with the utilities, relative to the key
    :math:`h^\star_j`,

    .. math::

        u_{jh}(S) = b_{jh} - d_j S, \qquad u_{jh^\star} \equiv 0,

    so that knowing the answer raises the key's utility by :math:`d_j` relative to every
    distractor (DeCarlo, 2021). The options are chosen by stick-breaking with the key first
    and the distractors in ascending order of their codes, on the differences of the
    utilities of consecutive options:

    .. math::

        \psi_{jt}(S) = u_{j o_{jt}}(S) - u_{j o_{j,t+1}}(S) + c_t, \qquad
        c_t = -\log(H_j - t),

        P(y_{ij} = o_{js} \mid S) = \sigma(\psi_{js}) \prod_{t < s}
        \bigl(1 - \sigma(\psi_{jt})\bigr), \qquad \sigma(\psi_{jH_j}) \equiv 1.

    With the key first, knowing the answer enters only the first branch,
    :math:`\psi_{j1}(S) = c_1 - b_{j o_{j2}} + d_j S`, and the distractors' ratios do not
    depend on it, so this is DeCarlo's softmax model in other coordinates: :math:`d_j` is
    his, and the intercepts are another parameterization of his, both being fixed by the
    option probabilities when :math:`S = 0` (his are
    :math:`\log P(h \mid S = 0) / P(h^\star \mid S = 0)`; see :attr:`MCSDTResult.option_probs`).
    The stick-breaking form makes the posterior of :math:`\theta_j = (b_j, d_j)` normal under
    Pólya-Gamma augmentation. The priors are :math:`b_{jh} \sim` ``method.intercept_prior``,
    :math:`d_j \sim` ``method.discrimination_prior`` and
    :math:`\lambda_i \sim \mathrm{Beta}(a_0, b_0)`. The posterior
    :math:`\prod_j q(\theta_j)\prod_{ij} q(S_{ij})` is found with closed-form updates
    (:func:`flexpydcm._core.mc_sdt_cavi`), either with :math:`\lambda_i` integrated out
    (``inference="collapsed"``, the default: the prior of :math:`S_{ij}` is the leave-one-out
    Pólya urn of the person's other knowledge states) or with a factor
    :math:`q(\lambda_i)` (``"mean_field"``: coordinate ascent of the bound, which never
    decreases). The mean-field factorization of :math:`\lambda_i` and :math:`S_{ij}`
    overstates :math:`d_j`, markedly so with few items per person; the collapsed updates
    reduce this bias but do not remove it, and are not the ascent of one bound. On simulated
    data (1500 persons, items of 4 options, true :math:`d_j` between 1.5 and 3) the mean bias
    of :math:`d_j` is 1.1 with 8 items, 0.7 with 30 and 0.5 with 60 for ``"collapsed"``, and
    3.7, 1.6 and 1.0 for ``"mean_field"``, so read :math:`d_j` with care when there are few
    items. Both tend to understate the posterior standard deviations.

    Parameters
    ----------
    data : DataFrame, shape (n_persons, n_items)
        The option codes (integers) chosen by every person; NaN is missing (MAR).
    keys : mapping or Series
        The code of the key of every item (every column of ``data``).
    options : mapping, optional
        The option codes of some or all items. Default: the codes observed in ``data`` and
        the key; give the options when some are never chosen.
    method : VB, optional
        Settings and the normal priors ``intercept_prior`` and ``discrimination_prior``;
        default ``VB()``.
    ability_prior : BetaPrior, optional
        Prior of :math:`\lambda_i`; default ``BetaPrior(1, 1)``.
    inference : {"collapsed", "mean_field"}
        Integrate :math:`\lambda_i` out, or approximate its posterior by a Beta factor.
    progress : bool, default False
        Show the iterations on a status line.

    Returns
    -------
    MCSDTResult

    Warns
    -----
    ConvergenceWarning
        When the iterations stop at ``method.max_iter``.

    References
    ----------
    DeCarlo, L. T. (2021). A signal detection model for multiple-choice exams. *Applied
    Psychological Measurement*, 45(6), 423-440.

    Itamiya, T. (2026). Stick-breaking Pólya-Gamma Bayesian inference for multiple-choice SDT.
    Talk at the International Meeting of the Psychometric Society (IMPS 2026).

    Asuncion, A., Welling, M., Smyth, P., & Teh, Y. W. (2009). On smoothing and inference for
    topic models. *Proceedings of the 25th Conference on Uncertainty in Artificial
    Intelligence*, 27-34.

    Linderman, S. W., Johnson, M. J., & Adams, R. P. (2015). Dependent multinomial models
    made easy: Stick-breaking with the Pólya-gamma augmentation. *Advances in Neural
    Information Processing Systems*, 28.

    Teh, Y. W., Newman, D., & Welling, M. (2006). A collapsed variational Bayesian inference
    algorithm for latent Dirichlet allocation. *Advances in Neural Information Processing
    Systems*, 19.
    """
    check_x64()
    _progress.check_progress(progress)
    method = VB() if method is None else method
    if not isinstance(method, VB):
        raise SpecificationError("The MC-SDT model is estimated by VB only; use method=VB().")
    if method.track:
        raise SpecificationError("VB(track=True) does not support the MC-SDT model yet.")
    if inference not in ("collapsed", "mean_field"):
        raise SpecificationError(
            f"Unknown inference={inference!r}; use 'collapsed' or 'mean_field'."
        )
    ability_prior = BetaPrior() if ability_prior is None else ability_prior
    if not isinstance(ability_prior, BetaPrior):
        raise SpecificationError(
            f"ability_prior must be a BetaPrior, got {type(ability_prior).__name__}."
        )
    for name in ("intercept_prior", "discrimination_prior"):
        if not isinstance(getattr(method, name), NormalPrior):
            raise SpecificationError(f"method.{name} must be a NormalPrior.")
    index, design, reached, chosen, observed = _prepare(data, keys, options)
    n_persons, items = len(index), design.items

    kinds = design.kinds
    intercept, discrimination = method.intercept_prior, method.discrimination_prior
    prior_mean = np.select([kinds == 0, kinds == 1], [intercept.mean, discrimination.mean], 0.0)
    prior_sd = np.select([kinds == 0, kinds == 1], [intercept.sd, discrimination.sd], 1.0)
    prior_precision = 1 / prior_sd**2
    mean0 = np.where(kinds == 1, START_DISCRIMINATION, 0.0)
    cov0 = np.stack([np.diag(v) for v in np.where(kinds >= 0, START_VARIANCE, prior_sd**2)])
    if _verbose.enabled(_verbose.INFO):
        _verbose.info(
            f"fit_mc_sdt: {n_persons} persons, {len(items)} items, VB (MC-SDT, {inference})"
        )
    out = run_reported(
        "VB",
        lambda on_iteration: _mc_sdt_cavi(
            jnp.asarray(design.branch_design),
            jnp.asarray(design.offsets),
            jnp.asarray(reached),
            jnp.asarray(chosen),
            jnp.asarray(observed),
            jnp.asarray(mean0),
            jnp.asarray(cov0),
            jnp.full(observed.shape, START_KNOWLEDGE),
            prior_mean=jnp.asarray(prior_mean),
            prior_precision=jnp.asarray(prior_precision),
            prior_a=float(ability_prior.a),
            prior_b=float(ability_prior.b),
            tol=method.tol,
            max_iter=method.max_iter,
            collapsed=inference == "collapsed",
            on_iteration=on_iteration,
        ),
        objective="ELBO",
        value_of=lambda out: out.elbo,
        max_iter=method.max_iter,
        tol=method.tol,
        progress=progress,
    )
    result = MCSDTResult(
        mean=np.asarray(out.mean),
        cov=np.asarray(out.cov),
        knowledge_probs=np.where(observed, np.asarray(out.knowledge), np.nan),
        ability_a=np.asarray(out.ability_a),
        ability_b=np.asarray(out.ability_b),
        elbo=float(out.elbo),
        n_iter=int(out.n_iter),
        converged=bool(out.converged),
        inference=inference,
        person_index=index,
        _design=design,
    )
    if not result.converged:
        warnings.warn(
            f"VB did not converge in {method.max_iter} iterations (tol={method.tol}).",
            ConvergenceWarning,
            stacklevel=2,
        )
    return result


@dataclass(frozen=True, eq=False, repr=False)
class MCSDTResult(JSONResult):
    r"""Result of :func:`fit_mc_sdt`.

    The posterior of every item's parameters is normal, that of every person's
    :math:`\lambda_i` Beta, and that of every knowledge state Bernoulli.
    """

    mean: np.ndarray
    """Posterior means of the parameters of every item, shape (n_items, P), zero-padded in
    the order of :attr:`parameters`."""
    cov: np.ndarray
    """Posterior covariances of the parameters of every item, shape (n_items, P, P)."""
    knowledge_probs: np.ndarray
    r""":math:`q(S_{ij} = 1)`, shape (n_persons, n_items); NaN for missing responses."""
    ability_a: np.ndarray
    r"""First parameter of the Beta posterior of every :math:`\lambda_i`."""
    ability_b: np.ndarray
    r"""Second parameter of the Beta posterior of every :math:`\lambda_i`."""
    elbo: float
    """Evidence lower bound, a lower bound of the log marginal likelihood."""
    n_iter: int
    converged: bool
    inference: str
    """``"collapsed"`` or ``"mean_field"`` (see :func:`fit_mc_sdt`)."""
    person_index: pd.Index
    _design: _Design = field(kw_only=True)

    @property
    def items(self) -> tuple[str, ...]:
        """Item names."""
        return self._design.items

    @property
    def options(self) -> tuple[tuple[int, ...], ...]:
        """Option codes of every item in stick-breaking order (the key first)."""
        return self._design.options

    @property
    def parameters(self) -> pd.DataFrame:
        r"""Posterior of the item parameters.

        Columns ``item``, ``param`` (``"intercept"`` :math:`b_{jh}` and ``"discrimination"``
        :math:`d_j`), ``option`` (the distractor's code; missing for :math:`d_j`), ``mean``
        and ``sd``. :math:`d_j > 0` means that persons who know the answer choose the key
        more often.
        """
        rows = []
        for j, (item, labels) in enumerate(zip(self.items, self._design.labels, strict=True)):
            for p, (param, option) in enumerate(labels):
                rows.append((item, param, option, self.mean[j, p], np.sqrt(self.cov[j, p, p])))
        frame = pd.DataFrame(rows, columns=["item", "param", "option", "mean", "sd"])
        frame["option"] = frame["option"].astype("Int64")
        return frame

    @property
    def option_probs(self) -> pd.DataFrame:
        r"""Option probabilities at the posterior means of the parameters.

        Index (item, option) with the options in stick-breaking order; columns ``0`` and
        ``1``: :math:`P(y_{ij} = h \mid S_{ij} = s)`.
        """
        mu, _ = _core.mc_sdt_branch_moments(
            jnp.asarray(self.mean),
            jnp.asarray(self.cov),
            jnp.asarray(self._design.branch_design),
            jnp.asarray(self._design.offsets),
        )
        stop = 1 / (1 + np.exp(-np.asarray(mu)))  # (J, T, 2)
        blocks, index = [], []
        for j, (item, codes) in enumerate(zip(self.items, self.options, strict=True)):
            n_branches = len(codes) - 1
            branch = stop[j, :n_branches]
            reach = np.vstack([np.ones((1, 2)), np.cumprod(1 - branch, axis=0)])
            blocks.append(reach * np.vstack([branch, np.ones((1, 2))]))
            index += [(item, code) for code in codes]
        return pd.DataFrame(
            np.vstack(blocks),
            index=pd.MultiIndex.from_tuples(index, names=["item", "option"]),
            columns=pd.Index([0, 1], name="knowledge"),
        )

    @property
    def abilities(self) -> pd.DataFrame:
        r"""Posterior of every person's :math:`\lambda_i`: ``mean``, ``sd``, ``a`` and ``b``."""
        a, b = self.ability_a, self.ability_b
        total = a + b
        return pd.DataFrame(
            {
                "mean": a / total,
                "sd": np.sqrt(a * b / (total**2 * (total + 1))),
                "a": a,
                "b": b,
            },
            index=self.person_index,
        )

    @property
    def knowledge(self) -> pd.DataFrame:
        r""":math:`q(S_{ij} = 1)` with the persons as rows and the items as columns."""
        return pd.DataFrame(self.knowledge_probs, index=self.person_index, columns=self.items)

    def __repr__(self) -> str:
        """Summarize the fit."""
        status = "converged" if self.converged else "not converged"
        return (
            f"MC-SDT model, variational Bayes ({self.inference}, stick-breaking, key first)\n"
            f"  persons: {len(self.person_index)}, items: {len(self.items)}\n"
            f"  ELBO: {self.elbo:.4f}, iterations: {self.n_iter} ({status})"
        )

r"""The MC-rDINA model with option utilities: variational Bayes and its result.

The options of an item are taken in stick-breaking order and every branch is a binary
logistic regression on the item's parameters (see :meth:`flexpydcm.Model.mc_rdina`). The
kernel is :func:`flexpydcm._core.utility_cavi`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import stats

from flexpydcm import _core, _verbose
from flexpydcm._data import prepare_responses
from flexpydcm._design import Design, compile_design
from flexpydcm._problem import build_problem
from flexpydcm._report import run_reported
from flexpydcm.errors import SpecificationError
from flexpydcm.items import OptionUtilities
from flexpydcm.latent import Saturated
from flexpydcm.method import VB
from flexpydcm.model import Model
from flexpydcm.result import _BaseResult

__all__ = ["UtilityVBFitResult"]

_utility_cavi = jax.jit(_core.utility_cavi, static_argnames=("on_iteration",))

START_DISCRIMINATION = -2.0
"""Starting effect of the key's attributes on every distractor's utility (masters prefer the
key), which breaks the symmetry between the classes."""
START_CODED = 1.0
"""Starting effect of a coded distractor's attributes on its utility."""
START_VARIANCE = 0.1
"""Starting posterior variance of the parameters."""


@dataclass(frozen=True)
class UtilityDesign:
    r"""Branch design of an MC-rDINA model (see :func:`utility_design`).

    Parameters
    ----------
    branch_design : ndarray, shape (J, G, P)
        :math:`x_{jg}` of every design row (branch) and group, zero-padded.
    offsets : ndarray, shape (J,)
        Centring offsets :math:`c_t = -\log(H - t)` of the branches.
    row_item : ndarray of int, shape (J,)
        Item of every design row, in :attr:`Model.response_items` order.
    labels : tuple of tuple of (str, tuple of int)
        (parameter, distractor codes) of every parameter of every item; a parameter shared by
        several distractors lists them all.
    kinds : ndarray of int, shape (n_items, P)
        0 for an intercept, 1 for an attribute effect, -1 for padding.
    """

    branch_design: np.ndarray
    offsets: np.ndarray
    row_item: np.ndarray
    labels: tuple[tuple[tuple[str, tuple[int, ...]], ...], ...]
    kinds: np.ndarray


def _item_parameters(
    model: OptionUtilities, codes: tuple[int, ...]
) -> tuple[np.ndarray, list[tuple[str, tuple[int, ...]]], list[int]]:
    r"""Return the utilities' design of an item, shape (H, G, P), its labels and kinds.

    Row ``h`` (option position in stick-breaking order) and group ``g`` hold the
    coefficients of :math:`u_{jh}(g)` in the item's free parameters :math:`\phi_j`: the
    intercepts :math:`b_{jh}`, then one effect of the key's indicator per group of
    distractors that share it (:math:`d_{jh} = d_{jh'}` within a group), then the effects
    :math:`d'_{jh}` of the coded distractors' indicators. Sharing a parameter adds the
    columns of :math:`\theta_j` it stands for (:math:`A_j^\top` applied to the design). The
    key's row is zero. A label is (parameter, distractor codes).
    """
    n_options = len(codes)
    distractors = [h for h in range(n_options) if h != model.key]
    groups = model.discrimination_groups
    labels: list[tuple[str, tuple[int, ...]]] = [("intercept", (codes[h],)) for h in distractors]
    labels += [("discrimination", tuple(codes[h] for h in group)) for group in groups]
    labels += [("coded", (codes[h],)) for h in model.coded]
    kinds = [0] * len(distractors) + [1] * (len(labels) - len(distractors))
    features = np.asarray(model.features, dtype=float)  # (G, 1 + n_coded)
    utilities = np.zeros((n_options, len(features), len(labels)))
    n_b = len(distractors)
    for p, h in enumerate(distractors):
        utilities[h, :, p] = 1.0
    for g, group in enumerate(groups):
        for h in group:
            utilities[h, :, n_b + g] = features[:, 0]
    first_coded = n_b + len(groups)
    for c, h in enumerate(model.coded):
        utilities[h, :, first_coded + c] = features[:, 1 + c]
    return utilities, labels, kinds


def utility_design(spec: Model, design: Design) -> UtilityDesign:
    r"""Compile the branch logits :math:`\psi_{jg} = c_j + x_{jg}^\top\theta` of a model.

    Branch :math:`t` of an item compares option :math:`o_t` with :math:`o_{t+1}`:
    :math:`x_{tg} = e_{o_t}(g) - e_{o_{t+1}}(g)` with the utilities' coefficients
    :math:`e_h(g)` (see :meth:`flexpydcm.Model.mc_rdina`).
    """
    n_rows = design.mask.shape[0]
    n_groups = design.H.shape[2]
    per_item = []
    for j in range(spec.n_items):
        rows = np.flatnonzero(design.item_source == j)
        rows = rows[np.argsort(design.item_step[rows])]
        model = spec.items[rows[0]][1]
        if not isinstance(model, OptionUtilities):
            raise SpecificationError("utility_design() needs an MC-rDINA model.")
        per_item.append((rows, *_item_parameters(model, spec.options[j])))
    n_params = max(len(labels) for _, _, labels, _ in per_item)
    branch_design = np.zeros((n_rows, n_groups, n_params))
    offsets = np.zeros(n_rows)
    row_item = np.zeros(n_rows, dtype=int)
    kinds = np.full((spec.n_items, n_params), -1)
    for j, (rows, utilities, _, item_kinds) in enumerate(per_item):
        n_options = utilities.shape[0]
        for t, row in enumerate(rows):
            difference = utilities[t] - utilities[t + 1]  # (G, P_j)
            branch_design[row, : difference.shape[0], : difference.shape[1]] = difference
            offsets[row] = -np.log(n_options - 1 - t)
            row_item[row] = j
        kinds[j, : len(item_kinds)] = item_kinds
    return UtilityDesign(
        branch_design=branch_design,
        offsets=offsets,
        row_item=row_item,
        labels=tuple(tuple(item_labels) for _, _, item_labels, _ in per_item),
        kinds=kinds,
    )


def _priors(utilities: UtilityDesign, method: VB) -> tuple[np.ndarray, np.ndarray]:
    """Prior means and precisions of the parameters, each (n_items, P); padding is N(0, 1)."""
    kinds = utilities.kinds
    intercept, discrimination = method.intercept_prior, method.discrimination_prior
    mean = np.select([kinds == 0, kinds == 1], [intercept.mean, discrimination.mean], 0.0)
    sd = np.select([kinds == 0, kinds == 1], [intercept.sd, discrimination.sd], 1.0)
    return mean, 1 / sd**2


def _start(utilities: UtilityDesign, prior_precision: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the starting posterior means and covariances of the parameters."""
    mean = np.zeros(utilities.kinds.shape)
    for j, labels in enumerate(utilities.labels):
        for p, (kind, _) in enumerate(labels):
            if kind == "discrimination":
                mean[j, p] = START_DISCRIMINATION
            elif kind == "coded":
                mean[j, p] = START_CODED
    variance = np.where(utilities.kinds >= 0, START_VARIANCE, 1 / prior_precision)
    return mean, np.stack([np.diag(v) for v in variance])


def fit_mc_rdina(
    spec: Model,
    data: Any,
    *,
    method: VB,
    item_names: Any = None,
    progress: bool = False,
) -> UtilityVBFitResult:
    """Estimate an MC-rDINA model by variational Bayes (see :func:`flexpydcm.fit`)."""
    if spec.groups is not None:
        raise SpecificationError("The MC-rDINA model does not support multiple groups yet.")
    if not isinstance(spec.latent, Saturated):
        raise SpecificationError(
            f"VB supports the Saturated latent distribution only, got {type(spec.latent).__name__}."
        )
    responses, observed, _ = prepare_responses(spec, data, item_names=item_names)
    design = compile_design(spec)
    if not design.class_mask.any():
        raise SpecificationError("The attribute hierarchy permits no attribute pattern.")
    problem = build_problem(design, responses, observed)
    utilities = utility_design(spec, design)
    prior_mean, prior_precision = _priors(utilities, method)
    mean0, cov0 = _start(utilities, prior_precision)
    class_mask = design.class_mask
    n_persons = responses.shape[0]
    prior_dirichlet = np.where(class_mask, float(method.class_prior.concentration), 0.0)
    if _verbose.enabled(_verbose.INFO):
        _verbose.info(
            f"fit: {n_persons} persons, {spec.n_items} items, {spec.n_attributes} attributes, "
            f"{int(class_mask.sum())} classes, VB (MC-rDINA)"
        )
    arrays = (
        jnp.asarray(utilities.branch_design),
        jnp.asarray(utilities.offsets),
        jnp.asarray(utilities.row_item),
    )
    out = run_reported(
        "VB",
        lambda on_iteration: _utility_cavi(
            problem.X,
            problem.W,
            problem.H,
            problem.class_mask,
            *arrays,
            jnp.asarray(mean0),
            jnp.asarray(cov0),
            jnp.asarray(prior_dirichlet + class_mask * n_persons / class_mask.sum()),
            prior_mean=jnp.asarray(prior_mean),
            prior_precision=jnp.asarray(prior_precision),
            prior_dirichlet=jnp.asarray(prior_dirichlet),
            tol=method.tol,
            max_iter=method.max_iter,
            on_iteration=on_iteration,
        ),
        objective="ELBO",
        value_of=lambda out: out.elbo,
        max_iter=method.max_iter,
        tol=method.tol,
        progress=progress,
    )
    mean, cov, dirichlet = (np.asarray(out.mean), np.asarray(out.cov), np.asarray(out.dirichlet))
    expected_logs = _core.utility_expected_logs(
        out.mean, out.cov, out.dirichlet, *arrays, problem.H, problem.class_mask
    )
    mu, _ = _core.utility_moments(out.mean, out.cov, *arrays)
    continue_probs = np.einsum("jg,jlg->jl", 1 / (1 + np.exp(np.asarray(mu))), design.H)
    return UtilityVBFitResult(
        spec=spec,
        item_class_probs=continue_probs,
        class_probs=dirichlet / dirichlet.sum(),
        posterior=np.asarray(out.posterior),
        n_persons=n_persons,
        n_iter=int(out.n_iter),
        converged=bool(out.converged),
        elbo=float(out.elbo),
        mean=mean,
        cov=cov,
        dirichlet=dirichlet,
        _design=design,
        _expected_logs=tuple(np.asarray(values) for values in expected_logs),  # type: ignore[arg-type]
        _utilities=utilities,
    )


@dataclass(frozen=True, eq=False, repr=False)
class UtilityVBFitResult(_BaseResult):
    r"""Result of variational Bayes for the MC-rDINA model (:meth:`Model.mc_rdina`).

    The posterior of every item's parameters is normal, that of the class proportions
    Dirichlet. ``item_class_probs`` holds the probabilities of the steps
    :math:`1\{X \ge t\}` of the branches (not choosing option :math:`o_t`) at the posterior
    means of the parameters, so that :attr:`category_probs` gives the option probabilities
    there; scoring (:meth:`score`) uses the variational bounds of the expected log
    probabilities, as the class update of the fit does.
    """

    elbo: float
    """Evidence lower bound, a lower bound of the log marginal likelihood."""
    mean: np.ndarray
    """Posterior means of the parameters of every item, shape (n_items, P), zero-padded in
    the order of :attr:`parameters`."""
    cov: np.ndarray
    """Posterior covariances of the parameters of every item, shape (n_items, P, P)."""
    dirichlet: np.ndarray
    """Parameters of the Dirichlet posterior of the class proportions, shape (n_classes,)."""
    _utilities: UtilityDesign = field(kw_only=True)

    @property
    def parameters(self) -> pd.DataFrame:
        r"""Posterior of the item parameters.

        Columns ``item``, ``param`` (``"intercept"`` :math:`b_{jh}`, ``"discrimination"``
        :math:`d_{jh}` and ``"coded"`` :math:`d'_{jh}`), ``option`` (the distractor's code,
        or the codes separated by commas for a discrimination that distractors share, e.g.
        ``"2,3"``), ``mean`` and ``sd``. The utilities
        are relative to the key, so that :math:`d_{jh} < 0` means that masters of the key's
        attributes prefer the key to distractor :math:`h` more than non-masters do.
        """
        rows = []
        for j, (item, labels) in enumerate(
            zip(self.spec.response_items, self._utilities.labels, strict=True)
        ):
            for p, (param, options) in enumerate(labels):
                option = ",".join(map(str, options))
                rows.append((item, param, option, self.mean[j, p], np.sqrt(self.cov[j, p, p])))
        return pd.DataFrame(rows, columns=["item", "param", "option", "mean", "sd"])

    @property
    def monotonicity(self) -> pd.DataFrame:
        r"""Whether masters of the key's attributes choose the key more often than non-masters.

        Columns ``item``, ``key`` (its code), ``masters`` (probability of the key for the
        masters, :math:`\xi_j = 1`), ``non_masters`` (the highest probability of the key over
        the groups of non-masters), both at the posterior means of the parameters, and
        ``monotone`` (``masters >= non_masters``). With the key first in stick-breaking order
        the key is chosen with probability :math:`\sigma(\psi_{j1})`, and ``probability``
        is the smallest posterior probability, over the groups of non-masters, that
        :math:`\psi_{j1}` is at least as high for the masters (normal, so closed form);
        otherwise it is missing.
        """
        design = self._design
        probs = self.category_probs
        utilities = self._utilities
        rows = []
        for j, item in enumerate(self.spec.response_items):
            item_rows = np.flatnonzero(design.item_source == j)
            item_rows = item_rows[np.argsort(design.item_step[item_rows])]
            model = self.spec.items[item_rows[0]][1]
            assert isinstance(model, OptionUtilities)
            key_code = self.spec.options[j][model.key]
            masters = [g for g, features in enumerate(model.features) if features[0] == 1]
            others = [g for g, features in enumerate(model.features) if features[0] == 0]
            class_group = design.H[item_rows[0]].argmax(axis=1)
            key_probs = np.asarray(probs.loc[(item, key_code)], dtype=float)
            group_prob = {
                g: key_probs[np.flatnonzero((class_group == g) & design.class_mask)[0]]
                for g in range(len(model.features))
                if ((class_group == g) & design.class_mask).any()
            }
            master_prob = min(group_prob[g] for g in masters if g in group_prob)
            other_probs = [group_prob[g] for g in others if g in group_prob]
            non_master = max(other_probs) if other_probs else np.nan
            probability = np.nan
            if model.key == 0 and other_probs:
                x = utilities.branch_design[item_rows[0]]  # (G, P)
                V = self.cov[j]
                z = [
                    (x[masters[0]] - x[g])
                    @ self.mean[j]
                    / np.sqrt(max((x[masters[0]] - x[g]) @ V @ (x[masters[0]] - x[g]), 1e-300))
                    for g in others
                    if g in group_prob
                ]
                probability = float(stats.norm.cdf(min(z)))
            rows.append(
                (item, key_code, master_prob, non_master, master_prob >= non_master, probability)
            )
        return pd.DataFrame(
            rows,
            columns=["item", "key", "masters", "non_masters", "monotone", "probability"],
        )

    @property
    def classes(self) -> pd.DataFrame:
        """Posterior of the class proportions: ``pattern``, ``proportion`` (mean) and ``sd``."""
        mean, total = self.class_probs, self.dirichlet.sum()
        return super().classes.assign(sd=np.sqrt(mean * (1 - mean) / (total + 1)))

    def summary(self) -> str:
        """Return a short text summary of the fit."""
        return "\n".join(
            [
                *self._header("MC-rDINA model, variational Bayes"),
                f"  ELBO: {self.elbo:.4f}",
                self._prevalence_line(),
            ]
        )

    def __repr__(self) -> str:
        """Return the summary."""
        return self.summary()

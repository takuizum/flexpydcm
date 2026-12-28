r"""Gibbs sampling of the Q-matrix of the DINA and DINO models (experimental).

.. warning::
   Experimental: the API may change without a deprecation period. Calling
   :func:`estimate_q_matrix_gibbs` emits :class:`~flexpydcm.experimental.ExperimentalWarning`.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from flexpydcm._design import attribute_patterns, pattern_labels
from flexpydcm._precision import check_x64
from flexpydcm._progress import check_progress
from flexpydcm._report import stage
from flexpydcm.errors import SpecificationError
from flexpydcm.experimental import _arviz, _gibbs_q
from flexpydcm.experimental._warnings import ExperimentalWarning
from flexpydcm.experimental.gibbs import check_count, summarize, warn_high_rhat
from flexpydcm.items import DINA, DINO
from flexpydcm.priors import BetaPrior, DirichletPrior
from flexpydcm.q_estimation import align_q_matrix, check_initial_q, prepare_exploratory

__all__ = ["QConstraint", "QMatrixGibbsResult", "estimate_q_matrix_gibbs"]

QConstraint = Literal["strict", "two_identities"]
_N_IDENTITIES: dict[str, int] = {"strict": 1, "two_identities": 2}
_MAX_ENUMERATED_ROWS = 10
"""Largest number of rows whose possible columns are listed to draw a starting value."""


@dataclass(frozen=True, eq=False)
class QMatrixGibbsResult:
    """Posterior draws of :func:`estimate_q_matrix_gibbs`.

    The order of the attributes is arbitrary. Every draw has its attributes in the order that
    agrees best with ``q_matrix``.
    """

    q_matrix: pd.DataFrame
    """Posterior mode: the Q-matrix drawn most often, whatever the order of its columns. The
    columns are in descending order, read as binary numbers with the first item leading."""
    q_matrix_prob: float
    """Share of the draws with this Q-matrix, an estimate of its posterior probability."""
    q_probs: pd.DataFrame
    """Posterior probability that the item requires the attribute, with items as rows."""
    attribute_probs: pd.DataFrame
    """Posterior probability that the person has the attribute, averaged over the draws."""
    draws: dict[str, np.ndarray]
    """Kept draws, shape (n_chains, n_draws, ...): ``q_matrix`` (n_items, n_attributes),
    ``guessing`` and ``slip`` (n_items) and ``class_probs`` (n_classes), the classes in the order
    000, 001, 010, ..."""
    loglik: np.ndarray
    """Marginal log-likelihood (classes summed out) at every draw, shape (n_chains, n_draws)."""
    item_model: DINA | DINO
    constraint: QConstraint
    guessing_prior: BetaPrior
    slip_prior: BetaPrior
    class_prior: DirichletPrior
    settings: dict[str, int]
    """``n_chains``, ``n_warmup``, ``n_draws`` and ``thin``."""

    @property
    def n_chains(self) -> int:
        """Number of chains."""
        return int(self.loglik.shape[0])

    @property
    def n_draws(self) -> int:
        """Number of kept draws per chain."""
        return int(self.loglik.shape[1])

    @property
    def person_index(self) -> pd.Index:
        """Row labels of the data."""
        return self.attribute_probs.index

    def _order_free(self) -> list[tuple[str, str, np.ndarray]]:
        """Return (parameter, name, draws) of what the order of the attributes does not affect."""
        n_required = self.draws["q_matrix"].sum(axis=3).astype(float)
        items = list(self.q_matrix.index)
        entries = [
            (parameter, item, values[:, :, j])
            for parameter, values in (
                ("guessing", self.draws["guessing"]),
                ("slip", self.draws["slip"]),
                ("n_required", n_required),
            )
            for j, item in enumerate(items)
        ]
        return [*entries, ("loglik", "", self.loglik)]

    def summary(self) -> pd.DataFrame:
        r"""Posterior summary and convergence diagnostics.

        Returns
        -------
        DataFrame
            One row per (``parameter``, ``name``): ``guessing``, ``slip`` and ``n_required`` (the
            number of attributes that the item requires) of every item, ``loglik``, and
            ``class_probs``. The order of the attributes affects only the last. The columns are
            those of :meth:`GibbsResult.summary`; :math:`\hat R` of a quantity that never changes
            is NaN.
        """
        labels = pattern_labels(attribute_patterns(self.q_matrix.shape[1]))
        probs = self.draws["class_probs"]
        classes = [("class_probs", label, probs[:, :, c]) for c, label in enumerate(labels)]
        return summarize([*self._order_free(), *classes])

    def to_inference_data(self) -> Any:
        """Convert the draws to ArviZ.

        Needs the optional extra ``flexpydcm[arviz]`` (``uv add "flexpydcm[arviz]"``).

        Returns
        -------
        arviz.InferenceData or xarray.DataTree
            As :meth:`GibbsResult.to_inference_data`. Group ``posterior`` holds ``draws`` with the
            dims ``item``, ``attribute`` and ``class``; group ``constant_data`` the ``q_matrix``.

        Raises
        ------
        MissingDependencyError
            If ArviZ is not installed.
        """
        return _arviz.q_matrix_to_inference_data(self)

    def __repr__(self) -> str:
        """Return a short text summary."""
        n_items, n_attributes = self.q_matrix.shape
        return (
            f"QMatrixGibbsResult({self.item_model}, {len(self.attribute_probs)} persons, "
            f"{n_items} items, {n_attributes} attributes; {self.n_chains} chains x "
            f"{self.n_draws} draws; P(q_matrix) = {self.q_matrix_prob:.2f})"
        )


def _candidates(n_attributes: int) -> np.ndarray:
    """All rows with at least one attribute, (2^K - 1, K); row r is the binary number r + 1."""
    return attribute_patterns(n_attributes)[1:].astype(int)


def _min_items(n_attributes: int, constraint: QConstraint) -> int:
    """Smallest number of items for which the permitted set is not empty.

    Two identity matrices need one more item. For the conditions A to C the rows besides one
    identity matrix, r in number, must have K distinct columns with two ones or more, of which
    there are 2^r - 1 - r.
    """
    if constraint == "two_identities":
        return 2 * n_attributes + 1
    r = 2
    while 2**r - 1 - r < n_attributes:
        r += 1
    return n_attributes + r


def random_q_matrix(
    rng: np.random.Generator, n_items: int, n_attributes: int, constraint: QConstraint
) -> np.ndarray:
    """Draw a starting Q-matrix from the permitted set (not uniformly).

    The rows besides the identity matrices are drawn until the conditions hold.
    """
    n_identities = _N_IDENTITIES[constraint]
    n_free = n_items - n_identities * n_attributes
    fewest = 3 - n_identities
    listed = None
    if n_free <= _MAX_ENUMERATED_ROWS:  # with few rows most random columns are not valid
        columns = attribute_patterns(n_free).astype(int)
        listed = columns[columns.sum(axis=1) >= fewest]
    while True:
        if listed is None:
            free = rng.integers(2, size=(n_free, n_attributes))
        else:
            distinct = n_identities == 1
            free = listed[rng.choice(len(listed), n_attributes, replace=not distinct)].T
        if (free.sum(axis=0) < fewest).any() or (free.sum(axis=1) == 0).any():
            continue
        if n_identities == 1 and len(np.unique(free, axis=1).T) < n_attributes:
            continue
        identities = np.tile(np.eye(n_attributes, dtype=int), (n_identities, 1))
        return rng.permutation(np.concatenate([identities, free]))


def make_data(
    correct: np.ndarray,
    incorrect: np.ndarray,
    n_attributes: int,
    *,
    item_model: DINA | DINO,
    constraint: QConstraint,
    guessing_prior: BetaPrior,
    slip_prior: BetaPrior,
    class_prior: DirichletPrior,
) -> _gibbs_q.QData:
    """Collect the kernel's input."""
    patterns, candidates = attribute_patterns(n_attributes), _candidates(n_attributes)
    n_mastered = candidates @ patterns.T
    if isinstance(item_model, DINO):
        ideal = n_mastered > 0
    else:
        ideal = n_mastered == candidates.sum(axis=1, keepdims=True)
    features, minimum = _gibbs_q.row_features(candidates, _N_IDENTITIES[constraint])
    return _gibbs_q.QData(
        correct=jnp.asarray(correct),
        incorrect=jnp.asarray(incorrect),
        ideal=jnp.asarray(ideal, dtype=float),
        features=jnp.asarray(features),
        minimum=jnp.asarray(minimum),
        guessing_prior=jnp.array([guessing_prior.a, guessing_prior.b], dtype=float),
        slip_prior=jnp.array([slip_prior.a, slip_prior.b], dtype=float),
        concentration=jnp.asarray(float(class_prior.concentration)),
    )


def posterior_mode(q: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Mode of drawn Q-matrices up to the order of the columns, and the order of every draw.

    Parameters
    ----------
    q : ndarray of int, shape (S, J, K)

    Returns
    -------
    mode : ndarray, shape (J, K)
        With the columns in descending order, read as binary numbers (Chen et al., 2018).
    share : float
        Share of the draws equal to ``mode``.
    orders : ndarray of int, shape (S, K)
        ``q[s][:, orders[s]]`` agrees with ``mode`` as far as possible.
    """
    different, inverse = np.unique(q, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    # lexsort sorts by its last key first, so the first item has to come last.
    sorted_q = np.stack([one[:, np.lexsort(-one[::-1])] for one in different])
    forms, form = np.unique(sorted_q, axis=0, return_inverse=True)
    counts = np.bincount(form.reshape(-1)[inverse], minlength=len(forms))
    mode = forms[counts.argmax()]
    orders = np.stack([align_q_matrix(one, mode)[1] for one in different])
    return mode, float(counts.max() / len(q)), orders[inverse]


def estimate_q_matrix_gibbs(
    data: Any,
    *,
    n_attributes: int,
    key: jax.Array,
    item_model: DINA | DINO | None = None,
    constraint: QConstraint = "strict",
    initial_q: Any = None,
    n_chains: int = 4,
    n_warmup: int = 1000,
    n_draws: int = 1000,
    thin: int = 1,
    guessing_prior: BetaPrior | None = None,
    slip_prior: BetaPrior | None = None,
    class_prior: DirichletPrior | None = None,
    item_names: Sequence[str] | None = None,
    attribute_names: Iterable[Any] | None = None,
    progress: bool = False,
) -> QMatrixGibbsResult:
    r"""Draw the Q-matrix of a DINA or DINO model from its posterior, with the other parameters.

    The model is that of Chen, Culpepper, Chen & Douglas (2018):

    .. math::

        P(Y_{ij} = 1 \mid \alpha_i) &= (1 - s_j)^{\eta_{ij}} g_j^{1 - \eta_{ij}}, \qquad
        \eta_{ij} = \prod_k \alpha_{ik}^{q_{jk}}, \\
        p(g_j, s_j) &\propto \mathrm{Beta}(g_j)\,\mathrm{Beta}(s_j)\,\mathbf 1\{g_j < 1 - s_j\},
        \qquad \pi \sim \mathrm{Dir}(\delta), \qquad p(Q) \propto \mathbf 1\{Q \in \mathcal Q\},

    with a set :math:`\mathcal Q` of identifiable Q-matrices. For the DINO model :math:`\eta_{ij} =
    1 - \prod_k (1 - \alpha_{ik})^{q_{jk}}`. It is the DINA model of :math:`1 - Y` with the
    attributes :math:`1 - \alpha`, guessing and slip exchanged and the same Q-matrix, so all of
    this applies to it as well. The paper does not treat it.

    The paper draws the Q-matrix given the persons' classes. Here the classes are summed out. This
    is not in the paper. A sweep draws

    1. :math:`g`, :math:`s` and :math:`\pi` given the classes and :math:`Q`;
    2. every row :math:`q_j` from its distribution over all rows that keep :math:`Q` in
       :math:`\mathcal Q`, given :math:`g`, :math:`s`, :math:`\pi` and the other rows;
    3. exchanges of the rows of two items, by Metropolis steps;
    4. the classes.

    Parameters
    ----------
    data : DataFrame or array-like, shape (n_persons, n_items)
        Responses coded 0/1; NaN is missing (MAR).
    n_attributes : int
        Number of attributes.
    key : jax.Array
        PRNG key, e.g. ``jax.random.key(0)``. The draws are a deterministic function of the
        data, the settings and the key.
    item_model : DINA or DINO, optional
        Model of all items; default ``DINA()``.
    constraint : {"strict", "two_identities"}
        The set :math:`\mathcal Q`. ``"strict"``: every Q-matrix for which the model is strictly
        identifiable (the conditions A to C of Gu & Xu, 2021; see
        :func:`flexpydcm.check_identifiability`). ``"two_identities"``: the smaller set of Chen et
        al. (2018), in which at least two items require only attribute :math:`k`, and at least
        three items require it, for every :math:`k`. Neither has items without attributes. A
        Q-matrix outside of the set has the posterior probability 0, whatever the data.
    initial_q : DataFrame or array-like, shape (n_items, n_attributes), optional
        Starting value of all chains, in the set. Default: random and different in every chain.
    n_chains : int
        Number of independent chains, run together with ``vmap``.
    n_warmup : int
        Sweeps discarded at the start of each chain.
    n_draws : int
        Draws kept per chain.
    thin : int
        Sweeps per kept draw.
    guessing_prior, slip_prior : BetaPrior, optional
        Priors of :math:`g_j` and :math:`s_j` before the truncation; default ``BetaPrior(1, 1)``.
    class_prior : DirichletPrior, optional
        Prior of the class proportions; default ``DirichletPrior(1)``.
    item_names : sequence of str, optional
        Column names when ``data`` is an array.
    attribute_names : iterable, optional
        Attribute names; default ``A1, A2, ...``.
    progress : bool
        Show a status line on ``sys.stderr``.

    Returns
    -------
    QMatrixGibbsResult
        The posterior mode of the Q-matrix, the posterior probability of every entry, the draws and
        :meth:`~QMatrixGibbsResult.summary` with :math:`\hat R` and effective sample sizes.

    Raises
    ------
    SpecificationError
        If the data, a prior or a setting is not valid, or there are too few items for
        ``constraint``.
    PrecisionError
        If JAX is not in 64-bit mode.

    Warns
    -----
    ExperimentalWarning
        Always: this function is experimental.
    ConvergenceWarning
        If :math:`\hat R` of a quantity that does not depend on the order of the attributes
        exceeds 1.05.

    References
    ----------
    Chen, Y., Culpepper, S. A., Chen, Y., & Douglas, J. (2018). Bayesian estimation of the DINA
    Q matrix. *Psychometrika*, 83(1), 89-108. doi:10.1007/s11336-017-9579-4

    Culpepper, S. A. (2015). Bayesian estimation of the DINA model with Gibbs sampling. *Journal of
    Educational and Behavioral Statistics*, 40(5), 454-476. doi:10.3102/1076998615595403

    Gu, Y., & Xu, G. (2021). Sufficient and necessary conditions for the identifiability of the
    Q-matrix. *Statistica Sinica*, 31. doi:10.5705/ss.202018.0410
    """
    warnings.warn(
        "estimate_q_matrix_gibbs is experimental; its API may change without notice.",
        ExperimentalWarning,
        stacklevel=2,
    )
    check_x64()
    check_progress(progress)
    check_count("n_chains", n_chains, 1)
    check_count("n_warmup", n_warmup, 0)
    check_count("n_draws", n_draws, 1)
    check_count("thin", thin, 1)
    item_model = DINA() if item_model is None else item_model
    if not isinstance(item_model, DINA | DINO):
        raise SpecificationError(f"item_model must be DINA() or DINO(), got {item_model!r}.")
    if constraint not in get_args(QConstraint):
        raise SpecificationError(
            f"Unknown constraint={constraint!r}; use 'strict' or 'two_identities'."
        )
    guessing_prior = BetaPrior() if guessing_prior is None else guessing_prior
    slip_prior = BetaPrior() if slip_prior is None else slip_prior
    class_prior = DirichletPrior() if class_prior is None else class_prior
    for name, prior in (("guessing_prior", guessing_prior), ("slip_prior", slip_prior)):
        if not isinstance(prior, BetaPrior):
            raise SpecificationError(f"{name} must be a BetaPrior.")
    if not isinstance(class_prior, DirichletPrior):
        raise SpecificationError("class_prior must be a DirichletPrior.")
    spec, responses, observed, index = prepare_exploratory(
        data, n_attributes, item_names=item_names, attribute_names=attribute_names
    )
    n_items, n_attributes = spec.q_matrix.shape
    fewest = _min_items(n_attributes, constraint)
    if n_items < fewest:
        raise SpecificationError(
            f"constraint={constraint!r} with {n_attributes} attributes needs at least {fewest} "
            f"items, got {n_items}."
        )
    kernel_data = make_data(
        observed * responses,
        observed * (1 - responses),
        n_attributes,
        item_model=item_model,
        constraint=constraint,
        guessing_prior=guessing_prior,
        slip_prior=slip_prior,
        class_prior=class_prior,
    )
    start_key, chain_key = jax.random.split(key)
    if initial_q is None:
        rng = np.random.default_rng(np.asarray(jax.random.bits(start_key, (4,))))
        starts = [random_q_matrix(rng, n_items, n_attributes, constraint) for _ in range(n_chains)]
    else:
        starts = [check_initial_q(initial_q, spec).astype(int)] * n_chains
    # Attribute patterns are in counting order and the candidates leave out the first.
    weights = 2 ** np.arange(n_attributes)[::-1]
    start_rows = np.stack(starts) @ weights - 1
    if (start_rows < 0).any() or not _gibbs_q.is_permitted(start_rows[0], kernel_data):
        raise SpecificationError(f"initial_q does not meet constraint={constraint!r}.")
    settings = {"n_warmup": n_warmup, "n_draws": n_draws, "thin": thin}
    patterns = attribute_patterns(n_attributes)
    with stage("Gibbs sampling", progress=progress):
        out = jax.device_get(
            _gibbs_q.run_chains(chain_key, kernel_data, jnp.asarray(start_rows), **settings)
        )
        flat = _gibbs_q.QDraws(*(values.reshape(-1, *values.shape[2:]) for values in out))
        q = _candidates(n_attributes)[flat.rows]
        mode, share, orders = posterior_mode(q)
        probs = _gibbs_q.mastery(flat, jnp.asarray(orders), jnp.asarray(patterns), kernel_data)
    q = np.take_along_axis(q, orders[:, None, :], axis=2)
    # Attribute k of the common order is attribute orders[k] of the draw.
    place = np.take_along_axis(np.broadcast_to(weights, orders.shape), orders, axis=1)
    classes = (place @ patterns.T).astype(int)
    class_probs = np.take_along_axis(np.exp(flat.log_class_probs), classes, axis=1)
    names, attributes = list(spec.item_names), list(spec.attribute_names)
    shape = (n_chains, n_draws)
    result = QMatrixGibbsResult(
        q_matrix=pd.DataFrame(mode, index=names, columns=attributes),
        q_matrix_prob=share,
        q_probs=pd.DataFrame(q.mean(axis=0), index=names, columns=attributes),
        attribute_probs=pd.DataFrame(np.asarray(probs), index=index, columns=attributes),
        draws={
            "q_matrix": q.reshape(*shape, n_items, n_attributes).astype(np.int8),
            "guessing": np.asarray(out.guessing),
            "slip": np.asarray(out.slip),
            "class_probs": class_probs.reshape(*shape, -1),
        },
        loglik=np.asarray(out.loglik),
        item_model=item_model,
        constraint=constraint,
        guessing_prior=guessing_prior,
        slip_prior=slip_prior,
        class_prior=class_prior,
        settings={"n_chains": n_chains, **settings},
    )
    warn_high_rhat(result._order_free(), "QMatrixGibbsResult.summary()")
    return result

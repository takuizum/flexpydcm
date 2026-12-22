"""MC-rDINA model with option utilities (``Model.mc_rdina`` with ``VB``).

There is no reference implementation of this estimator, so it is checked in several ways:
every coordinate ascent step and the bound against a direct NumPy implementation written
from the model's definition (per class, without the group machinery); the bound never
decreases and is stationary at the fixed point (automatic differentiation); with free
distractor effects the model has the likelihood of the MC-DINA model, so with weak priors it
reproduces the MC-DINA EM estimates; the stick-breaking orders give the same fit; the "equal"
restriction is DeCarlo's (2025) softmax model with the same d; and simulated parameters are
recovered.
"""

import itertools
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from scipy.special import digamma, gammaln, logsumexp

from flexpydcm import EM, VB, DirichletPrior, Model, NormalPrior, fit, simulate
from flexpydcm._core import (
    _kl_dirichlet,
    _kl_normal,
    class_posterior,
    utility_cavi,
    utility_expected_logs,
)
from flexpydcm._data import prepare_responses
from flexpydcm._design import compile_design
from flexpydcm._mc_rdina import _priors, _start, utility_design
from flexpydcm._problem import build_problem
from flexpydcm.errors import ConvergenceWarning, SpecificationError

ATTRIBUTES = ["A1", "A2", "A3"]


def uncoded_q(keys, n_options, n_attributes=3):
    """Q-matrix of items with uncoded distractors; ``keys[j]`` is (q-vector, key code)."""
    rows, index = [], []
    for j, ((vector, key), n) in enumerate(zip(keys, n_options, strict=True)):
        for h in range(1, n + 1):
            rows.append(vector if h == key else [0] * n_attributes)
            index.append((f"i{j + 1}", h))
    return pd.DataFrame(
        rows,
        index=pd.MultiIndex.from_tuples(index, names=["item", "option"]),
        columns=ATTRIBUTES[:n_attributes],
    )


Q_SMALL = uncoded_q(
    [
        ([1, 1, 0], 1), ([0, 1, 0], 3), ([1, 0, 1], 2),
        ([0, 1, 1], 4), ([1, 0, 0], 1), ([0, 0, 1], 2),
    ],
    [4, 3, 2, 4, 4, 3],
)  # fmt: skip
"""i2: the key is presented last; i3: two options; i4: the key is presented last."""

MIXED = {"i1": "equal", "i5": "equal"}
"""Free and equal effects in one model (the keys of i1 and i5 are presented first)."""

Q_CODED = Q_SMALL.copy()
Q_CODED.loc[("i1", 3)] = [1, 0, 0]  # a coded distractor

Q_UNCODED = uncoded_q(
    [
        ([1, 0, 0], 1), ([0, 1, 0], 2), ([0, 0, 1], 4), ([1, 1, 0], 1), ([1, 0, 1], 3),
        ([0, 1, 1], 1), ([1, 0, 0], 2), ([0, 1, 0], 1), ([0, 0, 1], 1), ([1, 1, 1], 2),
    ],
    [4, 4, 4, 3, 4, 2, 4, 3, 4, 4],
)  # fmt: skip


def patterns(n_attributes):
    return np.array(list(itertools.product([0, 1], repeat=n_attributes)))


def option_vectors(q_matrix, item):
    """Option codes (ascending) and q-vectors of an item."""
    block = q_matrix.loc[item].sort_index()
    return list(block.index), block.to_numpy()


def utilities_by_class(spec, q_matrix, item, labels):
    """Coefficients e_h(class) of every option (stick-breaking order), shape (H, L, P).

    Written from the definition u_h = b_h + d_h xi_key with the parameter labels (parameter,
    distractor codes), independently of the package's groups: the discrimination shared by
    all distractors ("equal") enters the utility of every one of them.
    """
    codes, vectors = option_vectors(q_matrix, item)
    key_vector = vectors.max(axis=0)
    key_code = codes[int(np.flatnonzero((vectors == key_vector).all(axis=1))[0])]
    alpha = patterns(q_matrix.shape[1])
    xi = {
        code: (alpha >= vector).all(axis=1).astype(float)
        for code, vector in zip(codes, vectors, strict=True)
    }
    order = spec.options[spec.response_items.index(item)]
    table = np.zeros((len(order), len(alpha), len(labels)))
    for h, code in enumerate(order):
        if code == key_code:
            continue
        for p, (param, option) in enumerate(labels):
            if param == "intercept" and code in option:
                table[h, :, p] = 1.0
            elif param == "discrimination" and code in option:  # shared by the listed codes
                table[h, :, p] = xi[key_code]
    return table


def branch_logit_design(spec, q_matrix, labels):
    """Per item: design (H - 1, L, P) and offsets (H - 1,) of the branch logits."""
    out = {}
    for item in spec.response_items:
        table = utilities_by_class(spec, q_matrix, item, labels[item])
        n_options = table.shape[0]
        out[item] = (
            table[:-1] - table[1:],
            np.array([-np.log(n_options - 1 - t) for t in range(n_options - 1)]),
        )
    return out


def log_cosh_half(c):
    return np.logaddexp(c / 2, -c / 2) - np.log(2)


def kl_dirichlet(alpha, alpha0):
    return (
        gammaln(alpha.sum())
        - gammaln(alpha0.sum())
        + np.sum(gammaln(alpha0) - gammaln(alpha))
        + np.sum((alpha - alpha0) * (digamma(alpha) - digamma(alpha.sum())))
    )


def numpy_step(spec, q_matrix, data, labels, means, covs, dirichlet, prior):
    """One coordinate ascent step; returns the new state and the bound at the input."""
    designs = branch_logit_design(spec, q_matrix, labels)
    values = data.to_numpy(dtype=float)
    n_persons, n_classes = len(values), len(dirichlet)
    log_joint = np.tile(digamma(dirichlet) - digamma(dirichlet.sum()), (n_persons, 1))
    branch_terms = {}
    for j, item in enumerate(spec.response_items):
        x, offsets = designs[item]
        m, V = means[item], covs[item]
        mu = offsets[:, None] + x @ m  # (T, L)
        c = np.sqrt(mu**2 + np.einsum("tlp,pq,tlq->tl", x, V, x))
        branch_terms[item] = (x, offsets, mu, c)
        order = list(spec.options[j])
        for i in range(n_persons):
            if np.isnan(values[i, j]):
                continue
            s = order.index(int(values[i, j]))
            for t in range(min(s + 1, len(order) - 1)):
                sign = 1.0 if t == s else -1.0
                log_joint[i] += sign * mu[t] / 2 - np.log(2) - log_cosh_half(c[t])
    normaliser = logsumexp(log_joint, axis=1, keepdims=True)
    posterior = np.exp(log_joint - normaliser)
    elbo = normaliser.sum() - kl_dirichlet(dirichlet, np.full(n_classes, prior["class"]))
    new_means, new_covs = {}, {}
    for j, item in enumerate(spec.response_items):
        x, offsets, mu, c = branch_terms[item]
        m, V = means[item], covs[item]
        prior_mean = np.array(
            [
                prior["intercept"][0] if p == "intercept" else prior["effect"][0]
                for p, _ in labels[item]
            ]
        )
        prior_sd = np.array(
            [
                prior["intercept"][1] if p == "intercept" else prior["effect"][1]
                for p, _ in labels[item]
            ]
        )
        precision0 = np.diag(1 / prior_sd**2)
        elbo -= 0.5 * (
            np.trace(precision0 @ V)
            + (m - prior_mean) @ precision0 @ (m - prior_mean)
            - len(m)
            + np.log(prior_sd**2).sum()
            - np.linalg.slogdet(V)[1]
        )
        omega = np.where(c < 1e-8, 0.25, np.tanh(c / 2) / (2 * np.maximum(c, 1e-300)))
        precision, linear = precision0.copy(), precision0 @ prior_mean
        order = list(spec.options[j])
        for i in range(n_persons):
            if np.isnan(values[i, j]):
                continue
            s = order.index(int(values[i, j]))
            for t in range(min(s + 1, len(order) - 1)):
                kappa = (1.0 if t == s else 0.0) - 0.5
                weights = posterior[i] * omega[t]  # (L,)
                precision += np.einsum("l,lp,lq->pq", weights, x[t], x[t])
                linear += (posterior[i] * (kappa - omega[t] * offsets[t])) @ x[t]
        new_covs[item] = np.linalg.inv(precision)
        new_means[item] = new_covs[item] @ linear
    return new_means, new_covs, prior["class"] + posterior.sum(axis=0), elbo


def simulate_utilities(spec, q_matrix, labels, values, n_persons, seed, class_probs=None):
    """Draw responses from the model with parameters ``values[item]`` (in label order)."""
    rng = np.random.default_rng(seed)
    designs = branch_logit_design(spec, q_matrix, labels)
    n_classes = 2 ** q_matrix.shape[1]
    probs = np.full(n_classes, 1 / n_classes) if class_probs is None else class_probs
    classes = rng.choice(n_classes, size=n_persons, p=probs)
    data = {}
    for j, item in enumerate(spec.response_items):
        x, offsets = designs[item]
        psi = offsets[:, None] + x @ values[item]  # (T, L)
        stop = 1 / (1 + np.exp(-psi))
        reach = np.vstack([np.ones(n_classes), np.cumprod(1 - stop, axis=0)])
        option_probs = reach * np.vstack([stop, np.ones(n_classes)])  # (H, L)
        cumulative = option_probs[:, classes].T.cumsum(axis=1)
        position = (rng.random((n_persons, 1)) > cumulative).sum(axis=1)
        order = np.asarray(spec.options[j])
        data[item] = order[np.minimum(position, len(order) - 1)].astype(float)
    return pd.DataFrame(data), classes


def true_log_likelihoods(spec, q_matrix, labels, values, data):
    """Log-likelihood of every person in every class, shape (N, L)."""
    designs = branch_logit_design(spec, q_matrix, labels)
    total = 0.0
    for j, item in enumerate(spec.response_items):
        x, offsets = designs[item]
        psi = offsets[:, None] + x @ values[item]
        stop = 1 / (1 + np.exp(-psi))
        n_classes = psi.shape[1]
        reach = np.vstack([np.ones(n_classes), np.cumprod(1 - stop, axis=0)])
        option_probs = reach * np.vstack([stop, np.ones(n_classes)])
        position = [list(spec.options[j]).index(int(v)) for v in data[item]]
        total = total + np.log(option_probs[position])
    return total


def kernel_inputs(spec, data, method):
    responses, observed, _ = prepare_responses(spec, data)
    design = compile_design(spec)
    problem = build_problem(design, responses, observed)
    utilities = utility_design(spec, design)
    prior_mean, prior_precision = _priors(utilities, method)
    mean0, cov0 = _start(utilities, prior_precision)
    class_mask = design.class_mask
    prior_dirichlet = np.where(class_mask, method.class_prior.concentration, 0.0)
    arrays = dict(
        X=problem.X,
        W=problem.W,
        H=problem.H,
        class_mask=problem.class_mask,
        branch_design=jnp.asarray(utilities.branch_design),
        offsets=jnp.asarray(utilities.offsets),
        row_item=jnp.asarray(utilities.row_item),
    )
    start = dict(
        mean_init=jnp.asarray(mean0),
        cov_init=jnp.asarray(cov0),
        dirichlet_init=jnp.asarray(prior_dirichlet + class_mask * len(data) / class_mask.sum()),
    )
    priors = dict(
        prior_mean=jnp.asarray(prior_mean),
        prior_precision=jnp.asarray(prior_precision),
        prior_dirichlet=jnp.asarray(prior_dirichlet),
    )
    return arrays, start, priors, utilities


def labels_of(spec):
    return {
        item: list(labels)
        for item, labels in zip(
            spec.response_items, utility_design(spec, compile_design(spec)).labels, strict=True
        )
    }


def true_values(labels, rng):
    return {
        item: np.array(
            [
                rng.normal(0, 0.5) if param == "intercept" else -rng.uniform(2, 3)
                for param, _ in item_labels
            ]
        )
        for item, item_labels in labels.items()
    }


@pytest.fixture(scope="module")
def small_spec():
    return Model.mc_rdina(q_matrix=Q_SMALL, distractor_discrimination=MIXED)


@pytest.fixture(scope="module")
def small_labels(small_spec):
    return labels_of(small_spec)


@pytest.fixture(scope="module")
def small_data(small_spec, small_labels):
    values = true_values(small_labels, np.random.default_rng(3))
    data, classes = simulate_utilities(small_spec, Q_SMALL, small_labels, values, 3000, seed=4)
    return data, classes, values


# -- every step and the bound against NumPy ------------------------------------------------


@pytest.mark.parametrize("setting", ["free", "mixed"])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize(("sd", "concentration"), [(2.0, 1.0), (0.7, 2.5)])
def test_iteration_matches_numpy(small_data, setting, missing, sd, concentration):
    spec = Model.mc_rdina(
        q_matrix=Q_SMALL, distractor_discrimination="free" if setting == "free" else MIXED
    )
    labels = labels_of(spec)
    data = small_data[0].iloc[:300]
    if missing:
        data = data.mask(np.random.default_rng(0).random(data.shape) < 0.15)
    method = VB(
        intercept_prior=NormalPrior(0.3, sd),
        discrimination_prior=NormalPrior(-0.5, 1.5 * sd),
        class_prior=DirichletPrior(concentration),
    )
    arrays, start, priors, _ = kernel_inputs(spec, data, method)
    prior = {
        "intercept": (0.3, sd),
        "effect": (-0.5, 1.5 * sd),
        "class": concentration,
    }
    items = spec.response_items
    sizes = [len(labels[item]) for item in items]
    means = {
        item: np.asarray(start["mean_init"])[j, :n]
        for j, (item, n) in enumerate(zip(items, sizes, strict=True))
    }
    covs = {
        item: np.asarray(start["cov_init"])[j, :n, :n]
        for j, (item, n) in enumerate(zip(items, sizes, strict=True))
    }
    dirichlet = np.asarray(start["dirichlet_init"])
    for n_iter in (1, 2, 3):
        means, covs, dirichlet, _ = numpy_step(
            spec, Q_SMALL, data, labels, means, covs, dirichlet, prior
        )
        out = utility_cavi(**arrays, **start, **priors, tol=0.0, max_iter=n_iter)
        for j, (item, n) in enumerate(zip(items, sizes, strict=True)):
            np.testing.assert_allclose(
                np.asarray(out.mean)[j, :n], means[item], rtol=1e-9, atol=1e-10
            )
            np.testing.assert_allclose(
                np.asarray(out.cov)[j, :n, :n], covs[item], rtol=1e-9, atol=1e-12
            )
        np.testing.assert_allclose(np.asarray(out.dirichlet), dirichlet, rtol=1e-10)
        # the kernel reports the bound at its final state: one more NumPy step evaluates it
        _, _, _, elbo = numpy_step(spec, Q_SMALL, data, labels, means, covs, dirichlet, prior)
        assert float(out.elbo) == pytest.approx(elbo, rel=1e-11)


# -- the bound ---------------------------------------------------------------------------


def test_elbo_never_decreases(small_spec, small_data):
    arrays, start, priors, _ = kernel_inputs(small_spec, small_data[0].iloc[:800], VB())
    elbos = [
        float(utility_cavi(**arrays, **start, **priors, tol=0.0, max_iter=k).elbo)
        for k in range(1, 40)
    ]
    assert np.all(np.diff(elbos) >= -1e-8 * np.abs(elbos[1:]))
    assert elbos[-1] > elbos[0]


def test_bound_is_stationary_at_the_fixed_point(small_spec, small_data):
    arrays, start, priors, utilities = kernel_inputs(small_spec, small_data[0].iloc[:800], VB())
    out = utility_cavi(**arrays, **start, **priors, tol=1e-12, max_iter=20000)
    assert bool(out.converged)

    def bound(mean, cov, dirichlet):
        log_p, log_1mp, log_class_probs = utility_expected_logs(
            mean,
            cov,
            dirichlet,
            arrays["branch_design"],
            arrays["offsets"],
            arrays["row_item"],
            arrays["H"],
            arrays["class_mask"],
        )
        _, log_normaliser = class_posterior(
            log_p, log_1mp, log_class_probs, arrays["X"], arrays["W"]
        )
        return (
            log_normaliser
            - _kl_normal(mean, cov, priors["prior_mean"], priors["prior_precision"])
            - _kl_dirichlet(dirichlet, priors["prior_dirichlet"], arrays["class_mask"])
        )

    assert float(bound(out.mean, out.cov, out.dirichlet)) == pytest.approx(
        float(out.elbo), rel=1e-13
    )
    g_mean, g_cov, g_dirichlet = jax.grad(bound, argnums=(0, 1, 2))(
        out.mean, out.cov, out.dirichlet
    )
    used = utilities.kinds >= 0
    assert np.abs(np.asarray(g_mean)[used]).max() < 1e-6
    symmetric = np.asarray(g_cov + jnp.swapaxes(g_cov, 1, 2)) / 2
    assert np.abs(symmetric[used[:, :, None] & used[:, None, :]]).max() < 1e-6
    assert np.abs(np.asarray(g_dirichlet)).max() < 1e-6


# -- the likelihood of the MC-DINA model -------------------------------------------------


@pytest.fixture(scope="module")
def uncoded_fits():
    spec = Model.mc_rdina(q_matrix=Q_UNCODED)
    design = utility_design(spec, compile_design(spec))
    labels = dict(zip(spec.response_items, map(list, design.labels), strict=True))
    rng = np.random.default_rng(8)
    values = {
        item: np.array(
            [
                rng.normal(0, 0.4) if p == "intercept" else -rng.uniform(2.5, 3.5)
                for p, _ in item_labels
            ]
        )
        for item, item_labels in labels.items()
    }
    data, _ = simulate_utilities(spec, Q_UNCODED, labels, values, 6000, seed=9)
    weak = VB(
        tol=1e-9,
        max_iter=20000,
        intercept_prior=NormalPrior(0, 30),
        discrimination_prior=NormalPrior(0, 30),
        class_prior=DirichletPrior(1.0),
    )
    vb = fit(spec, data, method=weak)
    em = fit(Model.mc_dina(q_matrix=Q_UNCODED), data, method=EM(tol=1e-10), se=None)
    return spec, data, vb, em, weak


def test_free_model_reproduces_mc_dina_em(uncoded_fits):
    _, _, vb, em, _ = uncoded_fits
    assert vb.converged
    vb_probs = vb.category_probs.sort_index()
    em_probs = em.category_probs.sort_index()
    np.testing.assert_allclose(vb_probs.to_numpy(), em_probs.to_numpy(), atol=0.01)
    np.testing.assert_allclose(vb.class_probs, em.class_probs, atol=0.01)


def test_orders_give_the_same_fit(uncoded_fits):
    spec, data, vb, _, weak = uncoded_fits
    presentation = fit(Model.mc_rdina(q_matrix=Q_UNCODED, order="presentation"), data, method=weak)
    np.testing.assert_allclose(
        presentation.category_probs.sort_index().to_numpy(),
        vb.category_probs.sort_index().to_numpy(),
        atol=0.005,
    )
    assert presentation.spec.options != spec.options


def test_equal_discrimination_keeps_the_distractor_ratios(uncoded_fits):
    _, data, _, _, _ = uncoded_fits
    spec = Model.mc_rdina(q_matrix=Q_UNCODED, distractor_discrimination="equal")
    result = fit(spec, data, method=VB(tol=1e-8, max_iter=20000))
    parameters = result.parameters
    assert (
        parameters.groupby("item")["param"].apply(lambda p: (p == "discrimination").sum()) == 1
    ).all()
    probs = result.category_probs
    for j, item in enumerate(spec.response_items):
        options = spec.options[j]
        table = probs.loc[item].to_numpy()  # (H, L), options in stick-breaking order
        distractors = table[1:] / table[1:].sum(axis=0)  # key first
        np.testing.assert_allclose(
            distractors, np.broadcast_to(distractors[:, :1], distractors.shape), rtol=1e-12
        )
        assert options[0] == int(Q_UNCODED.loc[item].sum(axis=1).idxmax())


def test_equal_discrimination_is_the_softmax_model(uncoded_fits):
    """With the key first and equal effects, the option probabilities are DeCarlo's (2025)
    softmax of u_h = b_h + d xi (u_key = 0) with the same d: take b_h = log P(h|0) / P(key|0)
    from the non-masters, and the softmax with the estimated d gives the masters' probabilities.
    """
    _, data, _, _, _ = uncoded_fits
    spec = Model.mc_rdina(q_matrix=Q_UNCODED, distractor_discrimination="equal")
    result = fit(spec, data, method=VB(tol=1e-8, max_iter=20000))
    parameters = result.parameters.set_index(["item", "param"])["mean"]
    xi = {item: (patterns(3) >= option_vectors(Q_UNCODED, item)[1].max(axis=0)).all(axis=1)
          for item in spec.response_items}  # fmt: skip
    probs = result.category_probs
    for item in spec.response_items:
        table = probs.loc[item].to_numpy()  # (H, L), key first
        non_master = table[:, np.flatnonzero(~xi[item])[0]]
        master = table[:, np.flatnonzero(xi[item])[0]]
        b = np.log(non_master / non_master[0])  # b_key = 0
        d = parameters[(item, "discrimination")]
        u = b + d * (np.arange(len(b)) > 0)
        np.testing.assert_allclose(np.exp(u - logsumexp(u)), master, rtol=1e-10)


# -- recovery ------------------------------------------------------------------------------


def test_recovers_the_parameters(small_spec, small_labels, small_data):
    """A large sample: with a key of two attributes (i4) a quarter of the classes are masters,
    who rarely choose a distractor, so its effects d are weakly identified at N = 3000."""
    values = small_data[2]
    data, classes = simulate_utilities(small_spec, Q_SMALL, small_labels, values, 20000, seed=4)
    result = fit(small_spec, data, method=VB(tol=1e-8, max_iter=20000))
    assert result.converged
    estimates = result.parameters
    truth = np.concatenate([values[item] for item in small_spec.response_items])
    assert np.corrcoef(estimates["mean"], truth)[0, 1] > 0.99
    shared = estimates.query("item in ['i1', 'i5'] and param == 'discrimination'")
    assert list(shared["option"]) == ["2,3,4", "2,3,4"]
    patterns_ = patterns(3)
    agreement = (result.score(data, method="MAP").to_numpy() == patterns_[classes]).all(axis=1)
    oracle = true_log_likelihoods(small_spec, Q_SMALL, small_labels, values, data).argmax(axis=1)
    assert agreement.mean() > (oracle == classes).mean() - 0.03  # as good as the true parameters
    monotonicity = result.monotonicity
    assert monotonicity["monotone"].all()
    assert set(monotonicity.columns) == {
        "item",
        "key",
        "masters",
        "non_masters",
        "monotone",
        "probability",
    }
    key_first = monotonicity["probability"].notna()
    assert key_first.all() and (monotonicity["probability"] > 0.99).all()


def test_presentation_order_reports_no_probability(small_data):
    spec = Model.mc_rdina(q_matrix=Q_SMALL, order="presentation")
    result = fit(spec, small_data[0].iloc[:1500], method=VB(tol=1e-6))
    keys_first = [spec.options[j][0] == result.monotonicity["key"][j] for j in range(spec.n_items)]
    probability = result.monotonicity["probability"]
    assert (probability.notna().to_numpy() == np.array(keys_first)).all()


def test_summary_and_tables(small_spec, small_data):
    result = fit(small_spec, small_data[0].iloc[:600], method=VB(tol=1e-5))
    assert "MC-rDINA model, variational Bayes" in repr(result)
    assert np.isclose(result.classes["proportion"].sum(), 1)
    assert (result.classes["sd"] > 0).all()
    probs = result.category_probs
    np.testing.assert_allclose(probs.groupby("item", sort=False).sum().to_numpy(), 1, rtol=1e-12)
    assert list(probs.loc["i2"].index) == [3, 1, 2]  # key first
    assert result.score(small_data[0].iloc[:10]).shape == (10, 3)


# -- specification errors ------------------------------------------------------------------


def test_specification_errors(small_spec, small_data):
    data = small_data[0].iloc[:50]
    with pytest.raises(SpecificationError, match="VB only"):
        fit(small_spec, data)
    with pytest.raises(SpecificationError, match="simulate"):
        simulate(small_spec, n_persons=5)
    ones = np.ones(len(data))
    with pytest.raises(SpecificationError, match="cluster is given"):
        fit(small_spec, data, method=VB(), cluster=ones)
    with pytest.raises(SpecificationError, match="covariates is given"):
        fit(small_spec, data, method=VB(), covariates=pd.DataFrame({"z": ones}))
    with pytest.raises(SpecificationError, match="track=True"):
        fit(small_spec, data, method=VB(track=True))
    with pytest.raises(SpecificationError, match="order"):
        Model.mc_rdina(q_matrix=Q_SMALL, order="random")
    with pytest.raises(SpecificationError, match="coded to attributes"):
        Model.mc_rdina(q_matrix=Q_CODED)
    for setting, message in [
        ("common", "Unknown distractor_discrimination"),
        ({"i9": "equal"}, "not in the Q-matrix"),
        ({"i1": [[2, 3]]}, "Unknown distractor_discrimination"),  # no partial constraints
        (["free"], "must be 'free', 'equal' or a mapping"),
    ]:
        with pytest.raises(SpecificationError, match=message):
            Model.mc_rdina(q_matrix=Q_SMALL, distractor_discrimination=setting)
    # equal effects need the key first: i2's key is presented last, i1's first
    with pytest.raises(SpecificationError, match="needs the key first"):
        Model.mc_rdina(q_matrix=Q_SMALL, order="presentation", distractor_discrimination="equal")
    spec = Model.mc_rdina(
        q_matrix=Q_SMALL, order="presentation", distractor_discrimination={"i1": "equal"}
    )
    assert spec.options[0] == (1, 2, 3, 4)
    two_keys = Q_SMALL.copy()
    two_keys.loc[("i5", 2)] = [1, 0, 0]
    with pytest.raises(SpecificationError, match="Exactly one option"):
        Model.mc_rdina(q_matrix=two_keys)
    with pytest.raises(SpecificationError, match="NormalPrior"):
        VB(intercept_prior=DirichletPrior())
    with pytest.raises(SpecificationError, match="sd must be positive"):
        NormalPrior(0, 0)
    bad = data.copy()
    bad.iloc[0, 0] = 9
    with pytest.raises(SpecificationError, match="one of its options"):
        fit(small_spec, bad, method=VB())


def test_mc_dina_still_sorts_its_options():
    spec = Model.mc_dina(q_matrix=Q_CODED)
    assert all(list(codes) == sorted(codes) for codes in spec.options)


def test_not_converged_warns(small_spec, small_data):
    with pytest.warns(ConvergenceWarning):
        fit(small_spec, small_data[0].iloc[:200], method=VB(max_iter=2))


def test_missing_responses_are_skipped(small_spec, small_data):
    data = small_data[0].iloc[:400]
    masked = data.mask(np.random.default_rng(1).random(data.shape) < 0.2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = fit(small_spec, masked, method=VB(tol=1e-6))
    assert np.isfinite(result.elbo)

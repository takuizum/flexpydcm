import itertools
import warnings
from math import lgamma

import numpy as np
import pytest

from flexpydcm import ACDM, DINA, DINO, GDINA, VB, BetaPrior, DirichletPrior, Model, fit, simulate
from flexpydcm.errors import SpecificationError


@pytest.mark.parametrize("item_model", [DINA(), DINO(), GDINA()])
def test_recovery_and_agreement_with_em(q_matrix, item_model):
    spec = Model.uniform(item_model, q_matrix=q_matrix)
    sim = simulate(spec, 4000, guessing=0.15, slip=0.1, seed=1)
    vb = fit(spec, sim.responses, method=VB())
    em = fit(spec, sim.responses, se=None)
    assert vb.converged
    assert np.abs(vb.item_class_probs - sim.item_class_probs).max() < 0.08
    assert np.abs(vb.item_class_probs - em.item_class_probs).max() < 0.02
    assert np.abs(vb.class_probs - em.class_probs).max() < 0.02
    assert vb.elbo < em.loglik  # the bound integrates over the parameters
    profiles = vb.score(sim.responses, method="MAP")
    assert (profiles.to_numpy() == sim.attributes.to_numpy()).mean() > 0.85


def test_elbo_increases_monotonically(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    data = simulate(spec, 800, seed=2).responses
    elbos = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n_iter in range(1, 40):
            elbos.append(fit(spec, data, method=VB(max_iter=n_iter, tol=1e-12)).elbo)
    assert (np.diff(elbos) > -1e-8).all()
    assert elbos[-1] - elbos[0] > 1


def test_elbo_is_below_the_exact_log_evidence():
    """On a tiny problem the evidence is available by enumerating all class assignments."""
    q = np.array([[1], [1], [1]])
    x = np.array([[1, 1, 0], [0, 0, 0], [1, 1, 1], [0, 1, 0], [1, 0, 1], [0, 0, 1]], dtype=float)
    result = fit(Model.uniform(DINA(), q_matrix=q), x, method=VB(tol=1e-12))

    def log_beta(*alpha):
        return sum(lgamma(value) for value in alpha) - lgamma(sum(alpha))

    terms = []
    for assignment in itertools.product([0, 1], repeat=len(x)):
        z = np.array(assignment)
        counts = [int((z == c).sum()) for c in (0, 1)]
        term = log_beta(1 + counts[0], 1 + counts[1]) - log_beta(1, 1)
        for j in range(q.shape[0]):
            for c in (0, 1):
                correct = x[z == c, j].sum()
                term += log_beta(1 + correct, 1 + counts[c] - correct) - log_beta(1, 1)
        terms.append(term)
    log_evidence = np.logaddexp.reduce(terms)
    assert log_evidence - 3 < result.elbo <= log_evidence + 1e-10


def test_posterior_summaries(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    sim = simulate(spec, 3000, seed=5)
    result = fit(spec, sim.responses, method=VB())
    params = result.parameters
    assert list(params.columns) == ["item", "param", "mean", "sd"]
    z = (params["mean"] - sim.parameters["value"]) / params["sd"]
    assert (z.abs() < 5).mean() > 0.9
    assert list(result.item_probabilities.columns) == ["item", "pattern", "probability", "sd"]
    assert (result.classes["sd"] > 0).all()
    assert np.isclose(result.classes["proportion"].sum(), 1)
    assert "ELBO" in repr(result)
    logit = fit(Model.uniform(GDINA(link="logit"), q_matrix=q_matrix), sim.responses, method=VB())
    with pytest.raises(SpecificationError):
        _ = logit.parameters


def test_priors_shift_the_posterior(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    data = simulate(spec, 200, seed=3).responses
    flat = fit(spec, data, method=VB())
    informative = fit(spec, data, method=VB(item_prior=BetaPrior(50, 50)))
    assert (
        np.abs(informative.item_class_probs - 0.5).mean()
        < np.abs(flat.item_class_probs - 0.5).mean()
    )
    sparse = fit(spec, data, method=VB(class_prior=DirichletPrior(0.01)))
    assert sparse.class_probs.min() < flat.class_probs.min()


def test_missing_data(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    sim = simulate(spec, 2000, seed=4)
    data = sim.responses.mask(np.random.default_rng(0).random(sim.responses.shape) < 0.1)
    result = fit(spec, data, method=VB())
    assert result.converged
    assert np.abs(result.item_class_probs - sim.item_class_probs).max() < 0.12


def test_additive_models_are_rejected(q_matrix):
    spec = Model.uniform(ACDM(), q_matrix=q_matrix)
    with pytest.raises(SpecificationError, match="ACDM"):
        fit(spec, simulate(spec, 100, seed=0).responses, method=VB())

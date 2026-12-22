"""Bayesian-network structural model (issue #103).

No R package fits it by maximum likelihood (CDM's reduced skill space fits log-linear
coefficients by weighted least squares), so ``benchmarks/compare_bayes_net.py`` maximises the
marginal likelihood of the same DINA + Bayesian-network model, written in R from the edges, with
``optim``; ``tests/reference/bayes_net.json`` holds its results.
"""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flexpydcm import (
    DINA,
    EM,
    GDINA,
    VB,
    BayesNet,
    Independent,
    Model,
    _core,
    fit,
    lr_test,
    simulate,
)
from flexpydcm._design import compile_design
from flexpydcm._problem import build_problem
from flexpydcm.errors import SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_bayes_net import CASES, _class_probs, _q, case_spec, differences, ours

REFERENCE = json.loads((Path(__file__).parent / "reference" / "bayes_net.json").read_text())


@pytest.mark.parametrize("data", REFERENCE["cases"], ids=lambda data: data["name"])
def test_matches_direct_maximum_in_r(data):
    case = next(case for case in CASES if case["name"] == data["name"])
    mine = ours(case, np.asarray(data["X"]))
    theirs = REFERENCE["results"][data["name"]]
    assert sorted(mine["labels"]) == sorted(theirs["labels"])
    diff = differences(mine, theirs)
    assert diff["loglik"] < 1e-8
    assert diff["items"] < 1e-6
    assert diff["cpt"] < 1e-6
    assert diff["cpt_se"] < 1e-7


CHAIN = [("A1", "A2"), ("A2", "A3")]
COMPLETE = [("A1", "A2"), ("A1", "A3"), ("A2", "A3")]
METHOD = EM(tol=1e-10, max_iter=5000)


@pytest.fixture(scope="module")
def chain_data():
    case = next(case for case in CASES if case["name"] == "chain")
    spec = Model.uniform(DINA(), q_matrix=_q(3))
    probs = _class_probs(3, CHAIN, case["cpt"])
    return spec, simulate(spec, 1500, guessing=0.2, slip=0.15, class_probs=probs, seed=3).responses


def test_no_edges_is_independent_and_complete_dag_is_saturated(chain_data):
    spec, data = chain_data
    independent = fit(spec.with_latent(Independent()), data, method=METHOD, se=None)
    empty = fit(spec.with_latent(BayesNet()), data, method=METHOD, se=None)
    assert empty.loglik == pytest.approx(independent.loglik, abs=1e-6)
    assert empty.n_params == independent.n_params
    saturated = fit(spec, data, method=METHOD, se=None)
    complete = fit(spec.with_latent(BayesNet(COMPLETE)), data, method=METHOD, se=None)
    assert complete.loglik == pytest.approx(saturated.loglik, abs=1e-6)
    assert complete.n_params == saturated.n_params
    assert np.allclose(complete.class_probs, saturated.class_probs, atol=1e-5)


def test_hierarchy_with_complete_dag_is_the_restricted_saturated_model(chain_data):
    spec, data = chain_data
    hierarchy = [("A1", "A2"), ("A2", "A3")]
    saturated = fit(spec.with_hierarchy(hierarchy), data, method=METHOD, se=None)
    network = fit(
        spec.with_latent(BayesNet(COMPLETE)).with_hierarchy(hierarchy),
        data,
        method=METHOD,
        se=None,
    )
    assert network.loglik == pytest.approx(saturated.loglik, abs=1e-6)
    assert network.n_params == saturated.n_params
    # Fixed at 0: A2 without A1, A3 without A2; A3 given A1=0, A2=1 is never permitted.
    assert network.latent["param"].tolist() == ["A1", "A2|A1=1", "A3|A1=1,A2=1"]


def test_m_step_is_the_maximum_of_the_expected_log_likelihood():
    spec = Model.uniform(DINA(), q_matrix=_q(3)).with_latent(BayesNet([("A1", "A3"), ("A2", "A3")]))
    design = compile_design(spec)
    x = np.zeros((1, len(spec.item_names)))
    problem = build_problem(design, x, np.ones_like(x))
    rng = np.random.default_rng(0)
    means = jnp.asarray(rng.dirichlet(np.ones(8)))
    start = jnp.asarray(rng.normal(size=len(design.latent_param_names)))
    params = _core._m_step_latent("bayes_net", start, means, problem, n_newton=0)

    def expected(candidate):
        return jnp.sum(means * _core.latent_log_probs("bayes_net", candidate, problem))

    assert np.abs(np.asarray(jax.grad(expected)(params))).max() < 1e-12
    assert float(jnp.exp(_core.latent_log_probs("bayes_net", params, problem)).sum()) == (
        pytest.approx(1.0, abs=1e-14)
    )
    # A random perturbation never does better.
    for _ in range(5):
        assert expected(params) >= expected(params + 0.1 * rng.normal(size=params.shape))


def test_reported_table_and_diagnostics(chain_data):
    spec, data = chain_data
    result = fit(spec.with_latent(BayesNet(CHAIN)), data, method=METHOD)
    latent = result.latent
    assert latent["param"].tolist() == ["A1", "A2|A1=0", "A2|A1=1", "A3|A2=0", "A3|A2=1"]
    assert ((latent["estimate"] > 0) & (latent["estimate"] < 1)).all()
    # Delta method from the logit scale of free_parameters.
    raw = result.free_parameters
    is_latent = (raw["block"] == "latent").to_numpy()
    logits = raw[is_latent]["estimate"].to_numpy()
    p = 1 / (1 + np.exp(-logits))
    assert np.allclose(latent["estimate"], p)
    assert np.allclose(latent["se"], p * (1 - p) * np.sqrt(np.diag(result.vcov)[is_latent]))
    truth = np.array([0.6, 0.15, 0.8, 0.2, 0.7])
    assert ((latent["estimate"] - truth).abs() / latent["se"] < 4).all()
    # The DAG nests in the saturated model: 2 fewer parameters.
    saturated = fit(spec, data, method=METHOD)
    test = lr_test(result, saturated)
    assert test.loc["full", "df"] == 2
    # Diagnostics that use the class proportions run as for the other structural models.
    result.m2(data)
    result.classification_accuracy(data)
    result.item_fit(data)


def test_groups(chain_data):
    spec, data = chain_data
    network = spec.with_latent(BayesNet(CHAIN))
    grouped = network.with_groups(a=network.latent, b=network.latent)
    group = np.repeat(["a", "b"], len(data) // 2)
    result = fit(grouped, data, group=group, method=METHOD, se=None)
    assert result.latent["group"].tolist() == ["a"] * 5 + ["b"] * 5
    assert result.n_params == fit(network, data, method=METHOD, se=None).n_params + 5


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: BayesNet([("A1", "A1")]), "its own parent"),
        (lambda: BayesNet([("A1", "A2"), ("A1", "A2")]), "must not repeat"),
        (
            lambda: Model.uniform(DINA(), q_matrix=_q(3)).with_latent(
                BayesNet([("A1", "A2"), ("A2", "A3"), ("A3", "A1")])
            ),
            "cycle",
        ),
        (
            lambda: Model.uniform(DINA(), q_matrix=_q(3)).with_latent(BayesNet([("A1", "B")])),
            "Unknown attribute",
        ),
        (
            lambda: (
                Model.uniform(DINA(), q_matrix=_q(3))
                .with_latent(BayesNet([("A2", "A3")]))
                .with_hierarchy([("A1", "A2")])
            ),
            "must be a parent",
        ),
        (
            lambda: Model.uniform(
                GDINA(), q_matrix=[[1, 0], [2, 0], [0, 1]], attribute_levels=(3, 2)
            ).with_latent(BayesNet([("A1", "A2")])),
            "Polytomous attributes",
        ),
    ],
)
def test_invalid_specifications(build, match):
    with pytest.raises(SpecificationError, match=match):
        build()


def test_vb_is_not_available(chain_data):
    spec, data = chain_data
    with pytest.raises(SpecificationError, match="Saturated"):
        fit(spec.with_latent(BayesNet(CHAIN)), data, method=VB())


def test_case_specs_compile():
    for case in CASES:
        assert compile_design(case_spec(case)).latent_kind == "bayes_net"

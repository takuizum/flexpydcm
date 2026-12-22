"""The saturated polytomous-attribute CDM (sp-CDM; de la Torre, Qiu & Santos, 2025).

R has no implementation of the sp-CDM and the data of the paper's example are not public, so
the model is checked without a reference implementation (CONTRIBUTING, "Verifying features
without a reference implementation"):

* reduction: on binary attributes the sp-CDM is the G-DINA model, which agrees with R GDINA
  and CDM (``tests/test_datasets.py`` and others);
* the same model by another route: the G-DINA model over the dummy attributes
  :math:`1\\{\\alpha_k \\ge m\\}` with a linear hierarchy among them, built by the code of
  attribute hierarchies, reaches the same maximum, as do the three links;
* independent computation: the log-likelihood recomputed from the reported parameters by the
  paper's Eq. 1 and enumerating all classes, and the gradient at the estimate;
* recovery of the item probabilities and class proportions in a simulation.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpydcm import DINA, EM, GDINA, SPCDM, VB, Model, fit, simulate
from flexpydcm._data import prepare_groups, prepare_responses
from flexpydcm._design import compile_design, level_columns, level_sets
from flexpydcm.errors import SpecificationError

# Every attribute alone at both levels (they identify the classes), then pairs.
Q = np.array(
    [[1, 0]] * 3
    + [[2, 0]] * 3
    + [[0, 1]] * 3
    + [[0, 2]] * 3
    + [[1, 1], [2, 1], [1, 2], [2, 2], [2, 2], [1, 1]]
)
ITEMS = [f"item{j + 1}" for j in range(len(Q))]
Q_FRAME = pd.DataFrame(Q, index=ITEMS, columns=["A", "B"])
METHOD = EM(tol=1e-10, max_iter=100000, probability_bound=1e-10)


@pytest.fixture(scope="module")
def data():
    spec = Model.uniform(SPCDM(), q_matrix=Q_FRAME, attribute_levels=3)
    return simulate(spec, n_persons=3000, guessing=0.15, slip=0.15, seed=11)


@pytest.fixture(scope="module")
def result(data):
    spec = Model.uniform(SPCDM(), q_matrix=Q_FRAME, attribute_levels=3)
    return fit(spec, data.responses, method=METHOD)


def test_design_follows_eq1():
    """Columns are products of the level indicators I[alpha_k = m]; M^{K*} of them."""
    levels = np.array([[a, b] for a in range(3) for b in range(4)], dtype=float)
    design, effects = level_columns(
        levels, [level_sets(3, 1, "ignore"), level_sets(4, 1, "ignore")]
    )
    assert design.shape == (12, 12)
    assert np.linalg.matrix_rank(design) == 12
    for column, effect in zip(design.T, effects, strict=True):
        expected = np.ones(len(levels))
        for k, m in enumerate(effect):
            if m:
                expected = expected * (levels[:, k] == m)
        assert np.array_equal(column, expected)
    assert effects[:6] == [(0, 0), (1, 0), (2, 0), (0, 1), (0, 2), (0, 3)]


def test_required_level_does_not_matter():
    """q = (1, 2), (1, 1), (2, 1) and (2, 2) give the same saturated item (p. 691)."""
    names = None
    for q in ([1, 2], [1, 1], [2, 1], [2, 2]):
        spec = Model.uniform(SPCDM(), q_matrix=np.array([q, [1, 0]]), attribute_levels=3)
        design = compile_design(spec)
        if names is None:
            names, M = design.param_names, design.M
        assert design.param_names == names
        assert np.array_equal(design.M, M)
    assert names[0] == (
        "intercept",
        "A1=1",
        "A1=2",
        "A2=1",
        "A2=2",
        "A1=1:A2=1",
        "A1=1:A2=2",
        "A1=2:A2=1",
        "A1=2:A2=2",
    )
    assert names[1] == ("intercept", "A1=1", "A1=2")


def test_mixed_levels_count_parameters():
    """An item has prod M_k parameters; a binary attribute keeps its plain name."""
    spec = Model.uniform(SPCDM(), q_matrix=np.array([[1, 1], [0, 1]]), attribute_levels=(4, 2))
    design = compile_design(spec)
    assert design.param_names[0] == (
        "intercept",
        "A1=1",
        "A1=2",
        "A1=3",
        "A2",
        "A1=1:A2",
        "A1=2:A2",
        "A1=3:A2",
    )
    assert design.param_names[1] == ("intercept", "A2")


@pytest.mark.parametrize("link", ["identity", "logit"])
def test_binary_attributes_give_the_gdina_model(link):
    q = (Q > 0).astype(int)
    data = simulate(Model.uniform(GDINA(), q_matrix=q), n_persons=1000, seed=12).responses
    gdina = fit(Model.uniform(GDINA(link=link), q_matrix=q), data, method=METHOD)
    spcdm = fit(Model.uniform(SPCDM(link=link), q_matrix=q), data, method=METHOD)
    assert spcdm.loglik == pytest.approx(gdina.loglik, abs=1e-8)
    assert list(spcdm.parameters["param"]) == list(gdina.parameters["param"])
    assert np.allclose(spcdm.parameters["estimate"], gdina.parameters["estimate"], atol=1e-6)
    assert np.allclose(spcdm.parameters["se"], gdina.parameters["se"], atol=1e-6)


def test_links_reach_the_same_maximum(data, result):
    for link in ("logit", "log"):
        spec = Model.uniform(SPCDM(link=link), q_matrix=Q_FRAME, attribute_levels=3)
        other = fit(spec, data.responses, method=METHOD, se=None)
        assert other.loglik == pytest.approx(result.loglik, abs=1e-6)
        assert np.allclose(
            other.item_probabilities["probability"],
            result.item_probabilities["probability"],
            atol=1e-5,
        )


def test_dummy_attributes_with_a_linear_hierarchy(data, result):
    """G-DINA over 1{A >= 1}, 1{A >= 2}, ... with A1 -> A2 is the same model.

    The code of attribute hierarchies drops the parameters that only forbidden classes use,
    which leaves prod M_k per item, the sp-CDM's count.
    """
    dummies = ["A1", "A2", "B1", "B2"]
    q = pd.DataFrame(
        [[int(a > 0), int(a > 0), int(b > 0), int(b > 0)] for a, b in Q],
        index=ITEMS,
        columns=dummies,
    )
    spec = Model.uniform(GDINA(), q_matrix=q).with_hierarchy([("A1", "A2"), ("B1", "B2")])
    dummy = fit(spec, data.responses, method=METHOD, se=None)
    assert dummy.n_params == result.n_params == 12 * 3 + 6 * 9 + 8
    assert dummy.loglik == pytest.approx(result.loglik, abs=1e-6)
    # Class proportions: dummy patterns 0000, 0010, 0011, 1000, ... are levels 00, 01, 02, 10, ...
    proportions = dummy.classes.set_index("pattern")["proportion"]
    levels = [f"{a}{b}" for a in range(3) for b in range(3)]
    dummy_patterns = [
        "".join("1" * int(x) + "0" * (2 - int(x)) for x in pattern) for pattern in levels
    ]
    assert np.allclose(
        proportions[dummy_patterns].to_numpy(), result.classes["proportion"].to_numpy(), atol=1e-5
    )


def test_nests_the_pgdina(data, result):
    """The pG-DINA replaces I[alpha = m] by I[alpha >= q]: a special case, never higher."""
    spec = Model.uniform(GDINA(), q_matrix=Q_FRAME, attribute_levels=3)
    pgdina = fit(spec, data.responses, method=METHOD, se=None)
    assert pgdina.loglik < result.loglik
    assert pgdina.n_params < result.n_params


def item_probabilities_by_eq1(parameters: pd.DataFrame, patterns: list[str]) -> np.ndarray:
    """P_j(alpha_c) from the reported identity-link parameters by the paper's Eq. 1."""
    attributes = {"A": 0, "B": 1}
    probs = np.zeros((len(ITEMS), len(patterns)))
    for j, item in enumerate(ITEMS):
        rows = parameters[parameters["item"] == item]
        for c, pattern in enumerate(patterns):
            total = 0.0
            for name, estimate in zip(rows["param"], rows["estimate"], strict=True):
                if name == "intercept":
                    total += estimate
                    continue
                effect = [term.split("=") for term in name.split(":")]
                if all(int(pattern[attributes[a]]) == int(m) for a, m in effect):
                    total += estimate
            probs[j, c] = total
    return probs


def test_loglik_by_enumeration(data, result):
    """The log-likelihood recomputed from the parameters, summing over all nine classes."""
    patterns = list(result.classes["pattern"])
    probs = item_probabilities_by_eq1(result.parameters, patterns)
    table = result.item_probabilities.pivot(index="item", columns="pattern", values="probability")
    item_patterns = {
        item: compile_design(result.spec).reduced_labels[j] for j, item in enumerate(ITEMS)
    }
    assert all(len(item_patterns[item]) == table.loc[item].notna().sum() for item in ITEMS)
    x = data.responses[ITEMS].to_numpy(dtype=float)
    weights = result.classes["proportion"].to_numpy()
    likelihood = np.ones((len(x), len(patterns)))
    for j in range(len(ITEMS)):
        likelihood *= np.where(x[:, [j]] == 1, probs[j], 1 - probs[j])
    loglik = np.log(likelihood @ weights).sum()
    assert loglik == pytest.approx(result.loglik, abs=1e-6)


def test_gradient_vanishes(data, result):
    """At the estimate the gradient over the free parameters is zero (an interior maximum)."""
    from flexpydcm import _core
    from flexpydcm._params import FreeParameterization
    from flexpydcm.fit import build_problem

    spec = result.spec
    design = compile_design(spec)
    values, observed, _ = prepare_responses(spec, data.responses)
    problem = build_problem(design, values, observed, prepare_groups(spec, None, values.shape[0]))
    delta = np.zeros(design.mask.shape)
    delta[design.mask] = result.parameters["estimate"].to_numpy()
    probs = result.item_probabilities["probability"]
    assert probs.min() > 1e-4 and probs.max() < 1 - 1e-4  # interior
    latent = np.log(result.class_probs)[None]
    parameterization = FreeParameterization.from_estimates(design, latent)
    theta = parameterization.pack(delta, latent)

    def loglik(point: jax.Array) -> jax.Array:
        return _core.person_logliks(*parameterization.unpack(point, problem), problem, 0.0).sum()

    assert float(np.abs(np.asarray(jax.grad(loglik)(jnp.asarray(theta)))).max()) < 1e-4


def test_recovery():
    """Item probabilities and class proportions come back close to the truth."""
    spec = Model.uniform(SPCDM(), q_matrix=Q_FRAME, attribute_levels=3)
    guessing, slip = 0.15, 0.15
    truth = simulate(spec, n_persons=20000, guessing=guessing, slip=slip, seed=13)
    result = fit(spec, truth.responses, method=METHOD, se=None)
    labels = compile_design(spec).reduced_labels
    errors = []
    for j, item in enumerate(ITEMS):
        rows = result.item_probabilities[result.item_probabilities["item"] == item]
        for label, probability in zip(rows["pattern"], rows["probability"], strict=True):
            share = np.mean([int(level) / 2 for level in label])
            errors.append(probability - (guessing + (1 - slip - guessing) * share))
        assert len(rows) == len(labels[j])
    assert np.abs(errors).max() < 0.05
    assert np.abs(result.classes["proportion"] - 1 / 9).max() < 0.02


def test_mixed_with_other_item_models(data):
    spec = Model.from_items(
        {item: DINA() if j % 3 == 2 else SPCDM() for j, item in enumerate(ITEMS)},
        q_matrix=Q_FRAME,
        attribute_levels=3,
    )
    result = fit(spec, data.responses, method=METHOD, se=None)
    assert result.converged
    structures = compile_design(spec).structures
    n_items = sum((3 ** int((q > 0).sum()) if j % 3 != 2 else 2) for j, q in enumerate(Q))
    assert result.n_params == n_items + 8
    assert len(structures) == len(ITEMS)


def test_link_is_validated():
    with pytest.raises(SpecificationError, match="Unknown link"):
        SPCDM(link="probit")  # type: ignore[arg-type]


def test_unsupported_with_polytomous_attributes(data):
    spec = Model.uniform(SPCDM(), q_matrix=Q_FRAME, attribute_levels=3)
    with pytest.raises(SpecificationError, match="VB does not support polytomous"):
        fit(spec, data.responses, method=VB())
    with pytest.raises(SpecificationError, match="monotone"):
        Model.uniform(SPCDM(monotone=True), q_matrix=Q_FRAME, attribute_levels=3)

"""The fully additive model for polytomous attributes (fA-M) and its variants.

The main-effects special cases of the sp-CDM (de la Torre, Qiu & Santos, 2025, Eqs. 8-10 and
19): the fA-M (identity link), the logit sp-CDM without interactions and the RUM-PA (log
link), each with every level its own effect, or with the required level as a maximum
(max-fA-M) or a minimum (min-fA-M). R has none of them, so they are checked without a
reference implementation (CONTRIBUTING, "Verifying features without a reference
implementation"):

* reduction: on binary attributes the three links are the ACDM, LLM and RRUM, which agree with
  R GDINA and CDM;
* the same model by another route: the additive model over the dummy attributes
  :math:`1\\{\\alpha_k \\ge m\\}` with a linear hierarchy, keeping the dummies the variant
  uses, built by the code of attribute hierarchies;
* nesting: the sp-CDM above, and the additive model of the indicators
  :math:`I[\\alpha_k \\ge q_{jk}]` (the ACDM on polytomous attributes, the paper's pA-CDM)
  below the max- and min-fA-M;
* independent computation: the log-likelihood recomputed from the reported parameters over all
  classes.

Where an estimate is at a probability bound the dummy route can stop lower: it also keeps the
probabilities of the forbidden dummy patterns within the bounds. The data here keep the
estimates inside.
"""

import numpy as np
import pandas as pd
import pytest

from flexpydcm import ACDM, EM, FAM, LLM, RRUM, SPCDM, Model, fit, simulate
from flexpydcm._design import compile_design, level_sets
from flexpydcm.errors import SpecificationError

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
BINARY = {"identity": ACDM, "logit": LLM, "log": RRUM}
RULES = ("ignore", "maximum", "minimum")


def dummy_model(rule: str, link: str) -> Model:
    """The additive model over 1{A >= 1}, 1{A >= 2}, ... with A1 -> A2, B1 -> B2."""
    rows = []
    for q in Q:
        row = []
        for required in q:
            kept = {m for s in level_sets(3, int(required), rule) for m in s[:1]}
            row += [int(bool(required) and m in kept) for m in (1, 2)]
        rows.append(row)
    q = pd.DataFrame(rows, index=ITEMS, columns=["A1", "A2", "B1", "B2"])
    return Model.uniform(BINARY[link](), q_matrix=q).with_hierarchy([("A1", "A2"), ("B1", "B2")])


def test_level_sets():
    assert level_sets(4, 2, "ignore") == [(1,), (2,), (3,)]
    assert level_sets(4, 2, "maximum") == [(1,), (2, 3)]
    assert level_sets(4, 2, "minimum") == [(2,), (3,)]
    assert level_sets(4, 1, "maximum") == [(1, 2, 3)]
    assert level_sets(2, 1, "maximum") == level_sets(2, 1, "minimum") == [(1,)]


@pytest.mark.parametrize(
    ("rule", "names"),
    [
        ("ignore", ("intercept", "A=1", "A=2", "B=1", "B=2")),
        ("maximum", ("intercept", "A=1", "A=2", "B>=1")),
        ("minimum", ("intercept", "A=2", "B=1", "B=2")),
    ],
)
def test_parameters(rule, names):
    """K*(M - 1) + 1, sum(q) + 1 and sum(M - q) + 1 parameters (Eqs. 8-10)."""
    spec = Model.uniform(FAM(required_level=rule), q_matrix=Q_FRAME, attribute_levels=3)
    design = compile_design(spec)
    assert design.param_names[ITEMS.index("item14")] == names  # q = (2, 1)
    expected = {
        "ignore": lambda q: (q > 0).sum() * 2 + 1,
        "maximum": lambda q: q.sum() + 1,
        "minimum": lambda q: (3 - q[q > 0]).sum() + 1,
    }[rule]
    assert [int(m.sum()) for m in design.mask] == [int(expected(q)) for q in Q]


@pytest.mark.parametrize("link", ["identity", "logit", "log"])
def test_binary_attributes_give_the_binary_additive_models(link):
    q = (Q > 0).astype(int)
    model = BINARY[link]
    data = simulate(Model.uniform(model(), q_matrix=q), n_persons=1000, seed=31).responses
    binary = fit(Model.uniform(model(), q_matrix=q), data, method=METHOD)
    for rule in RULES:
        fam = fit(
            Model.uniform(FAM(link=link, required_level=rule), q_matrix=q), data, method=METHOD
        )
        assert fam.loglik == pytest.approx(binary.loglik, abs=1e-8)
        assert list(fam.parameters["param"]) == list(binary.parameters["param"])
        assert np.allclose(fam.parameters["estimate"], binary.parameters["estimate"], atol=1e-5)


@pytest.fixture(scope="module", params=RULES)
def rule_data(request):
    spec = Model.uniform(FAM(required_level=request.param), q_matrix=Q_FRAME, attribute_levels=3)
    data = simulate(spec, n_persons=3000, guessing=0.15, slip=0.15, seed=32).responses
    return request.param, data


@pytest.mark.parametrize("link", ["identity", "logit"])
def test_dummy_attributes_with_a_linear_hierarchy(rule_data, link):
    rule, data = rule_data
    spec = Model.uniform(FAM(link=link, required_level=rule), q_matrix=Q_FRAME, attribute_levels=3)
    result = fit(spec, data, method=METHOD, se=None)
    dummy = fit(dummy_model(rule, link), data, method=METHOD, se=None)
    assert result.converged
    probs = result.item_probabilities["probability"]
    assert probs.min() > 1e-4 and probs.max() < 1 - 1e-4  # interior
    assert dummy.n_params == result.n_params
    assert dummy.loglik == pytest.approx(result.loglik, abs=1e-6)


def test_nesting(rule_data):
    """pA-CDM <= max-/min-fA-M <= fA-M <= sp-CDM."""
    rule, data = rule_data
    logliks = {}
    for name, model in [
        ("pa_cdm", ACDM()),
        ("fam", FAM(required_level=rule)),
        ("full", FAM()),
        ("spcdm", SPCDM()),
    ]:
        spec = Model.uniform(model, q_matrix=Q_FRAME, attribute_levels=3)
        logliks[name] = fit(spec, data, method=METHOD, se=None).loglik
    assert logliks["pa_cdm"] <= logliks["fam"] + 1e-6
    assert logliks["fam"] <= logliks["full"] + 1e-6
    assert logliks["full"] <= logliks["spcdm"] + 1e-6


def probabilities_by_eq(parameters: pd.DataFrame, patterns: list[str]) -> np.ndarray:
    """P_j(alpha_c) from identity-link parameters named A=m or A>=m."""
    position = {"A": 0, "B": 1}
    probs = np.zeros((len(ITEMS), len(patterns)))
    for j, item in enumerate(ITEMS):
        rows = parameters[parameters["item"] == item]
        for c, pattern in enumerate(patterns):
            for name, estimate in zip(rows["param"], rows["estimate"], strict=True):
                if name == "intercept":
                    probs[j, c] += estimate
                elif ">=" in name:
                    attribute, level = name.split(">=")
                    probs[j, c] += estimate * (int(pattern[position[attribute]]) >= int(level))
                else:
                    attribute, level = name.split("=")
                    probs[j, c] += estimate * (int(pattern[position[attribute]]) == int(level))
    return probs


def test_loglik_by_enumeration(rule_data):
    rule, data = rule_data
    spec = Model.uniform(FAM(required_level=rule), q_matrix=Q_FRAME, attribute_levels=3)
    result = fit(spec, data, method=METHOD)
    patterns = list(result.classes["pattern"])
    probs = probabilities_by_eq(result.parameters, patterns)
    x = data[ITEMS].to_numpy(dtype=float)
    likelihood = np.ones((len(x), len(patterns)))
    for j in range(len(ITEMS)):
        likelihood *= np.where(x[:, [j]] == 1, probs[j], 1 - probs[j])
    loglik = np.log(likelihood @ result.classes["proportion"].to_numpy()).sum()
    assert loglik == pytest.approx(result.loglik, abs=1e-6)


def test_invalid_options():
    with pytest.raises(SpecificationError, match="Unknown link"):
        FAM(link="probit")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="Unknown required_level"):
        FAM(required_level="at_least")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError, match="monotone"):
        FAM(monotone=True)

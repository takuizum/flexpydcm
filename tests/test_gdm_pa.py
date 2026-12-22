"""The GDM for polytomous attributes (GDM-PA; de la Torre, Qiu & Santos, 2025, Eqs. 12-14).

``GDM(required_level="maximum")``: logit P = delta_0 + sum_k delta_k min(q_jk, alpha_k). R's
CDM ``gdm`` multiplies the levels by the Q-matrix entries instead of capping them, so the model
is checked without a reference implementation (CONTRIBUTING, "Verifying features without a
reference implementation"):

* reduction: with every required level at the highest level it is the GDM (checked against
  CDM in ``tests/test_polytomous.py``); with every required level 1 it is the LLM of the
  indicators 1{alpha_k >= 1} and the max-fA-M with the logit link;
* nesting: below the max-fA-M with the logit link (an effect for every level up to q);
* independent computation: the log-likelihood recomputed from the reported parameters over all
  classes, and the gradient at the estimate.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from flexpydcm import EM, FAM, GDM, LLM, Model, fit, simulate
from flexpydcm._data import prepare_groups, prepare_responses
from flexpydcm._design import compile_design
from flexpydcm.errors import SpecificationError

LEVELS = 4  # levels 0..3, so that q = 1, 2 cap and q = 3 does not
Q = np.array(
    [[1, 0], [2, 0], [3, 0], [0, 1], [0, 2], [0, 3]] * 2
    + [[1, 1], [2, 1], [1, 2], [3, 2], [2, 3], [3, 3]]
)
ITEMS = [f"item{j + 1}" for j in range(len(Q))]
Q_FRAME = pd.DataFrame(Q, index=ITEMS, columns=["A", "B"])
METHOD = EM(tol=1e-10, max_iter=100000, probability_bound=1e-10)


def gdm_pa(q=Q_FRAME):
    return Model.uniform(GDM(required_level="maximum"), q_matrix=q, attribute_levels=LEVELS)


@pytest.fixture(scope="module")
def data():
    return simulate(gdm_pa(), n_persons=4000, guessing=0.15, slip=0.15, seed=41).responses


@pytest.fixture(scope="module")
def result(data):
    return fit(gdm_pa(), data, method=METHOD)


def test_parameters():
    design = compile_design(gdm_pa())
    names = dict(zip(ITEMS, design.param_names, strict=True))
    assert names["item1"] == ("intercept", "min(A,1)")
    assert names["item3"] == ("intercept", "A")
    assert names["item14"] == ("intercept", "min(A,2)", "min(B,1)")
    assert names["item18"] == ("intercept", "A", "B")
    assert [int(m.sum()) for m in design.mask] == [int((q > 0).sum()) + 1 for q in Q]
    # The effect multiplies min(q, alpha): the column of item 2 (q = 2) over the levels of A.
    item2 = design.M[1, :, 1]
    assert [item2[design.patterns[:, 0] == a].max() for a in range(LEVELS)] == [0, 1, 2, 2]


def test_highest_required_level_is_the_gdm(data):
    q = np.where(Q > 0, LEVELS - 1, 0)
    pa = fit(gdm_pa(q), data, method=METHOD, se=None)
    gdm = fit(
        Model.uniform(GDM(), q_matrix=q, attribute_levels=LEVELS), data, method=METHOD, se=None
    )
    assert pa.loglik == pytest.approx(gdm.loglik, abs=1e-8)
    assert np.allclose(pa.parameters["estimate"], gdm.parameters["estimate"], atol=1e-6)


def test_required_level_one_is_the_llm_of_mastery(data):
    q = (Q > 0).astype(int)
    pa = fit(gdm_pa(q), data, method=METHOD, se=None)
    for model in (LLM(), FAM(link="logit", required_level="maximum")):
        spec = Model.uniform(model, q_matrix=q, attribute_levels=LEVELS)
        other = fit(spec, data, method=METHOD, se=None)  # levels 2 and 3 are not told apart
        assert pa.loglik == pytest.approx(other.loglik, abs=1e-6)


def test_below_the_max_fam(data, result):
    spec = Model.uniform(
        FAM(link="logit", required_level="maximum"), q_matrix=Q_FRAME, attribute_levels=LEVELS
    )
    fam = fit(spec, data, method=METHOD, se=None)
    assert result.n_params < fam.n_params
    assert result.loglik <= fam.loglik + 1e-6


def test_loglik_by_enumeration(data, result):
    patterns = list(result.classes["pattern"])
    position = {"A": 0, "B": 1}
    logits = np.zeros((len(ITEMS), len(patterns)))
    for j, item in enumerate(ITEMS):
        rows = result.parameters[result.parameters["item"] == item]
        for name, estimate in zip(rows["param"], rows["estimate"], strict=True):
            if name == "intercept":
                logits[j] += estimate
                continue
            attribute = name.removeprefix("min(").split(",")[0].rstrip(")")
            cap = LEVELS - 1 if "," not in name else int(name.split(",")[1].rstrip(")"))
            levels = np.array([int(p[position[attribute]]) for p in patterns])
            logits[j] += estimate * np.minimum(levels, cap)
    probs = 1 / (1 + np.exp(-logits))
    x = data[ITEMS].to_numpy(dtype=float)
    likelihood = np.ones((len(x), len(patterns)))
    for j in range(len(ITEMS)):
        likelihood *= np.where(x[:, [j]] == 1, probs[j], 1 - probs[j])
    loglik = np.log(likelihood @ result.classes["proportion"].to_numpy()).sum()
    assert loglik == pytest.approx(result.loglik, abs=1e-6)


def test_gradient_vanishes(data, result):
    from flexpydcm import _core
    from flexpydcm._params import FreeParameterization
    from flexpydcm.fit import build_problem

    spec = result.spec
    design = compile_design(spec)
    values, observed, _ = prepare_responses(spec, data)
    problem = build_problem(design, values, observed, prepare_groups(spec, None, values.shape[0]))
    delta = np.zeros(design.mask.shape)
    delta[design.mask] = result.parameters["estimate"].to_numpy()
    latent = np.log(result.class_probs)[None]
    parameterization = FreeParameterization.from_estimates(design, latent)
    theta = parameterization.pack(delta, latent)

    def loglik(point: jax.Array) -> jax.Array:
        return _core.person_logliks(*parameterization.unpack(point, problem), problem, 0.0).sum()

    assert float(np.abs(np.asarray(jax.grad(loglik)(jnp.asarray(theta)))).max()) < 1e-4


def test_invalid_required_level():
    with pytest.raises(SpecificationError, match="Unknown required_level"):
        GDM(required_level="minimum")  # type: ignore[arg-type]

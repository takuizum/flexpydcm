import numpy as np
import pandas as pd
import pytest

from flexpydcm import ACDM, DINA, DINO, EM, GDINA, VB, BetaPrior, Model, fit
from flexpydcm._design import compile_design
from flexpydcm.errors import SpecificationError


def test_uniform_default_names(q_matrix):
    spec = Model.uniform(GDINA(), q_matrix=q_matrix)
    assert spec.item_names[:2] == ("item1", "item2")
    assert spec.attribute_names == ("A1", "A2", "A3")
    assert (spec.n_items, spec.n_attributes, spec.n_classes) == (14, 3, 8)


def test_names_from_dataframe_and_from_items():
    q = pd.DataFrame([[1, 0], [0, 1], [1, 1]], index=["a", "b", "c"], columns=["add", "sub"])
    spec = Model.from_items({"c": DINO(), "a": DINA(), "b": ACDM()}, q_matrix=q)
    assert spec.item_names == ("c", "a", "b")
    assert spec.q_matrix.tolist() == [[1, 1], [1, 0], [0, 1]]
    assert compile_design(spec).param_names[0] == ("intercept", "add|sub")


def test_design_shapes(q_matrix):
    design = compile_design(Model.uniform(GDINA(), q_matrix=q_matrix))
    assert design.M.shape == (14, 8, 8)
    assert design.mask.sum(axis=1).tolist() == [2] * 6 + [4] * 6 + [8] * 2
    assert design.param_names[6] == ("intercept", "A1", "A2", "A1:A2")
    assert compile_design(Model.uniform(DINA(), q_matrix=q_matrix)).mask.sum() == 28
    additive = compile_design(Model.uniform(ACDM(), q_matrix=q_matrix))
    assert additive.mask.sum(axis=1).tolist() == [2] * 6 + [3] * 6 + [4] * 2


@pytest.mark.parametrize(
    "build",
    [
        lambda: Model.uniform(GDINA(), q_matrix=[[1, 0], [0, 0]]),
        lambda: Model.uniform(GDINA(), q_matrix=[[1, 2]]),
        lambda: Model.uniform(GDINA(), q_matrix=[[1, 0], [0, 1]], items=["a", "a"]),
        lambda: Model.uniform("GDINA", q_matrix=[[1, 0]]),
        lambda: GDINA(link="probit"),
        lambda: EM(tol=0),
        lambda: VB(max_iter=0),
        lambda: BetaPrior(a=0),
    ],
)
def test_invalid_specifications(build):
    with pytest.raises(SpecificationError):
        build()


def test_attribute_no_item_requires(q_matrix):
    q = np.asarray(q_matrix).copy()
    q[:, 2] = 0
    q[q.sum(axis=1) == 0, 0] = 1
    with pytest.raises(SpecificationError, match="no item requires A3"):
        Model.uniform(GDINA(), q_matrix=q)


def test_invalid_data(q_matrix):
    spec = Model.uniform(DINA(), q_matrix=q_matrix)
    with pytest.raises(SpecificationError):
        fit(spec, np.zeros((10, 3)))
    with pytest.raises(SpecificationError):
        fit(spec, np.full((10, 14), 2.0))
    with pytest.raises(SpecificationError):
        fit(spec, pd.DataFrame(np.zeros((10, 14))))  # wrong column names
    with pytest.raises(SpecificationError):
        fit(spec, np.zeros((10, 14)), se="oakes")

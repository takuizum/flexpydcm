"""Members of FitResult that the results of other methods and models lack (#184)."""

from __future__ import annotations

import copy
import dataclasses
import pickle
import re

import numpy as np
import pytest

from flexpydcm import (
    DINA,
    EM,
    VB,
    FitResult,
    LogitVBFitResult,
    Model,
    UtilityVBFitResult,
    VBFitResult,
    fit,
    plotting,
    simulate,
)
from flexpydcm._longitudinal import LongitudinalFitResult, LongitudinalVBFitResult
from flexpydcm._multilevel import MultilevelFitResult
from flexpydcm.errors import SpecificationError, UnsupportedResultError

Q = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1]])
RESULTS = [
    VBFitResult,
    UtilityVBFitResult,
    LogitVBFitResult,
    LongitudinalFitResult,
    LongitudinalVBFitResult,
    MultilevelFitResult,
]


def members(cls: type) -> set[str]:
    names = set(dir(cls)) | {f.name for f in dataclasses.fields(cls)}
    return {name for name in names if not name.startswith("_")}


@pytest.fixture(scope="module")
def spec():
    return Model.uniform(DINA(), q_matrix=Q)


@pytest.fixture(scope="module")
def data(spec):
    return simulate(spec, 200, seed=1).responses


@pytest.fixture(scope="module")
def vb(spec, data):
    return fit(spec, data, method=VB())


@pytest.mark.parametrize("cls", RESULTS)
def test_every_missing_member_is_explained(cls):
    # A method added to FitResult fails here until the other results have it or explain it.
    assert set(cls._unsupported) == members(FitResult) - members(cls)


@pytest.mark.parametrize("cls", RESULTS)
def test_saving_and_loading_are_supported(cls):
    assert {"to_json", "from_json"} <= members(FitResult) & members(cls)
    assert not {"to_json", "from_json"} & set(cls._unsupported)


@pytest.mark.parametrize("cls", RESULTS)
def test_messages(cls):
    result = object.__new__(cls)  # the lookup does not need a fitted result
    for name in cls._unsupported:
        with pytest.raises(UnsupportedResultError, match=f"^{cls.__name__} has no {name}: "):
            getattr(result, name)
        assert not hasattr(result, name)
        assert getattr(result, name, None) is None
        assert name not in dir(result)


@pytest.mark.parametrize("cls", RESULTS)
def test_the_alternatives_exist(cls):
    named = re.compile(r"\b(?:in|by|of|see|and) (\w+)")
    known = members(FitResult) | {name for c in RESULTS for name in members(c)}
    found = set()
    for reason in cls._unsupported.values():
        alternatives = {name for name in named.findall(reason) if name in known}
        assert alternatives <= members(cls), reason
        found |= alternatives
    assert found


def test_the_error_is_a_specification_and_an_attribute_error(vb, data):
    with pytest.raises(SpecificationError, match=r"method=EM\(\)"):
        vb.m2(data)
    with pytest.raises(AttributeError, match="elbo"):
        _ = vb.aic


def test_em_is_not_suggested_where_it_cannot_fit():
    assert not any("method=EM()" in reason for reason in UtilityVBFitResult._unsupported.values())


def test_other_names_keep_the_error_of_python(vb):
    with pytest.raises(AttributeError, match="no attribute 'itemfit'") as error:
        _ = vb.itemfit
    assert not isinstance(error.value, UnsupportedResultError)


def test_an_error_inside_a_property_is_not_hidden(vb):
    class Broken(VBFitResult):
        @property
        def aic(self):
            raise AttributeError("inside the property")

    with pytest.raises(AttributeError, match="inside the property"):
        _ = object.__new__(Broken).aic


def test_copy_and_pickle(vb):
    for other in (copy.copy(vb), copy.deepcopy(vb), pickle.loads(pickle.dumps(vb))):
        assert other.elbo == vb.elbo


def test_figures_keep_their_own_messages(vb, data):
    pytest.importorskip("matplotlib").use("Agg")
    with pytest.raises(SpecificationError, match="plot_item_pair_fit"):
        plotting.plot_item_pair_fit(vb, data)
    with pytest.raises(SpecificationError, match="plot_parameter_ellipses"):
        plotting.plot_parameter_ellipses(vb, "intercept", "A1")


def test_em_results_are_unchanged(spec, data):
    result = fit(spec, data, method=EM(), se=None)
    with pytest.raises(AttributeError, match="no attribute 'elbo'") as error:
        _ = result.elbo
    assert not isinstance(error.value, UnsupportedResultError)

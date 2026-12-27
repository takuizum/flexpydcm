"""User-defined item models: subclasses of ``ItemModel`` behave as the built-in models.

The protocol is two class variables, ``structure`` and ``link`` (docs/guide.md, "Your own item
models"). Each user class below repeats the definition of a built-in one, so every result must
be equal to the built-in's.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import numpy as np
import pandas as pd
import pytest

from flexpydcm import (
    ACDM,
    DINA,
    DINO,
    EM,
    GDINA,
    LLM,
    RRUM,
    VB,
    BetaPrior,
    ItemModel,
    Model,
    Saturated,
    dif_screen,
    fit,
    fix_common_items,
    simulate,
)
from flexpydcm.errors import SpecificationError
from flexpydcm.items import Link, Structure


@dataclass(frozen=True)
class MyDINA(ItemModel):
    structure: ClassVar[Structure] = "conjunctive"
    link: ClassVar[Link] = "identity"


class MyDINO(ItemModel):  # the dataclass decorator is not needed without new fields
    structure: ClassVar[Structure] = "disjunctive"
    link: ClassVar[Link] = "identity"


@dataclass(frozen=True)
class MyGDINA(ItemModel):
    structure: ClassVar[Structure] = "saturated"
    link: Link = "identity"  # type: ignore[misc]


class MyACDM(ItemModel):
    structure: ClassVar[Structure] = "additive"
    link: ClassVar[Link] = "identity"


class MyLLM(ItemModel):
    structure: ClassVar[Structure] = "additive"
    link: ClassVar[Link] = "logit"


class MyRRUM(ItemModel):
    structure: ClassVar[Structure] = "additive"
    link: ClassVar[Link] = "log"


Q = np.array(
    [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 0],
        [1, 0, 1],
        [1, 1, 1],
    ]
)
DATA = simulate(Model.uniform(GDINA(), q_matrix=Q), 600, seed=148).responses
GROUP = np.repeat(["a", "b"], 300)
PAIRS = [(MyDINA(), DINA()), (MyGDINA(), GDINA())]
OTHER_PAIRS = [
    (MyDINO(), DINO()),
    (MyACDM(), ACDM()),
    (MyLLM(), LLM()),
    (MyRRUM(), RRUM()),
    (MyGDINA(link="logit"), GDINA(link="logit")),
]
IDS = ["DINA", "GDINA"]


def assert_same(mine: Any, theirs: Any) -> None:
    """Compare results of any of the shapes the result methods return."""
    if isinstance(theirs, pd.DataFrame):
        pd.testing.assert_frame_equal(mine, theirs)
    elif isinstance(theirs, pd.Series):
        pd.testing.assert_series_equal(mine, theirs)
    elif isinstance(theirs, dict):
        assert mine.keys() == theirs.keys()
        for key in theirs:
            assert_same(mine[key], theirs[key])
    elif isinstance(theirs, tuple):
        assert len(mine) == len(theirs)
        for a, b in zip(mine, theirs, strict=True):
            assert_same(a, b)
    elif hasattr(theirs, "__dataclass_fields__"):
        for key in theirs.__dataclass_fields__:
            assert_same(getattr(mine, key), getattr(theirs, key))
    elif theirs is None or isinstance(theirs, str):
        assert mine == theirs
    else:
        np.testing.assert_allclose(np.asarray(mine), np.asarray(theirs), rtol=1e-10, atol=1e-12)


@pytest.fixture(scope="module", params=PAIRS, ids=IDS)
def fits(request: pytest.FixtureRequest) -> tuple[Any, Any]:
    mine, builtin = request.param
    return tuple(fit(Model.uniform(m, q_matrix=Q), DATA) for m in (mine, builtin))


def check_fit(mine: Any, theirs: Any) -> None:
    assert mine.loglik == pytest.approx(theirs.loglik, abs=1e-10)
    assert mine.n_params == theirs.n_params
    assert_same(mine.parameters, theirs.parameters)
    assert_same(mine.item_probabilities, theirs.item_probabilities)
    assert_same(mine.vcov, theirs.vcov)


def test_estimates_and_standard_errors(fits: tuple[Any, Any]) -> None:
    check_fit(*fits)
    assert np.isfinite(fits[0].parameters["se"]).all()


RESULTS: dict[str, Callable[[Any], Any]] = {
    "score_eap": lambda r: r.score(DATA),
    "score_map": lambda r: r.score(DATA, method="MAP"),
    "score_mle": lambda r: r.score(DATA, method="MLE"),
    "plausible_values": lambda r: r.score(DATA, method="PV", key=jax.random.key(0)),
    "classes": lambda r: r.classes,
    "attributes": lambda r: r.attributes,
    "m2": lambda r: r.m2(DATA),
    "item_fit": lambda r: r.item_fit(DATA),
    "item_pair_fit": lambda r: r.item_pair_fit(DATA),
    "discrimination": lambda r: r.discrimination(),
    "person_fit": lambda r: r.person_fit(DATA),
    "reliability": lambda r: r.reliability(DATA),
    "classification_accuracy": lambda r: r.classification_accuracy(DATA),
    "wald": lambda r: r.wald({"item1.intercept": 1, "item2.intercept": -1}),
    "validate_q_matrix": lambda r: r.validate_q_matrix(DATA),
}


@pytest.mark.parametrize("name", RESULTS)
def test_result_methods(fits: tuple[Any, Any], name: str) -> None:
    mine, theirs = (RESULTS[name](result) for result in fits)
    assert_same(mine, theirs)


@pytest.mark.slow
def test_profile_ci(fits: tuple[Any, Any]) -> None:
    assert_same(*(r.profile_ci(DATA, parameters=["item1.intercept"]) for r in fits))


@pytest.mark.slow
def test_bootstrap(fits: tuple[Any, Any]) -> None:
    mine, theirs = (r.bootstrap(DATA, n_replicates=3, key=jax.random.key(0)) for r in fits)
    assert_same(mine.parameters, theirs.parameters)


@pytest.mark.parametrize(("mine", "builtin"), OTHER_PAIRS)
def test_other_structures_and_links(mine: ItemModel, builtin: ItemModel) -> None:
    check_fit(*(fit(Model.uniform(m, q_matrix=Q), DATA) for m in (mine, builtin)))


@pytest.mark.parametrize(("mine", "builtin"), PAIRS, ids=IDS)
def test_vb(mine: ItemModel, builtin: ItemModel) -> None:
    a, b = (fit(Model.uniform(m, q_matrix=Q), DATA, method=VB()) for m in (mine, builtin))
    assert_same(a.parameters, b.parameters)
    assert_same(a.score(DATA), b.score(DATA))


def test_monotone_and_item_prior() -> None:
    for mine, builtin in [
        (MyDINA(monotone=True), DINA(monotone=True)),
        (MyGDINA(monotone=True), GDINA(monotone=True)),
    ]:
        check_fit(*(fit(Model.uniform(m, q_matrix=Q), DATA) for m in (mine, builtin)))
    a, b = (
        fit(Model.uniform(m, q_matrix=Q), DATA, method=EM(item_prior=BetaPrior(2.0, 2.0)))
        for m in (MyDINA(), DINA())
    )
    check_fit(a, b)


def test_tests_of_reduced_models(fits: tuple[Any, Any]) -> None:
    """``item_model_tests`` needs a saturated fit and takes user models as candidates."""
    mine, theirs = fits
    if theirs.spec.items[0][1] != GDINA():
        for result in fits:
            released = result.lagrange(DATA, release="item_model")
            assert len(released) > 0
        assert_same(*(r.lagrange(DATA, release="item_model") for r in fits))
        return
    table = mine.item_model_tests(models=[MyDINA()])
    expected = theirs.item_model_tests(models=[DINA()])
    assert set(table["model"]) == {"MyDINA"}
    assert_same(table.drop(columns="model"), expected.drop(columns="model"))


def test_groups_and_dif() -> None:
    a, b = (
        fit(
            Model.uniform(m, q_matrix=Q).with_groups(a=Saturated(), b=Saturated()),
            DATA,
            group=GROUP,
        )
        for m in (MyGDINA(), GDINA())
    )
    check_fit(a, b)
    assert_same(*(r.dif(DATA, group=GROUP, items=["item7"]) for r in (a, b)))


def test_longitudinal() -> None:
    specs = [Model.uniform(m, q_matrix=Q).longitudinal(times=2) for m in (MyDINA(), DINA())]
    data = simulate(specs[1], 300, seed=1).responses
    a, b = (fit(spec, data) for spec in specs)
    assert a.loglik == pytest.approx(b.loglik, abs=1e-10)
    assert_same(a.parameters, b.parameters)


@pytest.mark.parametrize(("mine", "builtin"), PAIRS, ids=IDS)
def test_sampling_weights(mine: ItemModel, builtin: ItemModel) -> None:
    weights = np.random.default_rng(0).uniform(0.5, 2.0, len(DATA))
    a, b = (
        fit(Model.uniform(m, q_matrix=Q), DATA, weights=weights, se="sandwich")
        for m in (mine, builtin)
    )
    check_fit(a, b)
    for result in (a, b):
        with pytest.raises(SpecificationError, match="sampling weights"):
            result.bootstrap(DATA, key=jax.random.key(0))
        with pytest.raises(SpecificationError, match="sampling weights"):
            result.profile_ci(DATA)


def test_dif_screen() -> None:
    a, b = (
        dif_screen(
            Model.uniform(m, q_matrix=Q).with_groups(a=Saturated(), b=Saturated()),
            DATA,
            group=GROUP,
            items=["item1", "item7"],
        )
        for m in (MyGDINA(), GDINA())
    )
    assert_same(a.table, b.table)
    assert a.flagged_items == b.flagged_items
    check_fit(a.fit, b.fit)


@pytest.mark.parametrize(("mine", "builtin"), PAIRS, ids=IDS)
def test_fix_common_items(mine: ItemModel, builtin: ItemModel) -> None:
    common = [f"item{j}" for j in range(1, 7)]
    specs = [Model.uniform(m, q_matrix=Q) for m in (mine, builtin)]
    a, b = (fit(fix_common_items(s, fit(s, DATA), items=common), DATA) for s in specs)
    check_fit(a, b)


def test_to_json_is_refused(fits: tuple[Any, Any]) -> None:
    mine = fits[0]
    name = type(mine.spec.items[0][1]).__name__
    with pytest.raises(SpecificationError, match=f"cannot save a {name}. User-defined"):
        mine.to_json()


class NoStructure(ItemModel):
    link: ClassVar[Link] = "identity"


class BadStructure(ItemModel):
    structure: ClassVar[Any] = "compensatory"
    link: ClassVar[Link] = "identity"


class BadLink(ItemModel):
    structure: ClassVar[Structure] = "conjunctive"
    link: ClassVar[Any] = "probit"


class Grouped(ItemModel):
    structure: ClassVar[Structure] = "grouped"
    link: ClassVar[Link] = "identity"


class LevelsConjunctive(ItemModel):
    structure: ClassVar[Structure] = "conjunctive"
    link: ClassVar[Link] = "identity"
    uses_levels: ClassVar[bool] = True


class LevelEffectsOnly(ItemModel):
    structure: ClassVar[Structure] = "additive"
    link: ClassVar[Link] = "identity"
    level_effects: ClassVar[bool] = True


@pytest.mark.parametrize(
    ("cls", "message"),
    [
        (ItemModel, "must define"),
        (NoStructure, "must define"),
        (BadStructure, "Unknown structure 'compensatory'"),
        (BadLink, "Unknown link 'probit'"),
        (Grouped, "Unknown structure 'grouped'"),
        (LevelsConjunctive, "not supported"),
        (LevelEffectsOnly, "not supported"),
    ],
)
def test_unsupported_definitions(cls: type[ItemModel], message: str) -> None:
    with pytest.raises(SpecificationError, match=message):
        cls()


def test_model_checks_a_subclass_that_skips_post_init() -> None:
    class Skips(BadStructure):
        def __post_init__(self) -> None:
            pass

    with pytest.raises(SpecificationError, match="Unknown structure"):
        Model.uniform(Skips(), q_matrix=Q)


def test_class_instead_of_instance() -> None:
    with pytest.raises(SpecificationError, match="ItemModel instance"):
        Model.uniform(MyDINA, q_matrix=Q)  # type: ignore[arg-type]

"""``FitResult.to_json`` / ``from_json``: a round trip changes no bit, bad files are rejected."""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator
from dataclasses import fields
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_index_equal

import flexpydcm as fd
from flexpydcm import _json, items, latent
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

RNG = np.random.default_rng(5)
ITEMS = [f"q{j}" for j in range(9)]
Q = pd.DataFrame([[1, 0], [0, 1], [1, 1]] * 3, index=ITEMS, columns=["a", "b"])
DATA = pd.DataFrame(RNG.integers(0, 2, size=(150, 9)).astype(float), columns=ITEMS)
DATA.iloc[::13, 4] = np.nan
GROUP = np.where(np.arange(150) % 2 == 0, "x", "y")
COVARIATES = pd.DataFrame({"z": RNG.normal(size=150)})
STEPS = Q.iloc[:4].set_axis(
    pd.MultiIndex.from_tuples([("x", 1), ("x", 2), ("y", 1), ("y", 2)]), axis=0
)
OPTIONS = pd.DataFrame(
    [[0, 0], [1, 0], [1, 1], [0, 0], [0, 1], [1, 1]],
    index=pd.MultiIndex.from_product([["x", "y"], [1, 2, 3]]),
    columns=["a", "b"],
)
QUICK = fd.EM(max_iter=30)
BASE = fd.Model.uniform(fd.GDINA(), q_matrix=Q)


@pytest.fixture(autouse=True)
def _quiet() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexpydcmWarning)
        yield


def variants() -> dict[str, tuple[fd.Model, Any, dict[str, Any]]]:
    """Models that give a FitResult, with their data and the arguments of ``fit``."""
    mc = pd.DataFrame(RNG.integers(1, 4, size=(150, 2)), columns=["x", "y"])
    steps = pd.DataFrame(RNG.integers(0, 3, size=(150, 2)), columns=["x", "y"])
    polytomous = fd.Model.uniform(
        fd.FAM(), q_matrix=[[1, 0], [0, 1], [2, 1]] * 2, attribute_levels=[3, 2]
    )
    priors = fd.EM(
        max_iter=20, item_prior={"q0": fd.BetaPrior(2, 2)}, class_prior=fd.DirichletPrior(2.0)
    )
    return {
        "groups": (
            BASE.with_groups(x=fd.Saturated(), y=fd.Saturated()),
            DATA,
            {"group": GROUP},
        ),
        "tracked_starts": (BASE, DATA, {"method": fd.EM(max_iter=5, n_starts=3, track=True)}),
        "higher_order": (BASE.with_latent(fd.HigherOrder(slopes="equal")), DATA, {}),
        "log_linear": (BASE.with_latent(fd.LogLinear()), DATA, {}),
        "bayes_net": (BASE.with_latent(fd.BayesNet([("a", "b")])), DATA, {}),
        "tetrachoric": (BASE.with_latent(fd.Tetrachoric()), DATA, {}),
        "hierarchy": (BASE.with_hierarchy([("a", "b")]), DATA, {}),
        "fixed": (BASE.fix(item="q0", intercept=0.2), DATA, {}),
        "covariates": (BASE.with_covariates(["z"]), DATA, {"covariates": COVARIATES}),
        "mixture": (BASE.with_mixture(2), DATA, {}),
        "priors": (fd.Model.uniform(fd.DINA(), q_matrix=Q), DATA, {"method": priors}),
        "fixed_mastery": (
            BASE,
            DATA,
            {"method": fd.EM(max_iter=20, fixed_mastery={"a": 0.5}), "se": None},
        ),
        "sequential": (fd.Model.sequential(fd.GDINA(), q_matrix=STEPS), steps, {}),
        "mc_dina": (fd.Model.mc_dina(q_matrix=OPTIONS), mc, {}),
        "polytomous_attributes": (
            polytomous,
            DATA.iloc[:, :6].set_axis(polytomous.item_names, axis=1),
            {},
        ),
    }


def same(left: Any, right: Any, path: str = "") -> None:
    """Assert that two values are equal to the last bit, with equal types of tables."""
    if isinstance(left, pd.DataFrame):
        assert_frame_equal(left, right, check_exact=True)
    elif isinstance(left, np.ndarray):
        assert left.dtype == right.dtype and left.shape == right.shape, path
        assert left.tobytes() == right.tobytes(), path
    elif isinstance(left, tuple):
        assert len(left) == len(right), path
        for a, b in zip(left, right, strict=True):
            same(a, b, path)
    elif isinstance(left, fd.History):
        for f in fields(left):
            same(getattr(left, f.name), getattr(right, f.name), f"{path}.{f.name}")
    elif isinstance(left, float) and np.isnan(left):
        assert np.isnan(right), path
    else:
        assert left == right, path


def round_trip(result: fd.FitResult) -> fd.FitResult:
    text = result.to_json()
    loaded = fd.FitResult.from_json(text)
    assert loaded.to_json() == text
    for name in _json.RESULTS["FitResult"].stored:
        if name not in ("spec", "_method"):
            same(getattr(result, name), getattr(loaded, name), name)
    assert loaded.spec.item_names == result.spec.item_names
    np.testing.assert_array_equal(loaded.spec.q_matrix, result.spec.q_matrix)
    return loaded


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(n, marks=pytest.mark.slow) if n in ("higher_order", "tetrachoric") else n
        for n in variants()
    ],
)
def test_round_trip_of_every_kind_of_fit(name: str) -> None:
    spec, data, options = variants()[name]
    options = {"method": QUICK, **options}
    result = fd.fit(spec, data, **options)
    loaded = round_trip(result)
    scoring = {k: v for k, v in options.items() if k in ("group", "covariates")}
    same(result.score(data, **scoring), loaded.score(data, **scoring))
    same(result.item_probabilities, loaded.item_probabilities)
    assert result.summary() == loaded.summary()
    assert (result.n_params, result.aic, result.bic) == (loaded.n_params, loaded.aic, loaded.bic)


@pytest.mark.slow
def test_diagnostics_give_the_same_values(tmp_path: Path) -> None:
    result = fd.fit(BASE, DATA, method=fd.EM(max_iter=100, track=True))
    path = tmp_path / "fit.json"
    text = result.to_json(path, indent=2)
    assert path.read_text(encoding="utf-8") == text
    loaded = fd.FitResult.from_json(path)
    same(result.history, loaded.history)
    for name in ("score", "m2", "item_fit", "item_pair_fit", "person_fit", "reliability"):
        same(getattr(result, name)(DATA), getattr(loaded, name)(DATA))
    same(result.score(DATA, method="MLE"), loaded.score(DATA, method="MLE"))
    key = jax.random.key(1)
    same(result.score(DATA, method="PV", key=key), loaded.score(DATA, method="PV", key=key))
    same(result.discrimination(), loaded.discrimination())
    name = result.free_parameter_names()[1]
    hypothesis = {name: 1}
    same(result.wald(hypothesis), loaded.wald(hypothesis))
    same(result.category_probs, loaded.category_probs)
    same(result.parameter_table(), loaded.parameter_table())
    same(
        result.classification_accuracy(DATA).attributes,
        loaded.classification_accuracy(DATA).attributes,
    )
    same(result.validate_q_matrix(DATA).pvaf, loaded.validate_q_matrix(DATA).pvaf)
    # these fit the model again from the loaded specification and settings
    same(result.item_model_tests(DATA, test="lr"), loaded.item_model_tests(DATA, test="lr"))


@pytest.mark.slow
def test_methods_that_refit_or_use_covariates() -> None:
    model = BASE.with_covariates(["z"])
    result = fd.fit(model, DATA, covariates=COVARIATES, method=QUICK)
    loaded = round_trip(result)
    same(result.prior_class_probs(COVARIATES), loaded.prior_class_probs(COVARIATES))
    groups = BASE.with_groups(x=fd.Saturated(), y=fd.Saturated())
    result = fd.fit(groups, DATA, group=GROUP, method=QUICK)
    loaded = round_trip(result)
    same(result.dif(DATA, group=GROUP), loaded.dif(DATA, group=GROUP))


def test_init_is_not_stored() -> None:
    first = fd.fit(BASE, DATA, method=QUICK)
    second = fd.fit(BASE, DATA, method=fd.EM(max_iter=30, init=first))
    loaded = round_trip(second)
    assert loaded._method.init is None and second._method.init is first


@pytest.mark.parametrize("zeros", [False, True], ids=["positive", "with_zeros"])
def test_sampling_weights(zeros: bool) -> None:
    weights = np.random.default_rng(3).uniform(0.3, 3.0, len(DATA))
    if zeros:  # these rows are not estimated from, but keep their posterior
        weights[::7] = 0.0
    groups = BASE.with_groups(x=fd.Saturated(), y=fd.Saturated())
    result = fd.fit(groups, DATA, group=GROUP, weights=weights, method=QUICK, se="sandwich")
    loaded = round_trip(result)
    assert loaded.is_weighted and len(loaded.posterior) == len(DATA)
    assert (result.n_persons, result.bic) == (loaded.n_persons, loaded.bic)
    assert result.summary() == loaded.summary()
    same(result.score(DATA, group=GROUP), loaded.score(DATA, group=GROUP))
    same(result.dif(DATA, group=GROUP), loaded.dif(DATA, group=GROUP))  # refits with the weights
    with pytest.raises(SpecificationError, match="sampling weights"):
        loaded.m2(DATA)


def test_bad_weights_are_rejected() -> None:
    weights = np.full(len(DATA), 2.0)
    result = fd.fit(BASE, DATA, weights=weights, method=fd.EM(max_iter=2), se=None)
    raw = json.loads(result.to_json())
    raw["result"]["_weights"]["data"][0] = 0.0
    with pytest.raises(SpecificationError, match="sampling weights"):
        fd.FitResult.from_json(json.dumps(raw))


def test_table_constraints_and_fixed_mastery() -> None:
    model = fd.Model.uniform(fd.DINA(), q_matrix=Q)
    table = model.parameter_table()
    table.loc["q0.intercept", ["value", "free", "free_id"]] = [0.15, False, -1]
    table.loc["q1.intercept", "free_id"] = table.loc["q2.intercept", "free_id"]
    method = fd.EM(max_iter=20, fixed_mastery={"a": 0.5})
    result = fd.fit(model, DATA, table=table, method=method, se=None)  # none with fixed_mastery
    assert result.spec.constrained_items and result._n_fixed_latent == 1
    loaded = round_trip(result)
    assert loaded.spec.constrained_items == result.spec.constrained_items
    assert (loaded._n_fixed_latent, loaded.n_params) == (1, result.n_params)
    assert loaded.free_parameter_names() == result.free_parameter_names()
    same(result.parameter_table(), loaded.parameter_table())


def test_floats_keep_every_bit() -> None:
    values = np.array([0.1 + 0.2, -0.0, 5e-324, 1.7976931348623157e308, np.nan, np.inf, -np.inf])
    frame = pd.DataFrame({"x": values, "s": pd.Series(["a", None, "b", "c", "d", "e", "f"])})
    text = json.dumps([_json._encode(values), _json._encode(frame)], allow_nan=False)
    array, table = json.loads(text)
    same(values, _json._decode(array))
    same(frame, _json._decode(table))


def saved() -> dict[str, Any]:
    return json.loads(fd.fit(BASE, DATA, method=fd.EM(max_iter=2)).to_json())


def _set(*path: Any) -> Any:
    *keys, value = path

    def change(raw: dict[str, Any]) -> None:
        for key in keys[:-1]:
            raw = raw[key]
        raw[keys[-1]] = value

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_set("format", "flexpyirt.FitResult"), "Not a FitResult"),
        (_set("schema_version", 0), "Fit the model again"),
        (_set("schema_version", 99), "Upgrade flexpydcm"),
        (_set("extra", 1), "unknown keys"),
        (_set("result", "weights", 1), "unknown keys"),
        (lambda raw: raw["result"].pop("loglik"), "missing keys"),
        (_set("result", "spec", "fields", "shiny", 1), "unknown keys"),
        (lambda raw: raw["result"]["spec"]["fields"].pop("latent"), "missing keys"),
        (_set("result", "_method", "type", "system"), "unknown type"),
        (_set("result", "_delta", "array", "object"), "dtype"),
        (_set("result", "item_class_probs", "data", 0, "x"), "array"),
        (_set("result", "item_class_probs", "shape", [1, 1]), "Invalid FitResult JSON"),
        (_set("result", "posterior", "shape", [4, 150]), "posterior has shape"),
        (_set("result", "parameters", "frame", "length", 1), "Invalid FitResult JSON"),
        (_set("result", "vcov", 3), "vcov"),
    ],
)
def test_bad_files_are_rejected(change: Any, message: str) -> None:
    raw = saved()
    change(raw)
    with pytest.raises(SpecificationError, match=message):
        fd.FitResult.from_json(json.dumps(raw))


@pytest.mark.parametrize(
    "text",
    ["{", '{"format": NaN}', '{"format": 1, "format": 1}', "{}"],
    ids=["truncated", "constant", "duplicate", "empty"],
)
def test_broken_json_is_rejected(text: str) -> None:
    with pytest.raises(SpecificationError):
        fd.FitResult.from_json(text)


def test_bad_arguments() -> None:
    result = fd.fit(BASE, DATA, method=fd.EM(max_iter=2))
    with pytest.raises(SpecificationError, match="indent"):
        result.to_json(indent=-1)
    with pytest.raises(FileNotFoundError):
        fd.FitResult.from_json("no-such-file.json")


def test_user_item_models_cannot_be_saved() -> None:
    class Mine(fd.DINA):
        pass

    result = fd.fit(fd.Model.uniform(Mine(), q_matrix=Q), DATA, method=fd.EM(max_iter=2))
    with pytest.raises(SpecificationError, match="cannot save a Mine"):
        result.to_json()


def vb_variants() -> dict[str, tuple[fd.Model, Any, dict[str, Any]]]:
    """Models that give a VBFitResult, a UtilityVBFitResult or a LogitVBFitResult."""
    mc = pd.DataFrame(RNG.integers(1, 4, size=(150, 2)), columns=["x", "y"])
    options = pd.DataFrame(
        [[1, 0], [0, 0], [0, 0], [0, 0], [0, 1], [0, 0]], index=OPTIONS.index, columns=["a", "b"]
    )
    groups = BASE.with_groups(x=fd.Saturated(), y=fd.Saturated())
    return {
        "gdina": (BASE, DATA, {}),
        "dina_tracked": (
            fd.Model.uniform(fd.DINA(), q_matrix=Q),
            DATA,
            {"method": fd.VB(max_iter=20, track=True)},
        ),
        "hierarchy": (BASE.with_hierarchy([("a", "b")]), DATA, {}),
        "groups": (groups, DATA, {"group": GROUP}),
        "groups_free_item": (
            groups.free_across_groups(items=["q0"]),
            DATA,
            {"group": GROUP},
        ),
        "mc_dina": (fd.Model.mc_dina(q_matrix=OPTIONS), mc, {}),
        "mc_rdina": (fd.Model.mc_rdina(q_matrix=options), mc, {}),
        "llm": (fd.Model.uniform(fd.LLM(), q_matrix=Q), DATA, {}),
        "lcdm": (
            fd.Model.uniform(fd.GDINA(link="logit"), q_matrix=Q),
            DATA,
            {"method": fd.VB(max_iter=20, logit_prior="normal")},
        ),
    }


@pytest.mark.parametrize("name", list(vb_variants()))
def test_round_trip_of_variational_bayes(name: str) -> None:
    spec, data, options = vb_variants()[name]
    options = {"method": fd.VB(max_iter=20), **options}
    result: Any = fd.fit(spec, data, **options)
    cls = type(result)
    others = {"mc_rdina": fd.UtilityVBFitResult, "llm": fd.LogitVBFitResult}
    others["lcdm"] = fd.LogitVBFitResult
    assert cls is others.get(name, fd.VBFitResult)
    text = result.to_json()
    loaded = cls.from_json(text)
    assert loaded.to_json() == text
    for field in _json.RESULTS[cls.__name__].stored:
        if field != "spec":
            same(getattr(result, field), getattr(loaded, field), field)
    scoring = {k: v for k, v in options.items() if k == "group"}
    same(result.score(data, **scoring), loaded.score(data, **scoring))
    same(result.item_probabilities, loaded.item_probabilities)
    same(result.parameters, loaded.parameters)
    same(result.classes, loaded.classes)
    assert result.summary() == loaded.summary()
    if name == "mc_rdina":
        same(result.category_probs, loaded.category_probs)
        same(result.monotonicity, loaded.monotonicity)


@pytest.mark.slow
def test_variational_diagnostics_give_the_same_values() -> None:
    result = fd.fit(BASE, DATA, method=fd.VB())
    loaded = fd.VBFitResult.from_json(result.to_json())
    for name in ("score", "person_fit", "reliability"):
        same(getattr(result, name)(DATA), getattr(loaded, name)(DATA))
    same(
        result.classification_accuracy(DATA).attributes,
        loaded.classification_accuracy(DATA).attributes,
    )
    same(result.discrimination(), loaded.discrimination())


def test_each_class_reads_its_own_files() -> None:
    text = fd.fit(BASE, DATA, method=fd.VB(max_iter=2)).to_json()
    with pytest.raises(SpecificationError, match=r"Not a FitResult.*Use VBFitResult"):
        fd.FitResult.from_json(text)
    raw = json.loads(text)
    raw["result"]["beta_a"]["shape"] = [2, 18]
    with pytest.raises(SpecificationError, match="beta_a has shape"):
        fd.VBFitResult.from_json(json.dumps(raw))


@pytest.mark.parametrize(
    "extra",
    ["hierarchy", "groups", "monotone", "all"],
)
def test_round_trip_of_polytomous_attributes(extra: str) -> None:
    item = fd.GDINA(monotone=extra in ("monotone", "all"))
    spec = fd.Model.uniform(item, q_matrix=[[1, 0], [0, 1], [2, 1]] * 3, attribute_levels=[3, 2])
    data = DATA.set_axis(spec.item_names, axis=1)
    options: dict[str, Any] = {"method": QUICK}
    if extra in ("hierarchy", "all"):
        spec = spec.with_hierarchy([(spec.attribute_names[0], spec.attribute_names[1])])
    if extra in ("groups", "all"):
        spec = spec.with_groups(x=fd.Saturated(), y=fd.Saturated())
        options["group"] = GROUP
    result = fd.fit(spec, data, **options)
    loaded = round_trip(result)
    scoring = {k: v for k, v in options.items() if k == "group"}
    same(result.score(data, **scoring), loaded.score(data, **scoring))


def other_variants() -> dict[str, tuple[Any, Any]]:
    """Fits that give the longitudinal and multilevel results, with their data."""
    wide = pd.DataFrame(
        RNG.integers(0, 2, size=(120, 18)).astype(float),
        columns=[f"{item}_{time}" for time in ("pre", "post") for item in ITEMS],
    )
    longitudinal = BASE.longitudinal(times=("pre", "post"))
    independent = BASE.longitudinal(
        times=("pre", "post"), transitions="independent", no_forgetting=["a"]
    )
    clusters = np.array([f"school{i % 12}" for i in range(150)])
    multilevel = BASE.with_clusters(2)
    logit = multilevel.with_latent(fd.HigherOrder(slopes="equal"))
    em = fd.EM(max_iter=15, track=True)
    return {
        "longitudinal": (longitudinal, {"data": wide, "method": em}),
        "independent_starts": (
            independent,
            {"data": wide, "method": fd.EM(max_iter=10, n_starts=2)},
        ),
        "longitudinal_vb": (
            longitudinal,
            {"data": wide, "method": fd.VB(max_iter=15, track=True)},
        ),
        "multilevel": (
            multilevel,
            {"data": DATA, "cluster": clusters, "method": fd.EM(max_iter=15, n_starts=2)},
        ),
        "multilevel_higher_order": (
            logit,
            {"data": DATA, "cluster": clusters, "method": fd.EM(max_iter=10), "se": None},
        ),
    }


def assert_round_trip(result: Any) -> Any:
    cls = type(result)
    text = result.to_json()
    loaded = cls.from_json(text)
    assert loaded.to_json() == text
    schema = _json.RESULTS[cls.__name__]
    for field in schema.stored:
        left, right = getattr(result, field), getattr(loaded, field)
        if field == "spec":
            assert left.item_names == right.item_names
        elif isinstance(left, pd.Index):
            assert_index_equal(left, right, exact=True)
        else:
            same(left, right, field)
    return loaded


@pytest.mark.parametrize("name", list(other_variants()))
def test_round_trip_of_longitudinal_and_multilevel(name: str) -> None:
    spec, options = other_variants()[name]
    data = options.pop("data")
    result: Any = fd.fit(spec, data, **options)
    loaded = assert_round_trip(result)
    assert result.summary() == loaded.summary()
    same(result.attributes, loaded.attributes)
    same(result.classes, loaded.classes)
    if "longitudinal" in name or "independent" in name:
        same(result.score(data), loaded.score(data))
        same(result.transitions, loaded.transitions)
        if hasattr(result, "elbo"):
            same(result.item_probabilities, loaded.item_probabilities)
    else:
        same(result.scores, loaded.scores)
        assert_frame_equal(result.cluster_membership, loaded.cluster_membership, check_exact=True)


@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(150),
        pd.Index([f"p{i}" for i in range(150)], name="person"),
        pd.Index(np.arange(150) * 3),
    ],
    ids=["range", "names", "numbers"],
)
def test_round_trip_of_mc_sdt(index: pd.Index) -> None:
    data = pd.DataFrame(RNG.integers(1, 5, size=(150, 3)), columns=["x", "y", "z"], index=index)
    data.iloc[::11, 1] = np.nan
    keys = {"x": 1, "y": 2, "z": 3}
    result = fd.fit_mc_sdt(data, keys=keys, method=fd.VB(max_iter=15))
    loaded = assert_round_trip(result)
    assert repr(result) == repr(loaded)
    assert (result.items, result.options) == (loaded.items, loaded.options)
    for name in ("parameters", "option_probs", "abilities", "knowledge"):
        assert_frame_equal(getattr(result, name), getattr(loaded, name), check_exact=True)


def test_labels_that_cannot_be_saved() -> None:
    data = pd.DataFrame(
        RNG.integers(1, 5, size=(20, 2)),
        columns=["x", "y"],
        index=pd.date_range("2026-01-01", periods=20),
    )
    result = fd.fit_mc_sdt(data, keys={"x": 1, "y": 2}, method=fd.VB(max_iter=2))
    with pytest.raises(SpecificationError, match="cannot save labels"):
        result.to_json()


@pytest.mark.parametrize("name", ["longitudinal", "longitudinal_vb", "multilevel"])
def test_wrong_shapes_of_other_results_are_rejected(name: str) -> None:
    spec, options = other_variants()[name]
    result: Any = fd.fit(spec, options.pop("data"), **options)
    raw = json.loads(result.to_json())
    raw["result"]["posterior"]["shape"] = raw["result"]["posterior"]["shape"][::-1]
    with pytest.raises(SpecificationError, match="posterior has shape"):
        type(result).from_json(json.dumps(raw))


def test_the_schema_lists_every_field() -> None:
    """A new field must be listed (and SCHEMA_VERSION increased, see flexpydcm._json)."""
    assert {f.name for f in fields(fd.FitResult)} == set(
        _json.RESULTS["FitResult"].stored + _json.RESULTS["FitResult"].rebuilt
    )
    for cls, stored in _json.SCHEMA_FIELDS.items():
        not_stored = _json._NOT_STORED.get(cls.__name__, ())
        assert {f.name for f in fields(cls)} == set(stored) | set(not_stored), cls.__name__
    classes = [
        cls
        for module, base in ((items, fd.ItemModel), (latent, fd.LatentSpec))
        for cls in vars(module).values()
        if isinstance(cls, type) and issubclass(cls, base) and cls is not base
    ]
    assert set(classes) <= set(_json.SCHEMA_FIELDS)
    for name, schema in _json.RESULTS.items():
        cls = next(c for c in _json.JSONResult.__subclasses__() if c.__name__ == name)
        stored = set(schema.stored + schema.rebuilt) - set(schema.properties)
        assert {f.name for f in fields(cls)} == stored, name

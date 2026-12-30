"""Strict JSON serialization of fitted results (no ``pickle``).

The format is plain RFC 8259 JSON with the top-level keys ``format`` (``"flexpydcm."`` and the
name of the result class), ``schema_version``, ``flexpydcm_version`` and ``result``. Nothing is
executed on loading: only the classes registered in :data:`SCHEMA_FIELDS` are constructed,
through their ordinary constructors.

Values are encoded so that a round trip changes no bit:

* a finite float is a JSON number written by ``repr``; NaN and the infinities are
  ``{"float": "NaN"}`` and so on;
* a tuple is a list, a mapping ``{"map": {...}}``, a registered dataclass
  ``{"type": name, "fields": {...}}``;
* an array is ``{"array": dtype, "shape": [...], "data": [...]}``;
* a DataFrame is ``{"frame": {"columns": [...], "length": n}}`` with the dtype of every column;
* an index of labels is ``{"index": dtype, "name": ..., "values": [...]}``, and a RangeIndex
  ``{"range": [start, stop, step], "name": ...}``.

The stored fields of a result
-----------------------------
:data:`RESULTS` lists for every result class that can be saved the fields that are written and
those built again from them on loading (the design arrays and, for
:class:`~flexpydcm.FitResult`, the free parameterization and the covariate design follow from
the specification; the refit function is :func:`flexpydcm.fit`). ``EM(init=...)`` holds starting
values (possibly another result) and is not stored: it is ``None`` after loading.

Changing the schema
-------------------
Whoever adds, removes or renames a field of a result class in :data:`RESULTS`, or of a class in
:data:`SCHEMA_FIELDS`, must

1. list it in :data:`RESULTS` (or in :data:`SCHEMA_FIELDS`),
2. increase :data:`SCHEMA_VERSION` (shared by all result classes), and
3. either read the older versions by filling in the value the new field had before it existed
   (add the version to :data:`SUPPORTED_SCHEMA_VERSIONS`), or leave them unsupported.

Adding a result class to :data:`RESULTS` does not change the files of the others and needs no
new version.

Saving raises for a field that is not listed and loading raises for an unknown or a missing key,
so a field cannot be dropped silently (``tests/test_json.py`` fails first).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, NoReturn, Self

import numpy as np
import pandas as pd

from flexpydcm import items, latent, method, priors
from flexpydcm._covariates import covariate_design
from flexpydcm._design import Design, compile_design
from flexpydcm._history import History
from flexpydcm._params import FreeParameterization
from flexpydcm._precision import check_x64
from flexpydcm.errors import SpecificationError
from flexpydcm.model import Model

__all__ = ["SCHEMA_VERSION", "JSONResult", "dump_result", "load_result"]

SCHEMA_VERSION = 2
"""Schema version written by :func:`dump_result`."""
SUPPORTED_SCHEMA_VERSIONS = frozenset({1, 2})
"""Schema versions read by :func:`load_result`. Version 1 lacks ``Model.ability_reference``."""

_BASE_STORED = (
    "spec",
    "item_class_probs",
    "class_probs",
    "posterior",
    "n_persons",
    "n_iter",
    "converged",
    "history",
    "_expected_logs",
    "_weights",
)
_EM_STORED = (
    *_BASE_STORED,
    "parameters",
    "latent",
    "loglik",
    "vcov",
    "se_method",
    "free_parameters",
    "starts",
    "_delta",
    "_latent_params",
    "_method",
    "_n_fixed_latent",
)
_VB_STORED = (*_BASE_STORED, "elbo", "beta_a", "beta_b", "dirichlet")
_UTILITY_STORED = (*_BASE_STORED, "elbo", "mean", "cov", "dirichlet")

_LONGITUDINAL = (
    "spec",
    "item_class_probs",
    "initial_probs",
    "transition_probs",
    "posterior",
    "n_persons",
    "n_iter",
    "converged",
    "history",
)
_LONGITUDINAL_STORED = (
    *_LONGITUDINAL,
    "parameters",
    "loglik",
    "n_params",
    "vcov",
    "se_method",
    "starts",
    "attribute_transition_params",
)
_LONGITUDINAL_VB_STORED = (
    *_LONGITUDINAL,
    "elbo",
    "beta_a",
    "beta_b",
    "initial_dirichlet",
    "transition_dirichlet",
)
_MULTILEVEL_STORED = (
    "spec",
    "parameters",
    "latent",
    "item_class_probs",
    "cluster_class_probs",
    "class_probs",
    "posterior",
    "cluster_posterior",
    "loglik",
    "n_params",
    "n_persons",
    "n_clusters",
    "n_iter",
    "converged",
    "vcov",
    "se_method",
    "starts",
    "cluster_names",
)
_MC_SDT_STORED = (
    "mean",
    "cov",
    "knowledge_probs",
    "ability_a",
    "ability_b",
    "elbo",
    "n_iter",
    "converged",
    "inference",
    "person_index",
    "items",
    "options",
)

_NOT_STORED = {"EM": ("init",)}

SCHEMA_FIELDS: dict[type, tuple[str, ...]] = {
    Model: (
        "items",
        "q_matrix",
        "attribute_names",
        "latent",
        "prerequisites",
        "groups",
        "free_items",
        "fixed",
        "equal_items",
        "steps",
        "options",
        "times",
        "invariant",
        "attribute_levels",
        "no_forgetting",
        "transition_kind",
        "homogeneous",
        "components",
        "covariate_names",
        "cluster_classes",
        "ability_reference",
    ),
    items.GDINA: ("monotone", "link"),
    items.SPCDM: ("monotone", "link"),
    items.FAM: ("monotone", "link", "required_level"),
    items.DINA: ("monotone",),
    items.DINO: ("monotone",),
    items.ACDM: ("monotone",),
    items.LLM: ("monotone",),
    items.GDM: ("monotone", "required_level"),
    items.RRUM: ("monotone",),
    items.OptionGroups: ("monotone", "assignment", "labels", "option_sets", "n_options"),
    items.OptionUtilities: (
        "monotone",
        "assignment",
        "labels",
        "option_sets",
        "n_options",
        "key",
        "discrimination_groups",
    ),
    latent.Saturated: (),
    latent.Independent: (),
    latent.LogLinear: ("max_order",),
    latent.HigherOrder: ("slopes", "n_points"),
    latent.BayesNet: ("edges",),
    latent.Tetrachoric: ("structure", "loadings", "n_points"),
    priors.BetaPrior: ("a", "b"),
    priors.DirichletPrior: ("concentration",),
    method.EM: (
        "tol",
        "max_iter",
        "m_step_newton_steps",
        "probability_bound",
        "n_starts",
        "seed",
        "screen_iter",
        "n_refine",
        "track",
        "squarem",
        "item_prior",
        "class_prior",
        "fixed_mastery",
    ),
    History: ("trace", "items", "classes", "parameters", "latent", "transitions"),
}
"""The classes that may appear in a file and their stored fields."""

_BY_NAME = {cls.__name__: cls for cls in SCHEMA_FIELDS}
_SPECIAL = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}
_ARRAY_DTYPES = ("float64", "int64", "int32", "bool")
_COLUMN_DTYPES = ("float64", "int64", "int32", "bool", "object", "str", "string")
_INDEX_DTYPES = ("float64", "int64", "int32", "object", "str", "string")


def _names(obj: Any) -> tuple[str, ...]:
    """Return the stored field names of a registered dataclass, checked against its fields."""
    cls = type(obj)
    if cls not in SCHEMA_FIELDS:
        reason = (
            " User-defined item models are not saved." if isinstance(obj, items.ItemModel) else ""
        )
        raise SpecificationError(f"to_json() cannot save a {cls.__name__}.{reason}")
    expected = SCHEMA_FIELDS[cls]
    actual = {f.name for f in fields(obj)} - set(_NOT_STORED.get(cls.__name__, ()))
    if actual != set(expected):
        raise SpecificationError(
            f"to_json() does not know the fields {sorted(actual ^ set(expected))} of "
            f"{cls.__name__}: the JSON schema has to be updated."
        )
    return expected


def _encode_float(value: float) -> Any:
    if math.isfinite(value):
        return float(value)
    return {"float": "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"}


def _encode(value: Any) -> Any:
    if value is None or isinstance(value, str | bool):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return _encode_float(float(value))
    if isinstance(value, tuple | list):
        return [_encode(v) for v in value]
    if isinstance(value, np.ndarray) or hasattr(value, "__jax_array__"):
        return _encode_array(np.asarray(value))
    if isinstance(value, pd.DataFrame):
        return _encode_frame(value)
    if isinstance(value, pd.Index):
        return _encode_index(value)
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise SpecificationError("to_json() can only save mappings with string keys.")
        return {"map": {key: _encode(v) for key, v in value.items()}}
    if is_dataclass(value) and not isinstance(value, type):
        names = _names(value)
        return {
            "type": type(value).__name__,
            "fields": {name: _encode(getattr(value, name)) for name in names},
        }
    raise SpecificationError(f"to_json() cannot save a {type(value).__name__}.")


def _encode_array(array: np.ndarray) -> dict[str, Any]:
    dtype = array.dtype.name
    if dtype not in _ARRAY_DTYPES:
        raise SpecificationError(f"to_json() cannot save an array of {dtype}.")
    data = array.ravel().tolist()
    if dtype == "float64":
        data = [_encode_float(v) for v in data]
    return {"array": dtype, "shape": list(array.shape), "data": data}


def _encode_frame(frame: pd.DataFrame) -> dict[str, Any]:
    if not frame.index.equals(pd.RangeIndex(len(frame))) or not frame.columns.is_unique:
        raise SpecificationError("to_json() cannot save a table with labelled rows.")
    columns = []
    for name, column in frame.items():
        dtype = str(column.dtype)
        if dtype not in _COLUMN_DTYPES:
            raise SpecificationError(f"to_json() cannot save a column of {dtype}.")
        if dtype in ("str", "string"):
            values = [None if pd.isna(v) else v for v in column]
        else:
            values = [_encode(v) for v in column.tolist()]
        columns.append({"name": _encode(name), "dtype": dtype, "values": values})
    return {"frame": {"columns": columns, "length": len(frame)}}


def _encode_index(index: pd.Index) -> dict[str, Any]:
    if isinstance(index, pd.RangeIndex):
        return {"range": [index.start, index.stop, index.step], "name": _encode(index.name)}
    dtype = str(index.dtype)
    if isinstance(index, pd.MultiIndex) or dtype not in _INDEX_DTYPES:
        raise SpecificationError(f"to_json() cannot save labels of {type(index).__name__} {dtype}.")
    if dtype in ("str", "string"):
        values = [None if pd.isna(v) else v for v in index]
    else:
        values = [_encode(v) for v in index.tolist()]
    return {"index": dtype, "name": _encode(index.name), "values": values}


def _keys(raw: dict[str, Any], expected: set[str], what: str) -> None:
    if set(raw) != expected:
        missing, unknown = sorted(expected - set(raw)), sorted(set(raw) - expected)
        raise SpecificationError(
            f"Invalid result JSON: {what} has missing keys {missing} and unknown keys {unknown}."
        )


def _decode(raw: Any) -> Any:
    if raw is None or isinstance(raw, str | bool | int | float):
        return raw
    if isinstance(raw, list):
        return tuple(_decode(v) for v in raw)
    if "float" in raw:
        _keys(raw, {"float"}, "a float")
        return _SPECIAL[raw["float"]]
    if "array" in raw:
        return _decode_array(raw)
    if "frame" in raw:
        _keys(raw, {"frame"}, "a table")
        return _decode_frame(raw["frame"])
    if "range" in raw:
        _keys(raw, {"range", "name"}, "an index")
        start, stop, step = raw["range"]
        return pd.RangeIndex(start, stop, step, name=_decode(raw["name"]))
    if "index" in raw:
        return _decode_index(raw)
    if "map" in raw:
        _keys(raw, {"map"}, "a mapping")
        return {key: _decode(v) for key, v in raw["map"].items()}
    _keys(raw, {"type", "fields"}, "an object")
    cls = _BY_NAME.get(raw["type"])
    if cls is None:
        raise SpecificationError(f"Invalid result JSON: unknown type {raw['type']!r}.")
    _keys(raw["fields"], set(SCHEMA_FIELDS[cls]), raw["type"])
    return cls(**{name: _decode(value) for name, value in raw["fields"].items()})


def _decode_array(raw: dict[str, Any]) -> np.ndarray:
    _keys(raw, {"array", "shape", "data"}, "an array")
    dtype = raw["array"]
    if dtype not in _ARRAY_DTYPES:
        raise SpecificationError(f"Invalid result JSON: array dtype {dtype!r}.")
    data = [_decode(v) for v in raw["data"]] if dtype == "float64" else raw["data"]
    expected: tuple[type, ...] = {"float64": (float, int), "bool": (bool,)}.get(dtype, (int,))
    if not all(isinstance(v, expected) for v in data):
        raise SpecificationError(f"Invalid result JSON: an entry of a {dtype} array.")
    return np.array(data, dtype=dtype).reshape(raw["shape"])


def _decode_frame(raw: dict[str, Any]) -> pd.DataFrame:
    _keys(raw, {"columns", "length"}, "a table")
    index = pd.RangeIndex(raw["length"])
    columns = {}
    for column in raw["columns"]:
        _keys(column, {"name", "dtype", "values"}, "a column")
        dtype = column["dtype"]
        if dtype not in _COLUMN_DTYPES:
            raise SpecificationError(f"Invalid result JSON: column dtype {dtype!r}.")
        values = column["values"]
        if dtype not in ("str", "string"):
            values = [_decode(v) for v in values]
        columns[_decode(column["name"])] = pd.Series(values, index=index, dtype=dtype)
    return pd.DataFrame(columns, index=index)


def _decode_index(raw: dict[str, Any]) -> pd.Index:
    _keys(raw, {"index", "name", "values"}, "an index")
    dtype = raw["index"]
    if dtype not in _INDEX_DTYPES:
        raise SpecificationError(f"Invalid result JSON: index dtype {dtype!r}.")
    values = raw["values"]
    if dtype not in ("str", "string"):
        values = [_decode(v) for v in values]
    index: pd.Index = pd.Index(values, dtype=dtype, name=_decode(raw["name"]), tupleize_cols=False)
    return index


def _schema(cls_name: str) -> _Result:
    if cls_name not in RESULTS:
        raise SpecificationError(f"to_json() does not support {cls_name}.")
    return RESULTS[cls_name]


def dump_result(
    result: Any,
    path: str | os.PathLike[str] | None = None,
    *,
    indent: int | None = 2,
) -> str:
    """Serialize ``result`` to strict JSON and optionally write it to ``path``."""
    if indent is not None and (
        isinstance(indent, bool) or not isinstance(indent, int) or indent < 0
    ):
        raise SpecificationError(f"indent must be a non-negative integer or None, got {indent!r}.")
    import flexpydcm

    name = type(result).__name__
    schema = _schema(name)
    unknown = {f.name for f in fields(result)} ^ (
        set(schema.stored + schema.rebuilt) - set(schema.properties)
    )
    if unknown:
        raise SpecificationError(
            f"to_json() does not know the fields {sorted(unknown)} of {name}: the JSON "
            "schema has to be updated."
        )
    payload = {
        "format": f"flexpydcm.{name}",
        "schema_version": SCHEMA_VERSION,
        "flexpydcm_version": flexpydcm.__version__,
        "result": {field: _encode(getattr(result, field)) for field in schema.stored},
    }
    text = json.dumps(payload, indent=indent, allow_nan=False)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def _reject_constant(token: str) -> NoReturn:
    raise SpecificationError(f"Invalid result JSON: the constant {token} is not allowed.")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    raw = dict(pairs)
    if len(raw) != len(pairs):
        raise SpecificationError("Invalid result JSON: a key appears twice.")
    return raw


def load_result(name: str, source: str | os.PathLike[str]) -> Any:
    """Load a result of the class ``name`` from a JSON file path or a JSON string."""
    check_x64()
    schema = _schema(name)
    if isinstance(source, str) and source.lstrip().startswith("{"):
        text = source
    else:
        text = Path(source).read_text(encoding="utf-8")
    try:
        raw = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except json.JSONDecodeError as error:
        raise SpecificationError(f"Invalid {name} JSON: {error}.") from error
    tag = f"flexpydcm.{name}"
    if not isinstance(raw, dict) or raw.get("format") != tag:
        found = str(raw.get("format")) if isinstance(raw, dict) else ""
        other = found.removeprefix("flexpydcm.")
        hint = f" Use {other}.from_json()." if other != found and other in RESULTS else ""
        raise SpecificationError(f"Not a {name} JSON: 'format' is not {tag!r}.{hint}")
    version = raw.get("schema_version")
    if type(version) is not int or version not in SUPPORTED_SCHEMA_VERSIONS:
        newer = type(version) is int and version > SCHEMA_VERSION
        raise SpecificationError(
            f"Unsupported {name} schema_version {version!r}; this flexpydcm reads "
            f"{sorted(SUPPORTED_SCHEMA_VERSIONS)}. "
            + ("Upgrade flexpydcm." if newer else "Fit the model again.")
        )
    _keys(raw, {"format", "schema_version", "flexpydcm_version", "result"}, "the file")
    try:
        _keys(raw["result"], set(schema.stored), "the result")
        if version == 1 and "spec" in raw["result"]:
            raw["result"]["spec"]["fields"].setdefault("ability_reference", None)
        return schema.build({field: _decode(raw["result"][field]) for field in schema.stored})
    except SpecificationError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        raise SpecificationError(f"Invalid {name} JSON: {error!r}.") from error


def _check_shapes(name: str, values: dict[str, Any], shapes: dict[str, tuple[int, ...]]) -> None:
    for field, shape in shapes.items():
        if np.shape(values[field]) != shape:
            raise SpecificationError(
                f"Invalid {name} JSON: {field} has shape {np.shape(values[field])}, not {shape}."
            )


def _base_design(name: str, values: dict[str, Any]) -> Design:
    """Compile the specification and check the fields that all these results share."""
    spec = values["spec"]
    if not isinstance(spec, Model):
        raise SpecificationError(f"Invalid {name} JSON: the specification.")
    design = compile_design(spec)
    weights, n_rows = values["_weights"], values["n_persons"]
    if weights is not None:  # posterior has a row per person of the data, also with weight 0
        if not (
            isinstance(weights, np.ndarray)
            and weights.dtype == np.float64
            and weights.ndim == 1
            and np.count_nonzero(weights > 0) == n_rows
        ):
            raise SpecificationError(f"Invalid {name} JSON: the sampling weights.")
        n_rows = len(weights)
    rows, classes = len(design.item_rows), len(design.class_mask)
    _check_shapes(
        name, values, {"item_class_probs": (rows, classes), "posterior": (n_rows, classes)}
    )
    if np.shape(values["class_probs"])[-1:] != (classes,):
        raise SpecificationError(f"Invalid {name} JSON: the shape of class_probs.")
    return design


def _build_fit(values: dict[str, Any]) -> Any:
    from flexpydcm.fit import fit
    from flexpydcm.result import FitResult

    design = _base_design("FitResult", values)
    spec = values["spec"]
    if not isinstance(values["_method"], method.EM):
        raise SpecificationError("Invalid FitResult JSON: the method.")
    _check_shapes("FitResult", values, {"_delta": design.H.shape[:1] + design.M.shape[2:]})
    covariate = covariate_design(spec, design) if spec.has_covariates else None
    parameterization = (
        FreeParameterization.from_estimates(design, np.atleast_2d(values["_latent_params"]))
        if covariate is None
        else FreeParameterization.with_covariates(design, covariate)
    )
    n_free = len(values["free_parameters"])
    if values["vcov"] is not None and np.shape(values["vcov"]) != (n_free, n_free):
        raise SpecificationError("Invalid FitResult JSON: the shape of vcov.")
    return FitResult(
        **values,
        _design=design,
        _parameterization=parameterization,
        _covariates=covariate,
        _refit=fit,
    )


def _build_vb(values: dict[str, Any]) -> Any:
    from flexpydcm.result import VBFitResult

    design = _base_design("VBFitResult", values)
    beta = (design.H.shape[0], design.H.shape[2])
    groups = (len(design.group_names),) if design.group_names else ()
    _check_shapes(
        "VBFitResult",
        values,
        {"beta_a": beta, "beta_b": beta, "dirichlet": (*groups, len(design.class_mask))},
    )
    return VBFitResult(**values, _design=design)


def _build_utility(values: dict[str, Any]) -> Any:
    from flexpydcm._mc_rdina import UtilityVBFitResult, utility_design

    design = _base_design("UtilityVBFitResult", values)
    utilities = utility_design(values["spec"], design)
    shape = (values["spec"].n_items, utilities.branch_design.shape[-1])
    _check_shapes(
        "UtilityVBFitResult",
        values,
        {"mean": shape, "cov": (*shape, shape[1]), "dirichlet": (len(design.class_mask),)},
    )
    return UtilityVBFitResult(**values, _design=design, _utilities=utilities)


def _build_logit_vb(values: dict[str, Any]) -> Any:
    from flexpydcm._logit_vb import LogitVBFitResult

    design = _base_design("LogitVBFitResult", values)
    shape = design.mask.shape
    _check_shapes(
        "LogitVBFitResult",
        values,
        {"mean": shape, "cov": (*shape, shape[1]), "dirichlet": (len(design.class_mask),)},
    )
    return LogitVBFitResult(**values, _design=design)


def _build_longitudinal_tables(name: str, values: dict[str, Any]) -> Design:
    """Compile the measurement model and check the fields of both longitudinal results."""
    spec = values["spec"]
    if not isinstance(spec, Model) or not spec.is_longitudinal:
        raise SpecificationError(f"Invalid {name} JSON: the specification.")
    design = compile_design(spec.measurement_model())
    classes, times = len(design.class_mask), len(spec.times)
    _check_shapes(
        name,
        values,
        {
            "item_class_probs": (len(design.item_rows), classes),
            "initial_probs": (classes,),
            "transition_probs": (times - 1, classes, classes),
            "posterior": (values["n_persons"], times, classes),
        },
    )
    return design


def _build_longitudinal(values: dict[str, Any]) -> Any:
    from flexpydcm._longitudinal import LongitudinalFitResult

    design = _build_longitudinal_tables("LongitudinalFitResult", values)
    n_params = values["n_params"]
    if values["vcov"] is not None and np.shape(values["vcov"]) != (n_params, n_params):
        raise SpecificationError("Invalid LongitudinalFitResult JSON: the shape of vcov.")
    return LongitudinalFitResult(**values, _design=design)


def _build_longitudinal_vb(values: dict[str, Any]) -> Any:
    from flexpydcm._longitudinal import LongitudinalVBFitResult

    name = "LongitudinalVBFitResult"
    design = _build_longitudinal_tables(name, values)
    beta = (design.H.shape[0], design.H.shape[2])
    _check_shapes(
        name,
        values,
        {
            "beta_a": beta,
            "beta_b": beta,
            "initial_dirichlet": values["initial_probs"].shape,
            "transition_dirichlet": values["transition_probs"].shape,
        },
    )
    return LongitudinalVBFitResult(**values, _design=design)


def _build_multilevel(values: dict[str, Any]) -> Any:
    from flexpydcm._multilevel import MultilevelFitResult, _class_design

    name = "MultilevelFitResult"
    spec = values["spec"]
    if not isinstance(spec, Model) or not spec.cluster_classes:
        raise SpecificationError(f"Invalid {name} JSON: the specification.")
    design = _class_design(spec)
    classes, clusters = len(design.class_mask), values["n_clusters"]
    mixtures, n_params = len(spec.cluster_classes), values["n_params"]
    shapes = {
        "item_class_probs": (len(design.item_rows), classes),
        "cluster_class_probs": (mixtures,),
        "class_probs": (mixtures, classes),
        "posterior": (values["n_persons"], classes),
        "cluster_posterior": (clusters, mixtures),
        "cluster_names": (clusters,),
    }
    if values["vcov"] is not None:
        shapes["vcov"] = (n_params, n_params)
    _check_shapes(name, values, shapes)
    return MultilevelFitResult(**values, _design=design)


def _build_mc_sdt(values: dict[str, Any]) -> Any:
    from flexpydcm.mc_sdt import MCSDTResult, _design

    name = "MCSDTResult"
    items_, options = values.pop("items"), values.pop("options")
    design = _design(items_, options)
    shape = (len(items_), design.branch_design.shape[-1])
    persons = len(values["person_index"])
    _check_shapes(
        name,
        values,
        {
            "mean": shape,
            "cov": (*shape, shape[1]),
            "knowledge_probs": (persons, len(items_)),
            "ability_a": (persons,),
            "ability_b": (persons,),
        },
    )
    return MCSDTResult(**values, _design=design)


@dataclass(frozen=True)
class _Result:
    """The fields of a result class in a file, and how to build the result from them."""

    stored: tuple[str, ...]
    rebuilt: tuple[str, ...]
    build: Callable[[dict[str, Any]], Any]
    properties: tuple[str, ...] = ()
    """Stored values that are properties of the result, not fields."""


RESULTS = {
    "FitResult": _Result(
        _EM_STORED, ("_design", "_parameterization", "_covariates", "_refit"), _build_fit
    ),
    "VBFitResult": _Result(_VB_STORED, ("_design",), _build_vb),
    "UtilityVBFitResult": _Result(_UTILITY_STORED, ("_design", "_utilities"), _build_utility),
    "LogitVBFitResult": _Result(_UTILITY_STORED, ("_design",), _build_logit_vb),
    "LongitudinalFitResult": _Result(_LONGITUDINAL_STORED, ("_design",), _build_longitudinal),
    "LongitudinalVBFitResult": _Result(
        _LONGITUDINAL_VB_STORED, ("_design",), _build_longitudinal_vb
    ),
    "MultilevelFitResult": _Result(_MULTILEVEL_STORED, ("_design",), _build_multilevel),
    "MCSDTResult": _Result(_MC_SDT_STORED, ("_design",), _build_mc_sdt, ("items", "options")),
}
"""The result classes that can be saved, by name."""


class JSONResult:
    """``to_json`` / ``from_json`` of the results listed in :data:`RESULTS`."""

    def to_json(self, path: str | os.PathLike[str] | None = None, *, indent: int | None = 2) -> str:
        """Save this result as a strict JSON string, optionally writing it to ``path``.

        No ``pickle``; the file has a schema version and floats keep every bit, so the loaded
        result has the same tables, scores and diagnostics. It holds the posterior class
        probabilities of the fitted persons, but not their responses. The results of multilevel
        and MC-SDT models also hold the labels of the clusters or persons.

        Parameters
        ----------
        path : str or PathLike, optional
            Also write the text to this file (UTF-8).
        indent : int or None, default 2
            Indentation of the JSON; ``None`` writes one line.

        Returns
        -------
        str

        Raises
        ------
        SpecificationError
            If the result holds something that cannot be saved (a user-defined item model, or
            labels that are dates, categories or tuples).
        """
        return dump_result(self, path, indent=indent)

    @classmethod
    def from_json(cls, source: str | os.PathLike[str]) -> Self:
        """Load a result saved by :meth:`to_json`.

        Parameters
        ----------
        source : str or PathLike
            Path of the file, or the JSON text itself (a string that starts with ``{``).

        Returns
        -------
        Self
            The result, without fitting the model again.

        Raises
        ------
        SpecificationError
            If the text is not strict JSON, holds another class of result, has an unsupported
            schema version, or has missing or unknown fields.
        """
        result: Self = load_result(cls.__name__, source)
        return result

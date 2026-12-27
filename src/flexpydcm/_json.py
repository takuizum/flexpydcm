"""Strict JSON serialization of a :class:`~flexpydcm.FitResult` (no ``pickle``).

The format is plain RFC 8259 JSON with the top-level keys ``format`` (``"flexpydcm.FitResult"``),
``schema_version``, ``flexpydcm_version`` and ``result``. Nothing is executed on loading: only
the classes registered in :data:`SCHEMA_FIELDS` are constructed, through their ordinary
constructors.

Values are encoded so that a round trip changes no bit:

* a finite float is a JSON number written by ``repr``; NaN and the infinities are
  ``{"float": "NaN"}`` and so on;
* a tuple is a list, a mapping ``{"map": {...}}``, a registered dataclass
  ``{"type": name, "fields": {...}}``;
* an array is ``{"array": dtype, "shape": [...], "data": [...]}``;
* a DataFrame is ``{"frame": {"columns": [...], "length": n}}`` with the dtype of every column.

The stored fields of a result
-----------------------------
:data:`STORED` lists the fields of :class:`~flexpydcm.FitResult` that are written,
:data:`REBUILT` those built again from them on loading (the design arrays, the free
parameterization and the covariate design follow from the specification; the refit function is
:func:`flexpydcm.fit`). ``EM(init=...)`` holds starting values (possibly another result) and is
not stored: it is ``None`` after loading.

Changing the schema
-------------------
Whoever adds, removes or renames a field of :class:`~flexpydcm.FitResult`, or of a class in
:data:`SCHEMA_FIELDS`, must

1. list it in :data:`STORED` or :data:`REBUILT` (or in :data:`SCHEMA_FIELDS`),
2. increase :data:`SCHEMA_VERSION`, and
3. either read the older versions by filling in the value the new field had before it existed
   (add the version to :data:`SUPPORTED_SCHEMA_VERSIONS`), or leave them unsupported.

Saving raises for a field that is not listed and loading raises for an unknown or a missing key,
so a field cannot be dropped silently (``tests/test_json.py`` fails first).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np
import pandas as pd

from flexpydcm import items, latent, method, priors
from flexpydcm._covariates import covariate_design
from flexpydcm._design import compile_design
from flexpydcm._history import History
from flexpydcm._params import FreeParameterization
from flexpydcm._precision import check_x64
from flexpydcm.errors import SpecificationError
from flexpydcm.model import Model

if TYPE_CHECKING:
    from flexpydcm.result import FitResult

__all__ = ["SCHEMA_VERSION", "UnsupportedJSON", "dump_fit_result", "load_fit_result"]

FORMAT_TAG = "flexpydcm.FitResult"
SCHEMA_VERSION = 1
"""Schema version written by :func:`dump_fit_result`."""
SUPPORTED_SCHEMA_VERSIONS = frozenset({1})
"""Schema versions read by :func:`load_fit_result`."""

STORED = (
    "spec",
    "item_class_probs",
    "class_probs",
    "posterior",
    "n_persons",
    "n_iter",
    "converged",
    "history",
    "parameters",
    "latent",
    "loglik",
    "vcov",
    "se_method",
    "free_parameters",
    "starts",
    "_expected_logs",
    "_delta",
    "_latent_params",
    "_method",
    "_n_fixed_latent",
    "_weights",
)
"""Fields of :class:`~flexpydcm.FitResult` written to the file."""
REBUILT = ("_design", "_parameterization", "_covariates", "_refit")
"""Fields of :class:`~flexpydcm.FitResult` built again on loading."""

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


def _keys(raw: dict[str, Any], expected: set[str], what: str) -> None:
    if set(raw) != expected:
        missing, unknown = sorted(expected - set(raw)), sorted(set(raw) - expected)
        raise SpecificationError(
            f"Invalid FitResult JSON: {what} has missing keys {missing} and unknown keys {unknown}."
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
    if "map" in raw:
        _keys(raw, {"map"}, "a mapping")
        return {key: _decode(v) for key, v in raw["map"].items()}
    _keys(raw, {"type", "fields"}, "an object")
    cls = _BY_NAME.get(raw["type"])
    if cls is None:
        raise SpecificationError(f"Invalid FitResult JSON: unknown type {raw['type']!r}.")
    _keys(raw["fields"], set(SCHEMA_FIELDS[cls]), raw["type"])
    return cls(**{name: _decode(value) for name, value in raw["fields"].items()})


def _decode_array(raw: dict[str, Any]) -> np.ndarray:
    _keys(raw, {"array", "shape", "data"}, "an array")
    dtype = raw["array"]
    if dtype not in _ARRAY_DTYPES:
        raise SpecificationError(f"Invalid FitResult JSON: array dtype {dtype!r}.")
    data = [_decode(v) for v in raw["data"]] if dtype == "float64" else raw["data"]
    expected: tuple[type, ...] = {"float64": (float, int), "bool": (bool,)}.get(dtype, (int,))
    if not all(isinstance(v, expected) for v in data):
        raise SpecificationError(f"Invalid FitResult JSON: an entry of a {dtype} array.")
    return np.array(data, dtype=dtype).reshape(raw["shape"])


def _decode_frame(raw: dict[str, Any]) -> pd.DataFrame:
    _keys(raw, {"columns", "length"}, "a table")
    index = pd.RangeIndex(raw["length"])
    columns = {}
    for column in raw["columns"]:
        _keys(column, {"name", "dtype", "values"}, "a column")
        dtype = column["dtype"]
        if dtype not in _COLUMN_DTYPES:
            raise SpecificationError(f"Invalid FitResult JSON: column dtype {dtype!r}.")
        values = column["values"]
        if dtype not in ("str", "string"):
            values = [_decode(v) for v in values]
        columns[_decode(column["name"])] = pd.Series(values, index=index, dtype=dtype)
    return pd.DataFrame(columns, index=index)


def dump_fit_result(
    result: FitResult,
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

    unknown = {f.name for f in fields(result)} ^ set(STORED + REBUILT)
    if unknown:
        raise SpecificationError(
            f"to_json() does not know the fields {sorted(unknown)} of FitResult: the JSON "
            "schema has to be updated."
        )
    payload = {
        "format": FORMAT_TAG,
        "schema_version": SCHEMA_VERSION,
        "flexpydcm_version": flexpydcm.__version__,
        "result": {name: _encode(getattr(result, name)) for name in STORED},
    }
    text = json.dumps(payload, indent=indent, allow_nan=False)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def _reject_constant(token: str) -> NoReturn:
    raise SpecificationError(f"Invalid FitResult JSON: the constant {token} is not allowed.")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    raw = dict(pairs)
    if len(raw) != len(pairs):
        raise SpecificationError("Invalid FitResult JSON: a key appears twice.")
    return raw


def load_fit_result(source: str | os.PathLike[str]) -> FitResult:
    """Load a :class:`~flexpydcm.FitResult` from a JSON file path or a JSON string."""
    check_x64()
    if isinstance(source, str) and source.lstrip().startswith("{"):
        text = source
    else:
        text = Path(source).read_text(encoding="utf-8")
    try:
        raw = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except json.JSONDecodeError as error:
        raise SpecificationError(f"Invalid FitResult JSON: {error}.") from error
    if not isinstance(raw, dict) or raw.get("format") != FORMAT_TAG:
        raise SpecificationError(f"Not a FitResult JSON: 'format' is not {FORMAT_TAG!r}.")
    version = raw.get("schema_version")
    if type(version) is not int or version not in SUPPORTED_SCHEMA_VERSIONS:
        newer = type(version) is int and version > SCHEMA_VERSION
        raise SpecificationError(
            f"Unsupported FitResult schema_version {version!r}; this flexpydcm reads "
            f"{sorted(SUPPORTED_SCHEMA_VERSIONS)}. "
            + ("Upgrade flexpydcm." if newer else "Fit the model again.")
        )
    _keys(raw, {"format", "schema_version", "flexpydcm_version", "result"}, "the file")
    try:
        return _build(raw["result"])
    except SpecificationError:
        raise
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        raise SpecificationError(f"Invalid FitResult JSON: {error!r}.") from error


def _build(raw: dict[str, Any]) -> FitResult:
    from flexpydcm.fit import fit
    from flexpydcm.result import FitResult

    _keys(raw, set(STORED), "the result")
    values = {name: _decode(raw[name]) for name in STORED}
    spec, settings = values["spec"], values["_method"]
    if not isinstance(spec, Model) or not isinstance(settings, method.EM):
        raise SpecificationError("Invalid FitResult JSON: the specification or the method.")
    design = compile_design(spec)
    weights, n_rows = values["_weights"], values["n_persons"]
    if weights is not None:  # posterior has a row per person of the data, also with weight 0
        if not (
            isinstance(weights, np.ndarray)
            and weights.dtype == np.float64
            and weights.ndim == 1
            and np.count_nonzero(weights > 0) == n_rows
        ):
            raise SpecificationError("Invalid FitResult JSON: the sampling weights.")
        n_rows = len(weights)
    rows, classes = len(design.item_rows), len(design.class_mask)
    shapes = {
        "item_class_probs": (rows, classes),
        "posterior": (n_rows, classes),
        "_delta": design.H.shape[:1] + design.M.shape[2:],
    }
    for name, shape in shapes.items():
        if np.shape(values[name]) != shape:
            raise SpecificationError(
                f"Invalid FitResult JSON: {name} has shape {np.shape(values[name])}, not {shape}."
            )
    if np.shape(values["class_probs"])[-1:] != (classes,):
        raise SpecificationError("Invalid FitResult JSON: the shape of class_probs.")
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


class UnsupportedJSON:
    """``to_json`` / ``from_json`` of the results that cannot be saved yet."""

    def to_json(self, path: str | os.PathLike[str] | None = None) -> str:
        """Raise: only :class:`~flexpydcm.FitResult` can be saved yet."""
        raise SpecificationError(
            f"to_json() does not support {type(self).__name__} yet; only FitResult (EM)."
        )

    @classmethod
    def from_json(cls, source: str | os.PathLike[str]) -> NoReturn:
        """Raise: only :class:`~flexpydcm.FitResult` can be loaded yet."""
        raise SpecificationError(
            f"from_json() does not support {cls.__name__} yet; only FitResult (EM)."
        )

"""Estimated and actual classification accuracy of multiple-choice models.

``classification_accuracy()`` estimates how often persons are classified into their true class
(accuracy) and how often two administrations classify them alike (consistency). Here both are
counted: data are drawn from a model with known classes, the model is fitted, the fitted persons
are classified (MAP), and so are their responses to a second administration.

MC-DINA (8 items of 2 to 4 options, by EM and VB) and MC-rDINA (10 items of 2 to 4 options, by
VB) are compared with binary items (10 items; DINA, and G-DINA fitted to the DINA data), all with
3 attributes and uniform classes. The estimates are too high in small samples for all of them,
because the posterior takes the estimated parameters for the true ones. The binary models are
there to show that this does not come from the multiple-choice responses.

``--lr`` instead counts how often ``lr_test()`` rejects a true restriction at the 5% level: the
MC-DINA model with the distractors of items 1 and 3 uncoded, against the coded model.

Run with ``uv run python benchmarks/simulate_mc_classification.py`` (about a minute).
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, EM, GDINA, VB, Model, fit, lr_test  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402

N_REPLICATES = {500: 20, 1000: 20, 20000: 2}
PATTERNS = attribute_patterns(3)

CODED = {
    "i1": ["000", "100", "110"],
    "i2": ["000", "001"],
    "i3": ["000", "100", "010", "110"],
    "i4": ["100", "001", "101"],
    "i5": ["000", "000", "100"],
    "i6": ["000", "010", "111"],
    "i7": ["000", "001", "000"],
    "i8": ["000", "100", "110", "111"],
}
"""q-vectors of the options 1, 2, ... of the MC-DINA items; the last largest one is the key."""
KEYS = ["100", "010", "001", "110", "101", "011", "100", "010", "001", "111"]
N_OPTIONS = [4, 4, 4, 3, 4, 2, 4, 3, 4, 4]


def q_frame(options: dict[str, list[str]]) -> pd.DataFrame:
    """(item, option)-indexed Q-matrix from the q-vectors of the options."""
    return pd.DataFrame(
        [[int(c) for c in vector] for vectors in options.values() for vector in vectors],
        index=pd.MultiIndex.from_tuples(
            [(item, h + 1) for item, vectors in options.items() for h in range(len(vectors))],
            names=["item", "option"],
        ),
        columns=["A1", "A2", "A3"],
    )


def mastered(vector: str) -> np.ndarray:
    """Whether every class masters the attributes of a q-vector."""
    required = np.array([int(c) for c in vector])
    return np.asarray((required <= PATTERNS).all(axis=1))


def coded_probs(options: dict[str, list[str]]) -> list[np.ndarray]:
    """Option probabilities (classes, options): the coded options are chosen with 0.75.

    A class is coded to the options with the largest q-vector that it masters.
    """
    tables = []
    for vectors in options.values():
        table = np.full((len(PATTERNS), len(vectors)), 1 / len(vectors))
        for c in range(len(PATTERNS)):
            sizes = np.array([v.count("1") if mastered(v)[c] else -1 for v in vectors])
            if sizes.max() >= 0 and (sizes < sizes.max()).any():
                coded = sizes == sizes.max()
                table[c] = np.where(coded, 0.75 / coded.sum(), 0.25 / (~coded).sum())
        tables.append(table)
    return tables


def utility_probs() -> list[np.ndarray]:
    """Option probabilities of the MC-rDINA items (key first): utilities ``b + d * eta``."""
    rng = np.random.default_rng(1)
    tables = []
    for vector, n_options in zip(KEYS, N_OPTIONS, strict=True):
        b = np.append(0.0, rng.normal(0, 0.5, n_options - 1))
        d = np.append(0.0, -rng.uniform(2, 3, n_options - 1))
        utility = np.exp(b + np.outer(mastered(vector), d))
        tables.append(utility / utility.sum(axis=1, keepdims=True))
    return tables


def draw(tables: list[np.ndarray], classes: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """Responses (option codes 1, 2, ...) of persons of the given classes."""
    columns = {}
    for j, table in enumerate(tables):
        cumulative = table[classes].cumsum(axis=1)[:, :-1]
        columns[f"i{j + 1}"] = 1.0 + (rng.random((len(classes), 1)) > cumulative).sum(axis=1)
    return pd.DataFrame(columns)


def cases() -> dict[str, tuple[Model, Any, Callable[..., pd.DataFrame]]]:
    """Model, method and a function that draws responses given the classes."""
    coded, utility = coded_probs(CODED), utility_probs()
    mc_dina = Model.mc_dina(q_matrix=q_frame(CODED))
    key_only = {
        f"i{j + 1}": [vector, *["000"] * (n - 1)]
        for j, (vector, n) in enumerate(zip(KEYS, N_OPTIONS, strict=True))
    }
    binary_q = np.array([[int(c) for c in vector] for vector in KEYS])
    binary_probs = [np.where(mastered(vector), 0.8, 0.25) for vector in KEYS]

    def binary(classes: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
        tables = [np.column_stack([1 - p, p]) for p in binary_probs]
        return draw(tables, classes, rng) - 1

    def items(model: Any) -> Model:
        names = [f"i{j + 1}" for j in range(len(KEYS))]
        return Model.uniform(model, q_matrix=binary_q, items=names)

    return {
        "MC-DINA EM": (mc_dina, EM(), lambda c, rng: draw(coded, c, rng)),
        "MC-DINA VB": (mc_dina, VB(), lambda c, rng: draw(coded, c, rng)),
        "MC-rDINA VB": (
            Model.mc_rdina(q_matrix=q_frame(key_only)),
            VB(),
            lambda c, rng: draw(utility, c, rng),
        ),
        "DINA EM": (items(DINA()), EM(), binary),
        "DINA VB": (items(DINA()), VB(), binary),
        "G-DINA EM": (items(GDINA()), EM(), binary),
    }


def fitted(spec: Model, data: pd.DataFrame, method: Any) -> Any:
    """Fit without standard errors."""
    return fit(spec, data, method=method, **({"se": None} if isinstance(method, EM) else {}))


def accuracy_table() -> None:
    """Print the estimated and the actual accuracy and consistency of the patterns."""
    print(f"{'':12s} {'N':>6s}  accuracy: estimated actual   consistency: estimated actual")
    for name, (spec, method, respond) in cases().items():
        for n_persons, n_replicates in N_REPLICATES.items():
            rows = []
            for seed in range(n_replicates):
                rng = np.random.default_rng([n_persons, seed])
                classes = rng.integers(len(PATTERNS), size=n_persons)
                data, again = respond(classes, rng), respond(classes, rng)
                result = fitted(spec, data, method)
                table = result.classification_accuracy(data).patterns.iloc[0]
                first = result.score(data, method="MAP").to_numpy()
                second = result.score(again, method="MAP").to_numpy()
                rows.append(
                    [
                        table["accuracy"],
                        (first == PATTERNS[classes]).all(axis=1).mean(),
                        table["consistency"],
                        (first == second).all(axis=1).mean(),
                    ]
                )
            a, b, c, d = np.mean(rows, axis=0)
            print(f"{name:12s} {n_persons:6d} {a:19.3f} {b:6.3f} {c:25.3f} {d:6.3f}")


def lr_size(n_persons: int = 2000, n_replicates: int = 500) -> None:
    """Print the rejection rate of a true restriction and the mean of the statistic."""
    restricted_options = {
        **CODED,
        "i1": ["000", "000", "110"],
        "i3": ["000", "000", "000", "110"],
    }
    tables = coded_probs(restricted_options)
    specs = [Model.mc_dina(q_matrix=q_frame(q)) for q in (restricted_options, CODED)]
    tests = []
    for seed in range(n_replicates):
        rng = np.random.default_rng(seed)
        data = draw(tables, rng.integers(len(PATTERNS), size=n_persons), rng)
        fits = [fit(spec, data, method=EM(tol=1e-8, max_iter=20000), se=None) for spec in specs]
        tests.append(lr_test(*fits).loc["full", ["x2", "df", "p"]].to_numpy(dtype=float))
    x2, df, p = np.array(tests).T
    print(
        f"N = {n_persons}, {n_replicates} data sets: df {df[0]:.0f}, mean x2 {x2.mean():.2f}, "
        f"variance {x2.var():.1f}, rejected at 5%: {(p < 0.05).mean():.3f}"
    )


if __name__ == "__main__":
    lr_size() if "--lr" in sys.argv else accuracy_table()

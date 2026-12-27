"""Compare the ability link by polytomous attributes with the R package plink.

The attributes of two higher-order fits are given to ``plink::plink()`` as the common items of two
generalised partial credit forms (a binary attribute as an item with two categories) with the
quadrature of the target. Its criteria are those of Kim and Lee (2006): the squared differences of
all category curves (``HB``) and of the expected scores (``SL``). It counts a binary item by one
curve and a polytomous item by all of its curves, where flexpydcm takes half the sum over all
levels; ``HB`` is therefore only compared for the polytomous attributes. plink gives no
standard errors, no minimum distance method, and rounds the constants to 6 decimals.

Run with ``uv run python benchmarks/compare_polytomous_ability_linking.py``; ``--write-reference``
saves the results for ``tests/test_polytomous_ability_linking.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from compare_polytomous_higher_order import direct_class_probs  # noqa: E402

from flexpydcm import (  # noqa: E402
    DINA,
    EM,
    FitResult,
    HigherOrder,
    Model,
    fit,
    link_abilities,
    simulate,
)

R_SCRIPT = r"""
suppressMessages({library(plink); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
x <- fromJSON(file.path(dir, "in.json"), simplifyVector = FALSE)
all <- unlist(x$levels)
constants <- function(chosen) {
levels <- all[chosen]
form <- function(f) {
  a <- unlist(f$slopes)
  out <- matrix(NA, length(levels), max(levels))
  for (k in seq_along(levels)) {
    j <- chosen[k]
    out[k, seq_len(levels[k])] <- c(a[j], -unlist(f$steps[[j]]) / a[j])
  }
  out
}
K <- length(levels)
binary <- which(levels == 2)
poly <- if (length(binary)) {
  as.poly.mod(K, c("drm", "gpcm"), list(binary, which(levels > 2)))
} else as.poly.mod(K, "gpcm")
pars <- as.irt.pars(list(form(x$target), form(x$source)), common = matrix(seq_len(K), K, 2),
                    cat = list(levels, levels), poly.mod = list(poly, poly))
weight <- as.weight(theta = unlist(x$nodes), weight = unlist(x$weights))
fitted <- plink(pars, method = c("HB", "SL"), weights.t = weight, base.grp = 1,
                control = list(rel.tol = 1e-15, x.tol = 1e-12, abs.tol = 0))
found <- fitted@constants
if (is.list(found[[1]])) found <- found[[1]]
list(haebara = as.list(found$HB), stocking_lord = as.list(found$SL))
}
out <- list(polytomous = constants(which(all > 2)),
            all = constants(seq_along(all))["stocking_lord"])
write(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("plink")), "\n")
"""

LEVELS = (3, 2, 4, 3)
STEPS = [[0.6, -0.7], [0.1], [0.8, 0.0, -0.9], [0.3, 0.2]]
SLOPES = np.array([1.4, 1.6, 1.0, 1.2])
A, B = 0.8, 0.5
ATTRIBUTES = {"polytomous": ["A1", "A3", "A4"], "all": ["A1", "A2", "A3", "A4"]}
REFERENCE_PATH = (
    Path(__file__).parents[1] / "tests" / "reference" / "polytomous_ability_linking.json"
)


def form(levels: tuple[int, ...], name: str, *, slopes: str = "free", n_items: int = 4) -> Model:
    """Return ``n_items`` DINA items for every level above 0 of every attribute."""
    rows = [
        [m if k == j else 0 for j in range(len(levels))]
        for _ in range(n_items)
        for k, top in enumerate(levels)
        for m in range(1, top)
    ]
    q = pd.DataFrame(
        rows,
        index=[f"{name}{j + 1}" for j in range(len(rows))],
        columns=[f"A{k + 1}" for k in range(len(levels))],
    )
    spec = Model.uniform(DINA(), q_matrix=q, attribute_levels=levels)
    return spec.with_latent(HigherOrder(slopes=slopes))  # type: ignore[arg-type]


def class_probs(
    levels: tuple[int, ...], steps: list[list[float]], slopes: Any, mean: float, sd: float
) -> np.ndarray:
    """Class proportions of the population whose ability is N(mean, sd^2)."""
    moved = [[d + mean * a for d in row] for row, a in zip(steps, slopes, strict=True)]
    probs: np.ndarray = direct_class_probs(levels, moved, sd * np.asarray(slopes))
    return probs / probs.sum()


def fit_forms(n_persons: int = 3000) -> list[FitResult]:
    """Fit two forms without common items, answered by the populations N(B, A^2) and N(0, 1)."""
    results = []
    for seed, (name, mean, sd) in enumerate([("s", B, A), ("t", 0.0, 1.0)]):
        spec = form(LEVELS, name)
        proportions = class_probs(LEVELS, STEPS, SLOPES, mean, sd)
        data = simulate(spec, n_persons, class_probs=proportions, seed=seed)
        results.append(fit(spec, data.responses, method=EM(tol=1e-8, max_iter=5000)))
    return results


def r_input(result: FitResult) -> dict[str, object]:
    """Return the steps of every attribute and the slopes."""
    values = result.latent["estimate"].to_numpy()
    parts = np.split(values, np.cumsum([top - 1 for top in LEVELS]))
    return {"steps": [part.tolist() for part in parts[:-1]], "slopes": parts[-1].tolist()}


def run_r(source: FitResult, target: FitResult) -> dict[str, dict[str, dict[str, float]]]:
    """Return the constants of plink by the attributes used and the method."""
    design = target._design
    inputs = {
        "levels": LEVELS,
        "source": r_input(source),
        "target": r_input(target),
        "nodes": design.nodes.tolist(),
        "weights": np.exp(design.log_weights).tolist(),
    }
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "in.json").write_text(json.dumps(inputs))
        (Path(folder) / "script.R").write_text(R_SCRIPT)
        done = subprocess.run(
            ["Rscript", str(Path(folder) / "script.R"), folder],
            check=True,
            capture_output=True,
            text=True,
        )
        print("plink", done.stdout.strip())
        result: dict[str, dict[str, dict[str, float]]] = json.loads(
            (Path(folder) / "out.json").read_text()
        )
    return result


if __name__ == "__main__":
    fits = fit_forms()
    reference = run_r(*fits)
    for chosen, methods in reference.items():
        for method, expected in methods.items():
            ours = link_abilities(*fits, attributes=ATTRIBUTES[chosen], method=method)  # type: ignore[arg-type]
            print(chosen, method, {k: (getattr(ours, k), v) for k, v in expected.items()})
    print(link_abilities(*fits))
    if "--write-reference" in sys.argv:
        REFERENCE_PATH.write_text(json.dumps(reference, indent=1) + "\n")

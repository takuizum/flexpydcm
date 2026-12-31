"""Compare the linking of the ability of higher-order models with the R package equateIRT.

``equateIRT::direc()`` gets the intercepts, slopes and covariance matrices of the attributes of two
fits, as if they were the common items of two 2PL forms, and returns the constants of the Haebara
and Stocking-Lord methods with standard errors. equateIRT has no minimum distance method.
``equateIRT::chainec()`` follows the links of three forms, of which only neighbours are linked.

Run with ``uv run python benchmarks/compare_ability_linking.py``; ``--write-reference`` saves the
results for ``tests/test_ability_linking.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import (  # noqa: E402
    DINA,
    EM,
    FitResult,
    HigherOrder,
    Model,
    chain_ability_links,
    fit,
    link_abilities,
    simulate,
)
from flexpydcm._design import attribute_patterns  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(equateIRT); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
x <- fromJSON(file.path(dir, "in.json"))
coefficients <- lapply(x[c("source", "target")], function(f) {
  m <- cbind(f$intercept, f$slope); rownames(m) <- f$name; m })
mods <- modIRT(coef = coefficients, var = lapply(x[c("source", "target")], `[[`, "vcov"),
               names = c("s", "t"), display = FALSE)
out <- lapply(c(haebara = "Haebara", stocking_lord = "Stocking-Lord"), function(method) {
  link <- direc(mods, which = c("s", "t"), method = method, nq = 60)
  list(A = link$A, B = link$B, A_se = sqrt(link$varAB[1, 1]), B_se = sqrt(link$varAB[2, 2]))
})
write(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("equateIRT")), "\n")
"""

CHAIN_SCRIPT = r"""
suppressMessages({library(equateIRT); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
x <- fromJSON(file.path(dir, "in.json"))
coefficients <- lapply(x, function(f) {
  m <- cbind(f$intercept, f$slope); rownames(m) <- f$name; m })
mods <- modIRT(coef = coefficients, var = lapply(x, `[[`, "vcov"), names = names(x),
               display = FALSE)
out <- lapply(c(haebara = "Haebara", stocking_lord = "Stocking-Lord"), function(method) {
  links <- alldirec(mods, method = method, nq = 60, direction = "forward")
  chain <- chainec(r = length(x), direclist = links, pths = names(x))[[1]]
  list(A = chain$A, B = chain$B, A_se = sqrt(chain$varAB[1, 1]), B_se = sqrt(chain$varAB[2, 2]),
       cov = chain$varAB[1, 2])
})
write(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(dir, "out.json"))
cat(as.character(packageVersion("equateIRT")), "\n")
"""

SLOPES = np.array([1.5, 1.0, 2.0, 1.2, 1.8])
INTERCEPTS = np.array([0.6, -0.4, 0.2, 1.0, -0.8])
A, B = 0.8, 0.5
CHAIN = {"first": (1.0, 0.7), "second": (0.5, 0.8), "third": (0.0, 1.0)}
"""Mean and standard deviation of the ability in the populations of the chain."""
CHAIN_SLOPES = np.array([1.5, 1.0, 2.0, 1.2, 1.8, 1.4, 1.6])
CHAIN_INTERCEPTS = np.array([0.6, -0.4, 0.2, 0.9, -0.8, 0.0, 0.4])
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "ability_linking.json"
CHAIN_PATH = REFERENCE_PATH.with_name("ability_chain.json")


def class_probs(slopes, intercepts, mean=0.0, sd=1.0):  # type: ignore[no-untyped-def]
    """Class proportions of a higher-order model with ability N(mean, sd^2)."""
    nodes = np.linspace(-8, 8, 201)
    weights = np.exp(-0.5 * nodes**2)
    eta = np.outer(mean + sd * nodes, slopes) + intercepts
    p = 1 / (1 + np.exp(-eta))
    patterns = attribute_patterns(len(slopes))
    given = np.where(patterns[:, None, :] == 1, p, 1 - p).prod(axis=2)
    return given @ weights / weights.sum()


def form(
    n_attributes: int, name: str = "x", *, slopes: str = "free", n_blocks: int = 4, first: int = 0
) -> Model:
    """Return DINA items that each measure one attribute, or two neighbours in every third block.

    The attributes are numbered from ``first`` + 1.
    """
    single = np.eye(n_attributes, dtype=int)
    double = single | np.roll(single, 1, axis=1)
    rows = np.vstack([double if b % 3 == 2 else single for b in range(n_blocks)])
    index = [f"{name}{j + 1}" for j in range(len(rows))]
    columns = [f"A{first + k + 1}" for k in range(n_attributes)]
    spec = Model.uniform(DINA(), q_matrix=pd.DataFrame(rows, index=index, columns=columns))
    return spec.with_latent(HigherOrder(slopes=slopes))  # type: ignore[arg-type]


def fit_forms(n_persons: int = 3000) -> list[FitResult]:
    """Fit two forms without common items, answered by the populations N(B, A^2) and N(0, 1)."""
    results = []
    for seed, (name, mean, sd) in enumerate([("s", B, A), ("t", 0.0, 1.0)]):
        spec = form(5, name)
        data = simulate(
            spec, n_persons, class_probs=class_probs(SLOPES, INTERCEPTS, mean, sd), seed=seed
        )
        results.append(fit(spec, data.responses, method=EM(tol=1e-8, max_iter=5000)))
    return results


def fit_chain(n_persons: int = 3000, seed: int = 0) -> dict[str, FitResult]:
    """Fit three forms with the attributes 1 to 5, 2 to 6 and 3 to 7."""
    results = {}
    for i, (name, (mean, sd)) in enumerate(CHAIN.items()):
        spec = form(5, name, first=i)
        proportions = class_probs(CHAIN_SLOPES[i : i + 5], CHAIN_INTERCEPTS[i : i + 5], mean, sd)
        data = simulate(spec, n_persons, class_probs=proportions, seed=100 + 3 * seed + i)
        results[name] = fit(spec, data.responses, method=EM(tol=1e-8, max_iter=5000))
    return results


def r_input(result: FitResult) -> dict[str, object]:
    """Return the estimates and their covariance: all intercepts, then all slopes, as modIRT()."""
    K = len(result.spec.attribute_names)
    values = result.latent["estimate"].to_numpy()
    offset = len(result.free_parameters) - 2 * K
    assert result.vcov is not None
    return {
        "name": list(result.spec.attribute_names),
        "intercept": values[:K].tolist(),
        "slope": values[K:].tolist(),
        "vcov": result.vcov[offset:, offset:].tolist(),
    }


def run_r(fits: dict[str, FitResult], script: str) -> dict[str, dict[str, float]]:
    """Return the constants of equateIRT for every method."""
    with tempfile.TemporaryDirectory() as folder:
        inputs = {name: r_input(result) for name, result in fits.items()}
        (Path(folder) / "in.json").write_text(json.dumps(inputs))
        (Path(folder) / "script.R").write_text(script)
        done = subprocess.run(
            ["Rscript", str(Path(folder) / "script.R"), folder],
            check=True,
            capture_output=True,
            text=True,
        )
        print("equateIRT", done.stdout.strip())
        result: dict[str, dict[str, float]] = json.loads((Path(folder) / "out.json").read_text())
    return result


if __name__ == "__main__":
    fits = fit_forms()
    reference = run_r(dict(zip(("source", "target"), fits, strict=True)), R_SCRIPT)
    for method, expected in reference.items():
        ours = link_abilities(*fits, method=method)  # type: ignore[arg-type]
        print(method, {k: (getattr(ours, k), v) for k, v in expected.items()})
    print(link_abilities(*fits))
    forms = fit_chain()
    chain_reference = run_r(forms, CHAIN_SCRIPT)
    for method, expected in chain_reference.items():
        chain = chain_ability_links(forms, method=method)  # type: ignore[arg-type]
        print(method, expected, chain.vcov[0, 1], chain, sep="\n")
    print(chain_ability_links(forms))
    if "--write-reference" in sys.argv:
        CHAIN_PATH.write_text(json.dumps(chain_reference, indent=1) + "\n")
        REFERENCE_PATH.write_text(json.dumps(reference, indent=1) + "\n")

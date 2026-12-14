r"""Compare the classification accuracy of sequential models with R GDINA ``CA()``.

The data are GDINA's ``sim21seqDINA`` (see ``compare_sequential.py``; 40 steps, 5 attributes).
Cases: the sequential DINA and G-DINA, and the G-DINA with 5% of the responses set missing.
The accuracy of the patterns (``tau``), of the attributes (``tau_k``) and by class (``tau_l``)
and the classification matrix (``CCM``) of ``CA(fit, what = "MAP")`` are compared with
flexpydcm's statistics evaluated at GDINA's estimates (its processing functions ``LCpf.parm``
and class proportions), and with ``classification_accuracy()`` of flexpydcm's own fit.

The consistency is not comparable: GDINA's ``gamma`` is the probability that two draws from a
person's posterior agree, :math:`N^{-1}\sum_i\sum_c r_{ic}^2` (and ``gamma_k`` the same for the
mastery of an attribute), while flexpydcm estimates the agreement of two classifications from
the classification matrix (Cui, Gierl & Chang, 2012), as R CDM does; the two differ by about
0.07 here. GDINA's formula applied to flexpydcm's posterior is compared instead, which checks
the posterior only.

Run with ``uv run python benchmarks/compare_sequential_classification.py``;
``--write-reference`` saves the R results for ``tests/test_sequential_classification.py``,
which then runs without R (the data are in ``tests/reference/sequential.json``).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).parent))
from compare_sequential import load, missing_mask  # noqa: E402

from flexpydcm import DINA, EM, GDINA, FitResult, ItemModel, Model, _core, fit  # noqa: E402
from flexpydcm._classification import classification_statistics  # noqa: E402
from flexpydcm._data import expand_responses, prepare_responses  # noqa: E402
from flexpydcm._design import attribute_patterns, compile_design  # noqa: E402

R_SCRIPT = r"""
suppressMessages({library(GDINA); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
data <- sim21seqDINA
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
out <- list()
for (case in cases) {
  X <- data$simdat
  if (case$missing) {
    M <- as.matrix(read.csv(file.path(dir, "missing.csv"), header = FALSE))
    X[M == 1] <- NA
  }
  f <- GDINA(X, data$simQ, model = case$model, sequential = TRUE, verbose = 0,
             control = list(conv.crit = 1e-10, maxitr = 20000))
  ca <- CA(f, what = "MAP")
  out[[case$name]] <- list(
    patterns = extract(f, "attributepattern"),
    step_probs = unname(extract(f, "LCpf.parm")),
    class_probs = c(extract(f, "posterior.prob")),
    tau = unbox(ca$tau), gamma = unbox(ca$gamma), tau_k = unname(ca$tau_k),
    gamma_k = unname(ca$gamma_k), tau_l = unname(ca$tau_l), ccm = unname(ca$CCM))
}
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

CASES: dict[str, tuple[ItemModel, bool]] = {
    "dina": (DINA(), False),
    "gdina": (GDINA(), False),
    "gdina_missing": (GDINA(), True),
}
"""Case name: (item model, 5% missing responses)."""
DATA_PATH = Path(__file__).parents[1] / "tests" / "reference" / "sequential.json"
REFERENCE_PATH = DATA_PATH.with_name("sequential_classification.json")


def case_data(name: str) -> tuple[Model, pd.DataFrame]:
    """Model specification and responses of a case."""
    responses, q_matrix = load(json.loads(DATA_PATH.read_text())["data"])
    item_model, missing = CASES[name]
    if missing:
        responses = responses.mask(missing_mask(responses.shape))
    return Model.sequential(item_model, q_matrix=q_matrix), responses


def class_order(r: dict[str, Any]) -> list[int]:
    """Positions of flexpydcm's classes among GDINA's."""
    r_patterns = np.asarray(r["patterns"])
    return [
        int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
        for row in attribute_patterns(r_patterns.shape[1])
    ]


def gdina_statistics(r: dict[str, Any]) -> dict[str, np.ndarray]:
    """GDINA's statistics with the classes in flexpydcm's order."""
    order = class_order(r)
    return {
        "tau": np.asarray(r["tau"]),
        "gamma": np.asarray(r["gamma"]),
        "tau_k": np.asarray(r["tau_k"]),
        "gamma_k": np.asarray(r["gamma_k"]),
        "tau_l": np.asarray(r["tau_l"])[order],
        "ccm": np.asarray(r["ccm"])[np.ix_(order, order)],
    }


def at_estimates(name: str, r: dict[str, Any]) -> dict[str, np.ndarray]:
    """flexpydcm's statistics (MAP classification) of a case at GDINA's estimates."""
    spec, data = case_data(name)
    design = compile_design(spec)
    order = class_order(r)
    step_probs = jnp.asarray(np.asarray(r["step_probs"])[:, order])
    class_probs = np.asarray(r["class_probs"])[order]
    responses, observed, _ = prepare_responses(spec, data)
    responses, observed = expand_responses(
        design, responses, observed, np.zeros(len(responses), dtype=int)
    )
    posterior = np.asarray(
        _core.class_posterior(
            jnp.log(step_probs),
            jnp.log1p(-step_probs),
            jnp.log(jnp.asarray(class_probs)),
            jnp.asarray(responses),
            jnp.asarray(observed),
        )[0]
    )
    tau, consistency, tau_k, attribute_consistency, tau_l, ccm = classification_statistics(
        posterior, posterior.argmax(axis=1), class_probs, design.patterns
    )
    mastery = posterior @ design.patterns
    return {
        "tau": np.asarray(tau),
        "tau_k": tau_k,
        "tau_l": tau_l,
        "ccm": ccm,
        # GDINA's formulas of the consistency, from flexpydcm's posterior.
        "gamma": (posterior**2).sum(axis=1).mean(),
        "gamma_k": (mastery**2 + (1 - mastery) ** 2).mean(axis=0),
        # flexpydcm's consistency (another estimator, not compared).
        "consistency": np.asarray(consistency),
        "attribute_consistency": attribute_consistency,
    }


def own_statistics(name: str) -> dict[str, np.ndarray]:
    """``classification_accuracy()`` of flexpydcm's own fit, keyed as GDINA's statistics."""
    accuracy = our_fit(name).classification_accuracy(case_data(name)[1])
    return {
        "tau": accuracy.patterns["accuracy"].to_numpy()[0],
        "tau_k": accuracy.attributes["accuracy"].to_numpy(),
        "tau_l": accuracy.classes["accuracy"].to_numpy(),
        "ccm": accuracy.confusion.to_numpy(),
    }


_fits: dict[str, FitResult] = {}


def our_fit(name: str) -> FitResult:
    """flexpydcm's fit of a case."""
    if name not in _fits:
        spec, responses = case_data(name)
        _fits[name] = fit(spec, responses, method=EM(tol=1e-10, max_iter=20000), se=None)
    return _fits[name]


def run_r() -> tuple[str, dict[str, Any]]:
    """Fit every case with GDINA; return its version and the results."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        (tmp / "cases.json").write_text(
            json.dumps(
                [
                    {"name": name, "model": type(model).__name__, "missing": missing}
                    for name, (model, missing) in CASES.items()
                ]
            )
        )
        np.savetxt(
            tmp / "missing.csv", missing_mask((2000, 21)).astype(int), fmt="%d", delimiter=","
        )
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        ).stdout.split()[-1]
        return f"GDINA {version}", json.loads((tmp / "out.json").read_text())


def main(*, write_reference: bool = False) -> None:
    """Run GDINA and print the largest differences from flexpydcm."""
    version, reference = run_r()
    print(version)
    for name in CASES:
        theirs = gdina_statistics(reference[name])
        at = at_estimates(name, reference[name])
        for label, ours in [("at GDINA's estimates", at), ("own fit", own_statistics(name))]:
            print(
                f"{name}, {label}: max |difference| "
                + ", ".join(
                    f"{key} {np.nanmax(np.abs(ours[key] - theirs[key])):.1e}"
                    for key in theirs
                    if key in ours
                )
            )
        print(
            f"{name}: consistency of the patterns: GDINA's gamma {theirs['gamma']:.4f}, "
            f"flexpydcm's estimator {at['consistency']:.4f}"
        )
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps({"versions": version, "cases": reference}))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

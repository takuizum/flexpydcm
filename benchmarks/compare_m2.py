"""Compare M2, RMSEA2 and SRMSR with R GDINA's ``modelfit()``.

Two comparisons for each case:

- at GDINA's estimates: flexpydcm's statistic evaluated at the item and class probabilities
  that GDINA estimated (saturated latent distribution only, whose parameters map one to one);
- end to end: flexpydcm's own fit, next to GDINA's fit.

Run with ``uv run python benchmarks/compare_m2.py``; ``--write-reference`` saves GDINA's
estimates and statistics for ``tests/test_m2.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import (  # noqa: E402
    ACDM,
    DINA,
    DINO,
    EM,
    GDINA,
    LLM,
    RRUM,
    HigherOrder,
    LogLinear,
    Model,
    fit,
    simulate,
)
from flexpydcm._data import prepare_responses  # noqa: E402
from flexpydcm._design import attribute_patterns, compile_design  # noqa: E402
from flexpydcm._m2 import m2_statistic  # noqa: E402
from flexpydcm._params import FreeParameterization  # noqa: E402
from flexpydcm.fit import build_problem  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(GDINA))
suppressMessages(library(jsonlite))
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
out <- list()
for (case in cases) {
  X <- as.matrix(read.csv(file.path(dir, case$data), header = FALSE, na.strings = "NaN"))
  settings <- list(dat = X, Q = Q, model = case$model, att.dist = case$att_dist, verbose = 0,
                   control = list(conv.crit = 1e-8, maxitr = 5000))
  if (case$att_dist == "higher.order") settings$higher.order <- list(model = "2PL")
  if (case$att_dist == "loglinear") settings$loglinear <- 2
  f <- do.call(GDINA, settings)
  m <- modelfit(f, CI = 0.9)
  out[[case$name]] <- list(
    patterns = extract(f, "attributepattern"),
    item_class_probs = extract(f, "LCprob.parm"),
    class_probs = c(extract(f, "posterior.prob")),
    loglik = c(logLik(f)),
    npar = extract(f, "npar"),
    m2 = c(m$M2), df = m$M2.df, p = c(m$M2.pvalue), rmsea = m$RMSEA2,
    rmsea_ci = m$RMSEA2.CI, srmsr = m$SRMSR)
}
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "gdina.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

Q_MATRIX = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 2 + [[1, 1, 1]] * 2
)

CASES = {
    # name: (flexpydcm item model, latent, GDINA model, GDINA att.dist, missing share)
    "dina": (DINA(), None, "DINA", "saturated", 0.0),
    "dino": (DINO(), None, "DINO", "saturated", 0.0),
    "llm": (LLM(), None, "LLM", "saturated", 0.0),
    "rrum": (RRUM(), None, "RRUM", "saturated", 0.0),
    "dina_missing": (DINA(), None, "DINA", "saturated", 0.1),
    # The margins do not identify these models locally (rank of the Jacobian below the number
    # of parameters), where GDINA keeps df = s - q; only SRMSR is comparable.
    "gdina": (GDINA(), None, "GDINA", "saturated", 0.0),
    "acdm": (ACDM(), None, "ACDM", "saturated", 0.0),
    # With a structured latent distribution GDINA evaluates the margins at the posterior mean
    # class proportions instead of the model-implied ones (and for the log-linear model counts
    # the normalising constant as a parameter); its higher-order estimates also differ (other
    # quadrature). Printed for information only.
    "dina_higher_order": (DINA(), HigherOrder(slopes="free"), "DINA", "higher.order", 0.0),
    "dina_log_linear": (DINA(), LogLinear(max_order=2), "DINA", "loglinear", 0.0),
}

REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "m2.json"
STATISTICS = ("m2", "df", "p", "rmsea", "rmsea_5", "rmsea_95", "srmsr")


def make_data(n_persons: int, missing: float):  # type: ignore[no-untyped-def]
    """Simulate G-DINA data (fixed seed), with a share of responses missing at random."""
    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX)
    data = simulate(spec, n_persons, guessing=0.2, slip=0.15, seed=7).responses
    if missing:
        data = data.mask(np.random.default_rng(8).random(data.shape) < missing)
    return data


def at_estimates(spec: Model, data, item_class_probs, class_probs) -> dict[str, float]:  # type: ignore[no-untyped-def]
    """flexpydcm's statistics at given item and class probabilities (saturated latent)."""
    design = compile_design(spec)
    problem = build_problem(design, *prepare_responses(spec, data)[:2])
    parameterization, theta = FreeParameterization.from_probabilities(
        design, np.asarray(item_class_probs), np.asarray(class_probs)
    )
    values = m2_statistic(parameterization, theta, problem, level=0.9)
    return dict(
        zip(
            STATISTICS,
            [
                values.m2,
                values.df,
                values.p,
                values.rmsea,
                values.rmsea_lower,
                values.rmsea_upper,
                values.srmsr,
            ],
            strict=True,
        )
    )


def main(n_persons: int = 1000, *, write_reference: bool = False) -> None:
    """Fit every case with GDINA and flexpydcm and print the statistics side by side."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        datasets = {}
        cases = []
        for name, (_, _, model, att_dist, missing) in CASES.items():
            datasets[name] = make_data(n_persons, missing)
            np.savetxt(tmp / f"{name}.csv", datasets[name].to_numpy(), delimiter=",", fmt="%g")
            cases.append({"name": name, "data": f"{name}.csv", "model": model,
                          "att_dist": att_dist})  # fmt: skip
        np.savetxt(tmp / "q.csv", Q_MATRIX, fmt="%d", delimiter=",")
        (tmp / "cases.json").write_text(json.dumps(cases))
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        ).stdout.strip()
        r_results = json.loads((tmp / "gdina.json").read_text())

    saved: dict[str, object] = {"gdina_version": version, "q_matrix": Q_MATRIX.tolist()}
    print(f"GDINA {version}, N={n_persons}, J={Q_MATRIX.shape[0]}, K={Q_MATRIX.shape[1]}")
    for name, (item_model, latent, *_) in CASES.items():
        spec = Model.uniform(item_model, q_matrix=Q_MATRIX)
        if latent is not None:
            spec = spec.with_latent(latent)
        data = datasets[name]
        r = r_results[name]
        r_stats = dict(
            zip(
                STATISTICS,
                [r["m2"][0], r["df"][0], r["p"][0], r["rmsea"][0], *r["rmsea_ci"], r["srmsr"][0]],
                strict=True,
            )
        )
        # GDINA's classes are in its own pattern order.
        r_patterns = np.asarray(r["patterns"])
        order = [
            int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
            for row in attribute_patterns(Q_MATRIX.shape[1])
        ]
        item_class_probs = np.asarray(r["item_class_probs"])[:, order]
        class_probs = np.asarray(r["class_probs"])[order]
        ours = fit(spec, data, method=EM(tol=1e-9), se=None)
        ours_stats = ours.m2(data).iloc[0].to_dict()
        rows = {"GDINA": r_stats, "flexpydcm fit": ours_stats}
        if latent is None:
            rows["flexpydcm at GDINA est."] = at_estimates(
                spec, data, item_class_probs, class_probs
            )
        print(f"{name}: loglik GDINA {r['loglik'][0]:.4f}, flexpydcm {ours.loglik:.4f}")
        print("  " + " ".join(f"{s:>10}" for s in STATISTICS))
        for label, values in rows.items():
            print("  " + " ".join(f"{values[s]:10.5f}" for s in STATISTICS) + f"  {label}")
        data_key = "responses_missing" if CASES[name][4] else "responses"
        saved.setdefault(data_key, data.to_numpy().tolist())
        saved[name] = {
            "data": data_key,
            "item_class_probs": item_class_probs.tolist(),
            "class_probs": class_probs.tolist(),
            "loglik": r["loglik"][0],
            "statistics": r_stats,
        }

    if write_reference:
        REFERENCE_PATH.parent.mkdir(exist_ok=True)
        text = json.dumps(saved).replace("NaN", "null")
        REFERENCE_PATH.write_text(text)
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

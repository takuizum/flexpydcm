"""Compare item-level Wald and likelihood ratio tests of reduced models with R GDINA.

The data mix DINA, DINO, ACDM and RRUM items; the saturated G-DINA model is fitted to all of
them. GDINA's ``modelcomp(fit, method = "Wald", Wald.args = list(SE.type = 3))`` (outer
product of gradients) is compared with flexpydcm's Wald statistics evaluated at GDINA's
estimates. For the likelihood ratio tests the reduced models are fitted by ``GDINA()`` with a
tight convergence criterion (``modelcomp(method = "LR")`` stops refitting at GDINA's default
criterion) and the deviances compared with flexpydcm's refits.

Run with ``uv run python benchmarks/compare_item_model_tests.py``; ``--write-reference`` saves
the results for ``tests/test_item_model_tests.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import ACDM, DINA, DINO, EM, GDINA, LLM, RRUM, Model, fit, simulate  # noqa: E402
from flexpydcm._data import prepare_responses  # noqa: E402
from flexpydcm._design import attribute_patterns, compile_design  # noqa: E402
from flexpydcm._params import FreeParameterization  # noqa: E402
from flexpydcm._wald import item_wald_tests  # noqa: E402
from flexpydcm.fit import build_problem, covariance  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(GDINA))
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
control <- list(conv.crit = 1e-8, maxitr = 5000)
f <- GDINA(X, Q, model = "GDINA", verbose = 0, control = control)
wald <- modelcomp(f, method = "Wald", Wald.args = list(SE.type = 3))
models <- c("DINA", "DINO", "ACDM", "LLM", "RRUM")
items <- which(rowSums(Q) > 1)
deviance_reduced <- matrix(NA, length(items), length(models))
for (i in seq_along(items)) {
  for (m in seq_along(models)) {
    model <- rep("GDINA", nrow(Q))
    model[items[i]] <- models[m]
    g <- GDINA(X, Q, model = model, verbose = 0, control = control)
    deviance_reduced[i, m] <- deviance(g)
  }
}
out <- list(patterns = extract(f, "attributepattern"),
            item_class_probs = extract(f, "LCprob.parm"),
            class_probs = c(extract(f, "posterior.prob")),
            deviance = unbox(deviance(f)), items = items - 1, models = models,
            wald_x2 = unname(wald$stats), wald_df = unname(wald$df),
            wald_p = unname(wald$pvalues), wald_adj_p = unname(wald$adj.pvalues),
            deviance_reduced = deviance_reduced)
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

Q_MATRIX = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 2 + [[1, 1, 1]] * 2
)
GENERATING = [DINA(), DINO(), ACDM(), RRUM()]
MODELS = [DINA(), DINO(), ACDM(), LLM(), RRUM()]
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "item_model_tests.json"


def generating_model() -> Model:
    """The model the data are simulated from: reduced models in turn over the items."""
    items = {f"item{j + 1}": GENERATING[j % len(GENERATING)] for j in range(len(Q_MATRIX))}
    return Model.from_items(items, q_matrix=Q_MATRIX)


def wald_at(item_class_probs, class_probs, responses):  # type: ignore[no-untyped-def]
    """flexpydcm's Wald statistics (items x models) at given saturated G-DINA probabilities."""
    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX)
    design = compile_design(spec)
    problem = build_problem(design, *prepare_responses(spec, responses)[:2])
    parameterization, theta = FreeParameterization.from_probabilities(
        design, np.asarray(item_class_probs), np.asarray(class_probs)
    )
    vcov = covariance(parameterization, problem, theta, "opg")
    delta = np.asarray(parameterization.unpack(jnp.asarray(theta), problem)[0])
    item_index, param_index = parameterization.free
    out = []
    for j in np.flatnonzero(Q_MATRIX.sum(axis=1) > 1):
        position = np.flatnonzero(item_index == j)
        out.append(
            item_wald_tests(
                design,
                int(j),
                delta[j, param_index[position]],
                vcov[np.ix_(position, position)],
                MODELS,
            )
        )
    return np.array(out)  # (items, models, [x2, df, p])


def main(n_persons: int = 2000, *, write_reference: bool = False) -> None:
    """Run GDINA and print the largest differences from flexpydcm."""
    responses = simulate(
        generating_model(), n_persons, guessing=0.2, slip=0.15, seed=11
    ).responses.to_numpy()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", responses, fmt="%d", delimiter=",")
        np.savetxt(tmp / "q.csv", Q_MATRIX, fmt="%d", delimiter=",")
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = (
            subprocess.run(
                ["Rscript", str(tmp / "fit.R"), str(tmp)],
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()[-1]
        )
        r = json.loads((tmp / "out.json").read_text())

    r_patterns = np.asarray(r["patterns"])
    order = [
        int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
        for row in attribute_patterns(Q_MATRIX.shape[1])
    ]
    item_class_probs = np.asarray(r["item_class_probs"])[:, order]
    class_probs = np.asarray(r["class_probs"])[order]
    ours = wald_at(item_class_probs, class_probs, responses)
    wald_x2 = np.asarray(r["wald_x2"])
    print(f"GDINA {version}, N={n_persons}")
    print(
        "Wald at GDINA's estimates: max relative difference "
        f"{np.abs(ours[..., 0] / wald_x2 - 1).max():.1e}, "
        f"df equal: {np.array_equal(ours[..., 1], np.asarray(r['wald_df']))}"
    )

    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX)
    result = fit(spec, responses, method=EM(tol=1e-8), se="opg")
    wald = result.item_model_tests(models=MODELS)["x2"].to_numpy().reshape(wald_x2.shape)
    relative = np.abs(wald / wald_x2 - 1).max()
    print(f"Wald, flexpydcm's own fit: max relative difference {relative:.1e}")
    lr = result.item_model_tests(responses, test="lr", models=MODELS)
    r_lr = np.asarray(r["deviance_reduced"]) - r["deviance"]
    print(
        f"LR: deviance of the full model differs by {abs(result.deviance - r['deviance']):.1e}, "
        f"max |LR difference| {np.abs(lr['x2'].to_numpy().reshape(r_lr.shape) - r_lr).max():.1e}"
    )

    if write_reference:
        saved = {
            "gdina_version": version,
            "q_matrix": Q_MATRIX.tolist(),
            "responses": responses.astype(int).tolist(),
            "items": r["items"],
            "models": r["models"],
            "item_class_probs": item_class_probs.tolist(),
            "class_probs": class_probs.tolist(),
            "deviance": r["deviance"],
            "wald_x2": r["wald_x2"],
            "wald_df": r["wald_df"],
            "wald_p": r["wald_p"],
            "wald_adj_p": r["wald_adj_p"],
            "deviance_reduced": r["deviance_reduced"],
        }
        REFERENCE_PATH.parent.mkdir(exist_ok=True)
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

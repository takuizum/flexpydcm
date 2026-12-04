"""Compare outer-product-of-gradients standard errors with R GDINA.

GDINA's ``vcov(fit, SE.type = 3)`` inverts the outer product of the per-person scores of the
item and the saturated latent parameters and keeps the item block, which does not depend on
how the latent distribution is parameterised. flexpydcm's ``se="opg"`` covariance is evaluated
at GDINA's estimates and its item block compared.

Run with ``uv run python benchmarks/compare_se.py``; ``--write-reference`` saves the results
for ``tests/test_se.py``, which then runs without R.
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

from flexpydcm import ACDM, DINA, GDINA, Model, simulate  # noqa: E402
from flexpydcm._data import prepare_responses  # noqa: E402
from flexpydcm._design import attribute_patterns, compile_design  # noqa: E402
from flexpydcm._params import FreeParameterization  # noqa: E402
from flexpydcm.fit import build_problem, covariance  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(GDINA))
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
out <- list()
for (model in c("DINA", "ACDM", "GDINA")) {
  f <- GDINA(X, Q, model = model, verbose = 0, control = list(conv.crit = 1e-8, maxitr = 5000))
  out[[model]] <- list(patterns = extract(f, "attributepattern"),
                       item_class_probs = extract(f, "LCprob.parm"),
                       class_probs = c(extract(f, "posterior.prob")),
                       vcov = unname(as.matrix(vcov(f, SE.type = 3))))
}
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

Q_MATRIX = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 2 + [[1, 1, 1]] * 2
)
ITEM_MODELS = {"DINA": DINA(), "ACDM": ACDM(), "GDINA": GDINA()}
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "se.json"


def opg_item_block(model: str, responses: np.ndarray, item_class_probs, class_probs):  # type: ignore[no-untyped-def]
    """flexpydcm's OPG covariance of the item parameters at given probabilities."""
    spec = Model.uniform(ITEM_MODELS[model], q_matrix=Q_MATRIX)
    design = compile_design(spec)
    problem = build_problem(design, *prepare_responses(spec, responses)[:2])
    parameterization, theta = FreeParameterization.from_probabilities(
        design, np.asarray(item_class_probs), np.asarray(class_probs)
    )
    vcov = covariance(parameterization, problem, theta, "opg")
    n_items = parameterization.n_item_params
    return vcov[:n_items, :n_items]


def main(n_persons: int = 1000, *, write_reference: bool = False) -> None:
    """Fit with GDINA and print the largest relative difference of the item covariances."""
    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX)
    responses = simulate(spec, n_persons, guessing=0.2, slip=0.15, seed=7).responses.to_numpy()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", responses, fmt="%d", delimiter=",")
        np.savetxt(tmp / "q.csv", Q_MATRIX, fmt="%d", delimiter=",")
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        ).stdout.strip()
        r_out = json.loads((tmp / "out.json").read_text())

    saved: dict[str, object] = {
        "gdina_version": version,
        "q_matrix": Q_MATRIX.tolist(),
        "responses": responses.astype(int).tolist(),
    }
    print(f"GDINA {version}, N={n_persons}")
    for model in ITEM_MODELS:
        r = r_out[model]
        r_patterns = np.asarray(r["patterns"])
        order = [
            int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
            for row in attribute_patterns(Q_MATRIX.shape[1])
        ]
        item_class_probs = np.asarray(r["item_class_probs"])[:, order]
        class_probs = np.asarray(r["class_probs"])[order]
        ours = opg_item_block(model, responses, item_class_probs, class_probs)
        theirs = np.asarray(r["vcov"])
        se_ratio = np.sqrt(np.diag(ours) / np.diag(theirs))
        relative = np.abs(ours - theirs).max() / np.abs(theirs).max()
        print(
            f"{model}: SE ratio flexpydcm / GDINA in [{se_ratio.min():.6f}, {se_ratio.max():.6f}], "
            f"max |covariance difference| / max |covariance| {relative:.1e}"
        )
        saved[model] = {
            "item_class_probs": item_class_probs.tolist(),
            "class_probs": class_probs.tolist(),
            "vcov": theirs.tolist(),
        }

    if write_reference:
        REFERENCE_PATH.parent.mkdir(exist_ok=True)
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

"""Compare the item fit statistics with R GDINA's ``itemfit()``.

GDINA approximates the model-implied proportions, correlations and log odds ratios by
simulating responses from the fitted model; flexpydcm computes them exactly. The comparison
is made at GDINA's estimates with ``N.resampling = 4e6`` simulated persons, so the expected
values agree up to simulation error; the observed values and R's ``p.adjust`` agree exactly.

Run with ``uv run python benchmarks/compare_item_fit.py``; ``--write-reference`` saves the
results for ``tests/test_item_fit.py``, which then runs without R.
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

from flexpydcm import GDINA, Model, simulate  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402
from flexpydcm._itemfit import item_fit_tables  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(GDINA))
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
p_values <- scan(file.path(dir, "p.csv"), quiet = TRUE)
out <- list(p_adjust = list(holm = p.adjust(p_values, "holm"), BH = p.adjust(p_values, "BH")))
for (model in c("DINA", "GDINA")) {
  f <- GDINA(X, Q, model = model, verbose = 0, control = list(conv.crit = 1e-8, maxitr = 5000))
  it <- itemfit(f, N.resampling = 4e6, digits = 12)
  out[[model]] <- list(
    patterns = extract(f, "attributepattern"),
    item_class_probs = extract(f, "LCprob.parm"),
    class_probs = c(extract(f, "posterior.prob")),
    p = it$p, r = it$r, logOR = it$logOR, max = unname(it$max.itemlevel.fit))
}
write(toJSON(out, digits = NA, matrix = "rowmajor", dataframe = "columns"),
      file.path(dir, "out.json"))
cat(as.character(packageVersion("GDINA")), "\n")
"""

Q_MATRIX = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 2 + [[1, 1, 1]] * 2
)
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "item_fit.json"


def main(n_persons: int = 1000, *, write_reference: bool = False) -> None:
    """Run GDINA's itemfit and print the largest differences from flexpydcm."""
    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX)
    responses = simulate(spec, n_persons, guessing=0.2, slip=0.15, seed=7).responses.to_numpy()
    p_values = np.random.default_rng(3).uniform(0, 0.2, size=12)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", responses, fmt="%d", delimiter=",")
        np.savetxt(tmp / "q.csv", Q_MATRIX, fmt="%d", delimiter=",")
        np.savetxt(tmp / "p.csv", p_values)
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = subprocess.run(
            ["Rscript", str(tmp / "fit.R"), str(tmp)], capture_output=True, text=True, check=True
        ).stdout.strip()
        r_out = json.loads((tmp / "out.json").read_text())

    saved: dict[str, object] = {
        "gdina_version": version,
        "q_matrix": Q_MATRIX.tolist(),
        "responses": responses.astype(int).tolist(),
        "p_values": p_values.tolist(),
        "p_adjust": r_out["p_adjust"],
    }
    print(f"GDINA {version}, N={n_persons}, J={Q_MATRIX.shape[0]}, K={Q_MATRIX.shape[1]}")
    for model in ("DINA", "GDINA"):
        r = r_out[model]
        r_patterns = np.asarray(r["patterns"])
        order = [
            int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
            for row in attribute_patterns(Q_MATRIX.shape[1])
        ]
        item_class_probs = np.asarray(r["item_class_probs"])[:, order]
        class_probs = np.asarray(r["class_probs"])[order]
        ours = item_fit_tables(
            item_class_probs, class_probs, responses, np.ones_like(responses), p_adjust="holm"
        )
        comparisons = {
            "observed p": (ours.items["proportion"], r["p"]["observed.p"]),
            "expected p": (ours.items["expected_proportion"], r["p"]["expected.p"]),
            "observed r": (ours.pairs["correlation"], r["r"]["observed.r"]),
            "expected r": (ours.pairs["expected_correlation"], r["r"]["expected.r"]),
            "observed logOR": (ours.pairs["log_odds_ratio"], r["logOR"]["observed.logOR"]),
            "expected logOR": (
                ours.pairs["expected_log_odds_ratio"],
                r["logOR"]["expected.logOR"],
            ),
            "|z| proportion": (np.abs(ours.items["z_proportion"]), r["p"]["zstat"]),
            "|z| r": (np.abs(ours.pairs["z_correlation"]), r["r"]["zstat"]),
            "|z| logOR": (np.abs(ours.pairs["z_log_odds_ratio"]), r["logOR"]["zstat"]),
            "max |z| r": (ours.items["max_z_correlation"], np.asarray(r["max"])[:, 2]),
            "max |z| logOR": (ours.items["max_z_log_odds_ratio"], np.asarray(r["max"])[:, 5]),
        }
        print(model)
        for label, (mine, theirs) in comparisons.items():
            difference = np.abs(np.asarray(mine) - np.asarray(theirs, dtype=float)).max()
            print(f"  {label:>16}: max |difference| {difference:.2e}")
        saved[model] = {
            "item_class_probs": item_class_probs.tolist(),
            "class_probs": class_probs.tolist(),
            "p": r["p"],
            "r": r["r"],
            "logOR": r["logOR"],
            "max": r["max"],
        }

    if write_reference:
        REFERENCE_PATH.parent.mkdir(exist_ok=True)
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

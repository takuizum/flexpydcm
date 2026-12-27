"""Compare DIF tests with given anchors, and the purification, with R GDINA.

The data of ``simulate_dif_screen.py`` (seed 1): two groups, and items 1-4 have DIF.

- GDINA's ``dif(method = "LR", anchor.items =, dif.items = "all")`` without anchors and with items
  5-10 as anchors, against ``dif(anchors=, test="lr")``. Both compare the models in which the
  tested item is free and shared, the other non-anchors being free.
- GDINA's forward anchor item search (``FS.args = list(on = TRUE)``; Ma, Terzi & de la Torre,
  2021), against ``dif_screen(scheme="add_sequential", p_adjust="none")``. The procedures differ:
  the search tests every item again in every round, ``"add_sequential"`` only the flagged ones.
  Both start without anchors, so that the first rounds, and the tests against the final anchors
  when these are the same, must agree.

GDINA runs with its default convergence criterion: ``dif(method = "LR", control =)`` of GDINA 2.13.2
does not reach the EM (``control`` partially matches ``control.maxitr`` of an internal function), so
the statistics agree less closely than in ``compare_dif.py``.

Run with ``uv run python benchmarks/compare_dif_screen.py``; ``--write-reference`` saves the
results for ``tests/test_dif_screen.py``, which then runs without R.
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

from simulate_dif_screen import N_DIF, Q_MATRIX, simulate_groups  # noqa: E402

from flexpydcm import EM, dif_screen, fit  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(GDINA))
suppressMessages(library(jsonlite))
args <- commandArgs(trailingOnly = TRUE)
X <- as.matrix(read.csv(file.path(args[1], "x.csv"), header = FALSE))
Q <- as.matrix(read.csv(file.path(args[1], "q.csv"), header = FALSE))
g <- scan(file.path(args[1], "g.csv"), quiet = TRUE)
anchors <- (as.integer(args[2]) + 1):ncol(X)
run <- function(...) {
  sink(nullfile()); on.exit(sink())
  dif(X, Q, group = g, model = "DINA", method = "LR", dif.items = "all", ...)
}
tests <- function(d) list(x2 = d$LRstat, df = d$df, p = d$p.value)
search <- run(FS.args = list(on = TRUE, alpha.level = 0.05, maxit = 10, verbose = FALSE))
out <- list(gdina_version = unbox(as.character(packageVersion("GDINA"))),
            no_anchors = tests(run(anchor.items = NULL)$test),
            anchors = tests(run(anchor.items = anchors)$test),
            search = tests(search$test), n_rounds = unbox(length(search$log.purification)),
            search_anchors = which(search$test$p.value > 0.05))
write(toJSON(out, digits = NA), file.path(args[1], "out.json"))
"""

REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "dif_screen.json"
METHOD = EM(tol=1e-10, max_iter=20000)


def main(*, write_reference: bool = False) -> None:
    """Run GDINA and print the largest differences from flexpydcm."""
    spec, data, group = simulate_groups(1)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", data.to_numpy(), fmt="%d", delimiter=",")
        np.savetxt(tmp / "q.csv", Q_MATRIX, fmt="%d", delimiter=",")
        np.savetxt(tmp / "g.csv", np.unique(group, return_inverse=True)[1] + 1, fmt="%d")
        (tmp / "fit.R").write_text(R_SCRIPT)
        subprocess.run(["Rscript", str(tmp / "fit.R"), str(tmp), str(N_DIF)], check=True)
        r = json.loads((tmp / "out.json").read_text())

    names = list(spec.item_names)
    result = fit(spec, data, group=group, method=METHOD, se=None)
    print(f"GDINA {r['gdina_version']}, N={len(data)}")
    for case, anchors in (("no_anchors", []), ("anchors", names[N_DIF:])):
        ours = result.dif(data, group=group, items=names, anchors=anchors, test="lr")
        print(
            f"{case}: LR max |difference| {np.abs(ours['x2'] - r[case]['x2']).max():.1e}, "
            f"df equal {np.array_equal(ours['df'], r[case]['df'])}"
        )
    screen = dif_screen(
        spec, data, group=group, scheme="add_sequential", test="lr", p_adjust="none",
        method=METHOD, se=None,
    )  # fmt: skip
    first = screen.history[screen.history["round"] == 1]
    print(
        f"purification: anchors {screen.anchor_items}, GDINA {r['search_anchors']}; "
        f"first round max |difference| {np.abs(first['x2'] - r['no_anchors']['x2']).max():.1e}, "
        f"final tests {np.abs(screen.table['x2'] - r['search']['x2']).max():.1e}"
    )
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps(r))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

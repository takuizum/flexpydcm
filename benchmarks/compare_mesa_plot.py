"""Reference values of the mesa plot: the points R GDINA draws for ``plot(Qval(...), item)``.

The responses and the misspecified Q-matrix are those of ``tests/reference/q_validation.json``.
For every item the data of GDINA's ggplot (``type = "best"`` and ``"all"``) are saved.

Run with ``uv run python benchmarks/compare_mesa_plot.py`` (needs R with GDINA and jsonlite);
it writes ``tests/reference/q_mesa_plot.json`` for ``tests/test_plotting.py``.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).parents[1] / "tests" / "reference"

R_SCRIPT = r"""
suppressMessages(library(GDINA))
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
f <- GDINA(X, Q, model = "GDINA", verbose = 0, control = list(conv.crit = 1e-9, maxitr = 10000))
v <- Qval(f, method = "PVAF", eps = 0.95, digits = 15)
pdf(NULL)
points <- function(j, type) {
  plot(v, item = j, type = type)
  d <- ggplot2::last_plot()$data
  list(pattern = as.character(d$q.vector), pvaf = d$PVAF, original = d$original)
}
out <- list(gdina_version = as.character(packageVersion("GDINA")),
            best = lapply(seq_len(nrow(Q)), points, type = "best"),
            all = lapply(seq_len(nrow(Q)), points, type = "all"))
write(toJSON(out, digits = 15, auto_unbox = TRUE), file.path(dir, "out.json"))
"""


def main() -> None:
    data = json.loads((REFERENCE / "q_validation.json").read_text())
    with tempfile.TemporaryDirectory() as directory:
        d = Path(directory)
        np.savetxt(d / "x.csv", np.array(data["responses"]), fmt="%d", delimiter=",")
        np.savetxt(d / "q.csv", np.array(data["wrong_q"]), fmt="%d", delimiter=",")
        (d / "run.R").write_text(R_SCRIPT)
        subprocess.run(["Rscript", str(d / "run.R"), str(d)], check=True)
        out = json.loads((d / "out.json").read_text())
    (REFERENCE / "q_mesa_plot.json").write_text(json.dumps(out) + "\n")
    print(f"wrote {REFERENCE / 'q_mesa_plot.json'} (GDINA {out['gdina_version']})")


if __name__ == "__main__":
    main()

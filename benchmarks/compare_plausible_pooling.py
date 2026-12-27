"""Reference values of Rubin's rules from R ``mitools::MIcombine()`` and ``mice::pool.scalar()``.

Run with ``uv run python benchmarks/compare_plausible_pooling.py`` (needs R with mitools, mice and
jsonlite); it writes ``tests/reference/plausible_pooling.json`` for ``tests/test_plausible.py``.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).parents[1] / "tests" / "reference" / "plausible_pooling.json"

R_SCRIPT = r"""
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
d <- fromJSON(file.path(dir, "in.json"))
Q <- d$estimates; U <- d$variances; M <- nrow(Q); K <- ncol(Q)
pooled <- mitools::MIcombine(lapply(1:M, function(m) Q[m, ]), lapply(1:M, function(m) diag(U[m, ])))
barnard <- lapply(1:K, function(k) mice::pool.scalar(Q[, k], U[, k], n = d$df_complete + 1, k = 1))
out <- list(
  mitools_version = as.character(packageVersion("mitools")),
  mice_version = as.character(packageVersion("mice")),
  estimate = unname(pooled$coefficients), total = unname(diag(pooled$variance)),
  df = unname(pooled$df), df_barnard_rubin = sapply(barnard, function(p) p$df)
)
write(toJSON(out, digits = 15, auto_unbox = TRUE), file.path(dir, "out.json"))
"""


def main() -> None:
    rng = np.random.default_rng(1)
    data = {
        "estimates": (np.array([0.4, -1.2, 2.0]) + 0.15 * rng.standard_normal((5, 3))).tolist(),
        "variances": rng.uniform(0.01, 0.05, (5, 3)).tolist(),
        "df_complete": 98,
    }
    with tempfile.TemporaryDirectory() as directory:
        d = Path(directory)
        (d / "in.json").write_text(json.dumps(data))
        (d / "run.R").write_text(R_SCRIPT)
        subprocess.run(["Rscript", str(d / "run.R"), str(d)], check=True)
        out = json.loads((d / "out.json").read_text())
    REFERENCE.write_text(json.dumps({**data, **out}) + "\n")
    print(f"wrote {REFERENCE}")


if __name__ == "__main__":
    main()

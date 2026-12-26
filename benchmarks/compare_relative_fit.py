"""Compare TLI and CFI of ``m2()`` with R mirt and flexpyirt.

R GDINA and CDM report neither TLI nor CFI. The parts are therefore compared separately, on the
simulated responses of ``tests/reference/m2.json`` (written by ``benchmarks/compare_m2.py``):

- the M2 of the independence model: R mirt's ``M2()`` of its null model (all slopes 0) and
  flexpyirt's ``null_m2()``;
- TLI and CFI given M2: R mirt's formulas applied to R GDINA's M2 of the diagnostic models and
  R mirt's null model, so every number comes from R;
- the same function applied to flexpyirt's M2 of a 2PL fit, against the TLI and CFI that
  ``FitResult.m2()`` of flexpyirt reports.

Run with ``uv run python benchmarks/compare_relative_fit.py``; ``--write-reference`` saves the
values for ``tests/test_relative_fit.py``. flexpyirt is installed by ``uv run --with`` in an
environment of its own.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from flexpydcm._m2 import independence_m2, relative_fit

FLEXPYIRT_COMMIT = "4ec6de88e7924255916f308796bdcb3212d57d83"
REFERENCE_DIR = Path(__file__).parents[1] / "tests" / "reference"
REFERENCE_PATH = REFERENCE_DIR / "relative_fit.json"
MODELS = ("dina", "dino", "llm", "rrum")

R_SCRIPT = r"""
suppressMessages({library(mirt); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
gdina <- fromJSON(file.path(dir, "gdina.json"))
X <- read.csv(file.path(dir, "x.csv"))
null_model <- mirt:::computeNullModel(data = as.matrix(X), group = factor(rep("all", nrow(X))),
                                      key = NULL)
null <- M2(null_model, calcNull = FALSE, quadpts = 2)
indices <- lapply(gdina, function(m) list(
  tli = mirt:::tli(X2 = m$m2, X2.null = null$M2, df = m$df, df.null = null$df),
  cfi = mirt:::cfi(X2 = m$m2, X2.null = null$M2, df = m$df, df.null = null$df)))
write(toJSON(list(version = as.character(packageVersion("mirt")), null_m2 = null$M2,
                  null_df = null$df, indices = indices), digits = NA, auto_unbox = TRUE),
      file.path(dir, "mirt.json"))
"""

FLEXPYIRT_SCRIPT = r"""
import json, sys
from pathlib import Path
import jax
jax.config.update("jax_enable_x64", True)
import pandas as pd
from flexpyirt import Model, TwoPL, fit
from flexpyirt._m2 import null_m2
directory = Path(sys.argv[1])
data = pd.read_csv(directory / "x.csv").astype(int)
null, null_df = null_m2(data.to_numpy())
table = fit(Model.uniform(TwoPL(), items=list(data.columns)), data).m2(data)
row = table.iloc[0] if hasattr(table, "iloc") else table
out = {"null_m2": null, "null_df": null_df}
out["two_pl"] = {key: float(row[key]) for key in ("m2", "df", "tli", "cfi")}
(directory / "flexpyirt.json").write_text(json.dumps(out))
"""


def main(*, write_reference: bool = False) -> None:
    """Compute the values with mirt and flexpyirt and print them next to flexpydcm's."""
    m2_reference = json.loads((REFERENCE_DIR / "m2.json").read_text())
    responses = np.array(m2_reference["responses"], dtype=float)
    statistics = {name: m2_reference[name]["statistics"] for name in MODELS}
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        header = ",".join(f"item{j + 1}" for j in range(responses.shape[1]))
        np.savetxt(tmp / "x.csv", responses, fmt="%d", delimiter=",", header=header, comments="")
        (tmp / "gdina.json").write_text(json.dumps(statistics))
        (tmp / "mirt.R").write_text(R_SCRIPT)
        (tmp / "irt.py").write_text(FLEXPYIRT_SCRIPT)
        subprocess.run(["Rscript", str(tmp / "mirt.R"), str(tmp)], check=True)
        source = f"flexpyirt @ git+https://github.com/takuizum/flexpyirt@{FLEXPYIRT_COMMIT}"
        subprocess.run(
            [
                "uv",
                "run",
                "--no-project",
                "--with",
                source,
                "python",
                str(tmp / "irt.py"),
                directory,
            ],
            check=True,
        )
        saved = {
            "mirt": json.loads((tmp / "mirt.json").read_text()),
            "flexpyirt": {
                "commit": FLEXPYIRT_COMMIT,
                **json.loads((tmp / "flexpyirt.json").read_text()),
            },
        }

    null, null_df = independence_m2(responses, np.ones_like(responses))
    print(f"null M2: flexpydcm {null:.10f} (df {null_df})")
    for source in ("mirt", "flexpyirt"):
        print(f"  {source} {saved[source]['null_m2']:.10f} (df {saved[source]['null_df']})")
    cases = {name: (statistics[name], saved["mirt"]["indices"][name]) for name in MODELS}
    cases["2PL (flexpyirt)"] = (saved["flexpyirt"]["two_pl"],) * 2
    for name, (model, theirs) in cases.items():
        tli, cfi = relative_fit(model["m2"], int(model["df"]), null, null_df)
        print(
            f"{name}: TLI {tli:.10f} vs {theirs['tli']:.10f}, "
            f"CFI {cfi:.10f} vs {theirs['cfi']:.10f}"
        )
    if write_reference:
        REFERENCE_PATH.write_text(json.dumps(saved, indent=1) + "\n")
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

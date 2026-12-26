"""Compare the MCMC diagnostics of flexpydcm.experimental with the R package posterior.

Simulated chains (independent, autocorrelated, shifted, heavy-tailed, of odd length) go to
``posterior::rhat``, ``rhat_basic``, ``ess_basic``, ``ess_bulk``, ``ess_tail``, ``mcse_mean`` and
``mcse_sd``. Needs R with ``posterior`` and ``jsonlite``.

    uv run python benchmarks/compare_gibbs_diagnostics.py                    # print differences
    uv run python benchmarks/compare_gibbs_diagnostics.py --write-reference  # and save them
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from flexpydcm.experimental import diagnostics

REFERENCE = Path(__file__).parents[1] / "tests" / "reference" / "gibbs_diagnostics.json"
NAMES = ("rhat", "rhat_basic", "ess_basic", "ess_bulk", "ess_tail", "mcse_mean", "mcse_sd")

R_SCRIPT = """
args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::fromJSON(args[1], simplifyVector = FALSE)
library(posterior)
out <- lapply(cases, function(chains) {
  x <- sapply(chains, unlist)  # draws x chains
  list(rhat = rhat(x), rhat_basic = rhat_basic(x), ess_basic = ess_basic(x),
       ess_bulk = ess_bulk(x), ess_tail = ess_tail(x), mcse_mean = mcse_mean(x),
       mcse_sd = mcse_sd(x))
})
res <- list(version = as.character(packageVersion("posterior")), values = out)
writeLines(jsonlite::toJSON(res, digits = NA, auto_unbox = TRUE), args[2])
"""


def cases() -> dict[str, np.ndarray]:
    """Chains of shape (n_chains, n_draws), rounded so that the JSON file holds them exactly."""
    rng = np.random.default_rng(0)

    def ar1(n_chains: int, n_draws: int, rho: float) -> np.ndarray:
        x = np.zeros((n_chains, n_draws))
        noise = rng.normal(size=x.shape)
        x[:, 0] = noise[:, 0]
        for t in range(1, n_draws):
            x[:, t] = rho * x[:, t - 1] + np.sqrt(1 - rho**2) * noise[:, t]
        return x

    out = {
        "independent": rng.normal(size=(4, 100)),
        "autocorrelated": ar1(4, 100, 0.8),
        "antithetic": ar1(2, 100, -0.5),
        "shifted": ar1(3, 80, 0.3) + np.array([[0.0], [0.0], [1.5]]),
        "heavy_tailed": rng.standard_cauchy(size=(4, 80)),
        "odd_length": ar1(2, 75, 0.5),
    }
    return {name: x.round(6) for name, x in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-reference", action="store_true")
    write = parser.parse_args().write_reference
    draws = {name: x.tolist() for name, x in cases().items()}
    with tempfile.TemporaryDirectory() as folder:
        script, source, target = (Path(folder) / n for n in ("run.R", "in.json", "out.json"))
        script.write_text(R_SCRIPT)
        source.write_text(json.dumps(draws))
        subprocess.run(["Rscript", str(script), str(source), str(target)], check=True)
        reference = json.loads(target.read_text())
    for case, values in reference["values"].items():
        for name in NAMES:
            ours = getattr(diagnostics, name)(draws[case])
            difference = ours - values[name]
            print(f"{case:15s} {name:11s} R {values[name]:12.6f}  difference {difference:.1e}")
    if write:
        REFERENCE.write_text(json.dumps({**reference, "draws": draws}) + "\n")


if __name__ == "__main__":
    main()

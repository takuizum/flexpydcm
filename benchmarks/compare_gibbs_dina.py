"""Compare the posterior of ``fit_gibbs`` for the DINA model with the R package dina.

``dina::dina()`` (Culpepper & Balamuta) samples the same posterior with fixed priors: Beta(1, 1)
for guessing and slip, truncated to ``guessing < 1 - slip``, and Dir(1) for the class proportions,
the defaults of ``GibbsPriors``. Both run 8 chains, and the first draws of every chain are dropped.

If the posteriors are the same, the 16 chains are exchangeable. The test permutes them between the
two samplers: its statistic sums, over the parameters, the squared difference of the two averages of
the chain means, divided by the variance of the 16 chain means; and the same for the standard
deviations of the chains. The p-value is the share of the 6435 ways to split the chains into two
halves with a statistic at least as large. It holds however slowly the chains mix and however the
parameters depend on each other.

The output of an MCMC run is not a reference value (CONTRIBUTING), so nothing is saved to
``tests/reference/``. Needs R with ``dina``.

    uv run python benchmarks/compare_gibbs_dina.py
    uv run python benchmarks/compare_gibbs_dina.py --wrong-prior  # must be told apart
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import tempfile
import time
import warnings
from pathlib import Path

import jax
import numpy as np
import pandas as pd

from flexpydcm import DINA, BetaPrior, Model, datasets, simulate
from flexpydcm.experimental import ExperimentalWarning, GibbsPriors, diagnostics, fit_gibbs

N_CHAINS = 8
N_WARMUP = 1000
PATTERNS = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]]

R_SCRIPT = """
args <- commandArgs(trailingOnly = TRUE)
suppressMessages(library(dina))
Y <- as.matrix(read.csv(args[1])); Q <- as.matrix(read.csv(args[2]))
n_warmup <- as.integer(args[4]); seed <- as.integer(args[5])
set.seed(seed)
out <- dina(Y = Y, Q = Q, chain_length = n_warmup + as.integer(args[3]))
keep <- -seq_len(n_warmup)
mastery <- simcdm::attribute_classes(ncol(Q))
# mean mastery per person; CLASSES counts from 0
profiles <- sapply(seq_len(ncol(Q)), function(k)
  rowMeans(matrix(mastery[out$CLASSES[, keep] + 1, k], nrow(Y))))
con <- file(args[6], "wb")
writeBin(c(out$GamS[, keep]), con); writeBin(c(out$SigS[, keep]), con)
writeBin(c(out$PIs[, keep]), con); writeBin(c(profiles), con)
writeBin(as.double(c(t(mastery))), con)
close(con)
cat(as.character(packageVersion("dina")))
"""


def cases() -> dict[str, tuple[pd.DataFrame, pd.DataFrame, int]]:
    """Responses, Q-matrix and number of draws per chain."""

    def simulated(n_persons: int, n_items: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        q = pd.DataFrame((PATTERNS * 3)[:n_items], columns=["A1", "A2", "A3"])
        q.index = pd.Index([f"q{j + 1}" for j in range(n_items)])
        spec = Model.uniform(DINA(), q_matrix=q)
        return simulate(spec, n_persons, guessing=0.2, slip=0.15, seed=seed).responses, q

    ecpe = datasets.load_ecpe()
    return {
        "40 persons, 9 items": (*simulated(40, 9, 1), 10000),
        "500 persons, 15 items": (*simulated(500, 15, 2), 10000),
        "ECPE": (ecpe.responses, ecpe.q_matrix, 10000),
    }


def run_r(
    y: pd.DataFrame, q: pd.DataFrame, n_draws: int, seed: int
) -> tuple[str, dict[str, np.ndarray]]:
    """Return the version of dina and the draws, chains x draws x parameters."""
    (n, j), k = y.shape, q.shape[1]
    parts = {"guessing": j, "slip": j, "class_probs": 2**k}
    with tempfile.TemporaryDirectory() as folder:
        script, y_csv, q_csv = (Path(folder) / f for f in ("run.R", "y.csv", "q.csv"))
        script.write_text(R_SCRIPT)
        y.astype(int).to_csv(y_csv, index=False)
        q.astype(int).to_csv(q_csv, index=False)
        targets = [Path(folder) / f"chain{c}.bin" for c in range(N_CHAINS)]
        runs = [
            subprocess.Popen(
                [
                    "Rscript",
                    script,
                    y_csv,
                    q_csv,
                    str(n_draws),
                    str(N_WARMUP),
                    str(100 * seed + c + 1),
                    target,
                ],
                stdout=subprocess.PIPE,
                text=True,
            )
            for c, target in enumerate(targets)
        ]
        versions = [run.communicate()[0] for run in runs]
        if any(run.returncode for run in runs):
            raise RuntimeError("Rscript failed")
        raw = [np.fromfile(target) for target in targets]
    draws: dict[str, list[np.ndarray]] = {name: [] for name in [*parts, "profiles"]}
    for x in raw:
        start = 0
        for name, size in parts.items():
            draws[name].append(x[start : start + size * n_draws].reshape(n_draws, size))
            start += size * n_draws
        draws["profiles"].append(x[start : start + n * k].reshape(k, n).T)
        patterns = x[start + n * k :].reshape(2**k, k).astype(int)
    out = {name: np.stack(x) for name, x in draws.items()}
    # the classes in the order of the binary number of the pattern, first attribute last
    order = np.argsort(patterns @ 2 ** np.arange(k))
    out["class_probs"] = out["class_probs"][..., order]
    return versions[0], out


def permutation_p_value(ours: np.ndarray, theirs: np.ndarray) -> float:
    """Exchangeability of the chains of the two samplers; the arguments are chains x statistics."""
    chains = np.concatenate([ours, theirs])
    scaled = (chains - chains.mean(axis=0)) / chains.std(axis=0, ddof=1)
    # every split once: the first chain is always in the first half
    rest = itertools.combinations(range(1, 2 * N_CHAINS), N_CHAINS - 1)
    halves = np.array([(0, *half) for half in rest])
    statistics = (scaled[halves].sum(axis=1) ** 2).sum(axis=1)  # the scaled values sum to 0
    return float((statistics >= statistics[0] * (1 - 1e-12)).mean())  # split 0: ours, theirs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrong-prior", action="store_true", help="Beta(1, 2) for slip")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    wrong = args.wrong_prior
    jax.config.update("jax_enable_x64", True)
    warnings.simplefilter("ignore", ExperimentalWarning)
    priors = GibbsPriors(slip=BetaPrior(1, 2)) if wrong else GibbsPriors()
    for case, (y, q, n_draws) in cases().items():
        spec = Model.uniform(DINA(), q_matrix=q)
        start = time.perf_counter()
        result = fit_gibbs(
            spec,
            y,
            key=jax.random.key(args.seed),
            n_chains=N_CHAINS,
            n_warmup=N_WARMUP,
            n_draws=n_draws,
            priors=priors,
        )
        seconds = time.perf_counter() - start
        start = time.perf_counter()
        version, theirs = run_r(y, q, n_draws, args.seed)
        print(f"\n{case}: {seconds:.0f} s, R dina {version} {time.perf_counter() - start:.0f} s")
        names = result.summary().loc["class_probs"].index
        patterns = np.array([[int(a) for a in str(c)] for c in names])
        order = np.argsort(patterns @ 2 ** np.arange(q.shape[1]))
        ours = {name: np.asarray(result.draws[name]) for name in ("guessing", "slip")}
        ours["class_probs"] = np.asarray(result.draws["class_probs"])[..., order]
        rows = {}
        for name, x in ours.items():
            y_draws = theirs[name]
            sd = y_draws.std(axis=(0, 1))
            rhats = [[diagnostics.rhat(d[..., i]) for i in range(len(sd))] for d in (x, y_draws)]
            rows[name] = {
                "mean, in sd": np.abs((x.mean(axis=(0, 1)) - y_draws.mean(axis=(0, 1))) / sd).max(),
                "sd, ratio - 1": np.abs(x.std(axis=(0, 1)) / sd - 1).max(),
                "rhat": np.max(rhats[0]),
                "rhat (R)": np.max(rhats[1]),
            }
        print("largest differences")
        print(pd.DataFrame(rows).T.round(4).to_string())
        both = [
            np.concatenate(list(d.values()), axis=2) for d in (ours, {n: theirs[n] for n in ours})
        ]
        for label, statistic in (("means", np.mean), ("standard deviations", np.std)):
            p = permutation_p_value(*(statistic(d, axis=1) for d in both))
            print(f"{label} of {both[0].shape[2]} parameters: p = {p:.4f}")
        profiles = np.abs(result.profiles().to_numpy() - theirs["profiles"].mean(axis=0))
        print(f"mastery probabilities of the persons: largest difference {profiles.max():.4f}")


if __name__ == "__main__":
    main()

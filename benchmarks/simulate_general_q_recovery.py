r"""Recovery of the Q-matrix by ``estimate_general_q_matrix_gibbs()``.

The design is that of Chen, Culpepper & Liang (2020): 20 items and 3 or 4 attributes, of which the
persons have every one if a standard normal variable is positive, with the common correlation
``rho`` between the variables. With :math:`K_j` required attributes, of which the person has
:math:`m`, the success probability is :math:`0.2 + 0.6\, m / K_j`. The Q-matrices are those of the
paper. The paper runs 30,000 warm-up sweeps and 10,000 more and does not give the values of the
priors, so its rates are not reproduced.

Every line of the output is one data set, in JSON:

- ``mode``, ``threshold``, ``probs``: is the estimate the true Q-matrix, up to the order of the
  attributes? The estimates are the posterior mode ``q_matrix``, ``threshold_q_matrix()`` (the rule
  of the paper) and the entries with a posterior probability above 0.5; ``..._entries`` is the
  share of correct entries;
- ``behind``: for every chain, how much its mean log-likelihood is below that of the best;
- ``rhat``: largest R-hat of what does not depend on the order of the attributes.

    uv run python benchmarks/simulate_general_q_recovery.py --n-persons 500 > out.jsonl
    uv run python benchmarks/simulate_general_q_recovery.py --summarize out.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import NormalPrior, align_q_matrix  # noqa: E402
from flexpydcm.errors import ConvergenceWarning  # noqa: E402
from flexpydcm.experimental import (  # noqa: E402
    ExperimentalWarning,
    estimate_general_q_matrix_gibbs,
)

ROWS = {
    3: ["100", "010", "001"] * 3 + ["110", "101", "011"] * 2 + ["110", "101"] + ["111"] * 3,
    4: ["1000", "0100", "0010", "0001"] * 2
    + ["1100", "0110", "0011", "1001", "1010", "0101", "1100", "0011"]
    + ["0111", "1011", "1101", "1110"],
}
Q_MATRICES = {k: np.array([[int(v) for v in row] for row in rows]) for k, rows in ROWS.items()}
RHAT_LIMIT = 1.05
BEHIND_LIMIT = 20.0


def simulate(n_persons: int, rho: float, q: np.ndarray, seed: list[int]) -> np.ndarray:
    """Draw the responses of one data set."""
    rng = np.random.default_rng(seed)
    common, own = rng.standard_normal((n_persons, 1)), rng.standard_normal((n_persons, q.shape[1]))
    mastered = (np.sqrt(rho) * common + np.sqrt(1 - rho) * own > 0).astype(int)
    success = 0.2 + 0.6 * (mastered @ q.T) / q.sum(axis=1)
    return (rng.random(success.shape) < success).astype(float)


def summarize(paths: list[Path]) -> pd.DataFrame:
    """One row per condition."""
    lines = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    rows = []
    names = ["n_attributes", "n_persons", "rho", "sd", "n_warmup", "n_draws"]
    for condition, part in pd.DataFrame(lines).groupby(names):
        if part["data_set"].duplicated().any():
            raise SystemExit(f"{condition}: a data set occurs twice.")
        behind = np.array(part["behind"].tolist()) > BEHIND_LIMIT
        high = (part["rhat"] > RHAT_LIMIT).to_numpy()
        row = dict(zip(names, condition, strict=True)) | {"n": len(part)}
        for name in ("mode", "threshold", "probs"):
            row |= {name: part[name].sum(), f"{name}_entries": part[f"{name}_entries"].mean()}
        rows.append(
            row
            | {
                "chains_behind": behind.sum(),
                "chains": behind.size,
                "runs_behind": behind.any(axis=1).sum(),
                "behind_low_rhat": (behind.any(axis=1) & ~high).sum(),
                "high_rhat": high.sum(),
                "median_rhat": part["rhat"].median(),
                "cpu_seconds": part["cpu_seconds"].median(),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", type=Path, nargs="+", help="print a table of these files")
    parser.add_argument("--n-attributes", type=int, choices=(3, 4), default=3)
    parser.add_argument("--n-persons", type=int, default=500)
    parser.add_argument("--rho", type=float, default=0.0)
    parser.add_argument("--sd", type=float, default=2.0, help="of the prior of the effects")
    parser.add_argument("--first", type=int, default=0, help="number of the first data set")
    parser.add_argument("--n-data-sets", type=int, default=50)
    parser.add_argument("--n-warmup", type=int, default=2000)
    parser.add_argument("--n-draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.summarize:
        print(summarize(args.summarize).to_string(index=False))
        return
    warnings.simplefilter("ignore", ExperimentalWarning)
    warnings.simplefilter("ignore", ConvergenceWarning)  # R-hat is part of the output
    q = Q_MATRICES[args.n_attributes]
    for data_set in range(args.first, args.first + args.n_data_sets):
        condition = [args.n_attributes, args.n_persons, round(100 * args.rho)]
        y = simulate(args.n_persons, args.rho, q, [args.seed, data_set, *condition])
        begin = time.process_time()
        result = estimate_general_q_matrix_gibbs(
            y,
            n_attributes=args.n_attributes,
            key=jax.random.fold_in(jax.random.key(args.seed), data_set),
            n_warmup=args.n_warmup,
            n_draws=args.n_draws,
            effect_prior=NormalPrior(0, args.sd),
        )
        names = ("n_attributes", "n_persons", "rho", "sd", "n_warmup", "n_draws")
        out = {name: getattr(args, name) for name in names} | {"data_set": data_set}
        estimates = {
            "mode": result.q_matrix,
            "threshold": result.threshold_q_matrix(),
            "probs": (result.q_probs > 0.5).astype(int),
        }
        for name, estimate in estimates.items():
            agree = np.asarray(align_q_matrix(estimate.to_numpy(), q)[0]) == q
            out |= {name: bool(agree.all()), f"{name}_entries": float(agree.mean())}
        loglik = result.loglik.mean(axis=1)
        table = result.summary().drop(index=["class_probs", "item_params"], level=0)
        out |= {
            "behind": (loglik.max() - loglik).round(1).tolist(),
            "rhat": float(np.nanmax(table["rhat"])),
            "cpu_seconds": time.process_time() - begin,
        }
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()

r"""Recovery of the Q-matrix by ``estimate_q_matrix_gibbs()`` and ``StochasticVB``.

The design is the one of Chen, Culpepper, Chen & Douglas (2018) with 18 items and 4 attributes: two
identity matrices, the six pairs and the four triples. The attributes are standard normal variables
with the common correlation ``rho``, cut at 0. Guessing and slip are 0.2 here; the values of the
paper, its number of draws and its data are not reproduced.

Every line of the output is one data set, in JSON:

- ``exact``: is the estimate the true Q-matrix, up to the order of the attributes?
- ``entries``: share of correct entries in the order that agrees best with the truth.

and for the Gibbs sampler, with random starting values,

- ``chains``: is the true Q-matrix the one drawn most often in the chain, for every chain?
- ``loglik``: mean marginal log-likelihood of every chain;
- ``rhat``: largest R-hat of what does not depend on the order of the attributes;
- ``prob``: estimated posterior probability of the estimate;
- ``stays``: if the estimate is wrong, is the truth the estimate of chains that start at it?
- ``true_loglik``: the mean marginal log-likelihood of those chains.

    uv run python benchmarks/simulate_q_recovery.py --n-persons 500 --rho 0.15 > out.jsonl
    uv run python benchmarks/simulate_q_recovery.py --summarize out.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
import warnings
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import (  # noqa: E402
    DINA,
    DINO,
    StochasticVB,
    align_q_matrix,
    estimate_q_matrix,
)
from flexpydcm.errors import ConvergenceWarning  # noqa: E402
from flexpydcm.experimental import (  # noqa: E402
    ExperimentalWarning,
    QMatrixGibbsResult,
    estimate_q_matrix_gibbs,
)
from flexpydcm.experimental.gibbs_q import posterior_mode  # noqa: E402

K = 4
MIDDLE = [row for row in itertools.product((0, 1), repeat=K) if sum(row) in (2, 3)]
Q_MATRIX = np.vstack([np.eye(K, dtype=int), np.eye(K, dtype=int), MIDDLE])
TRUE_FORM = posterior_mode(Q_MATRIX[None])[0]
RHAT_LIMIT = 1.05


def simulate(n_persons: int, rho: float, model: str, seed: int, data_set: int) -> np.ndarray:
    """Draw responses; guessing and slip are 0.2."""
    rng = np.random.default_rng([seed, data_set, n_persons, round(100 * rho)])
    common, own = rng.standard_normal((n_persons, 1)), rng.standard_normal((n_persons, K))
    mastered = np.sqrt(rho) * common + np.sqrt(1 - rho) * own > 0
    n_met = mastered.astype(int) @ Q_MATRIX.T
    eta = n_met > 0 if model == "dino" else n_met == Q_MATRIX.sum(axis=1)
    return (rng.random(eta.shape) < np.where(eta, 0.8, 0.2)).astype(float)


def score(estimate: np.ndarray) -> dict[str, Any]:
    """Compare an estimate with the truth."""
    aligned, _ = align_q_matrix(estimate, Q_MATRIX)
    agree = np.asarray(aligned) == Q_MATRIX
    return {"exact": bool(agree.all()), "entries": float(agree.mean())}


def run_gibbs(y: np.ndarray, args: argparse.Namespace, data_set: int) -> dict[str, Any]:
    """Estimate by the Gibbs sampler from random starts, and from the truth after an error."""
    settings = {
        "n_attributes": K,
        "item_model": DINO() if args.model == "dino" else DINA(),
        "constraint": args.constraint,
        "n_warmup": args.n_warmup,
        "n_draws": args.n_draws,
        "n_chains": args.n_chains,
    }
    key = jax.random.fold_in(jax.random.key(args.seed), data_set)
    result = estimate_q_matrix_gibbs(y, key=key, **settings)

    def chains(result: QMatrixGibbsResult) -> list[bool]:
        return [bool((posterior_mode(q)[0] == TRUE_FORM).all()) for q in result.draws["q_matrix"]]

    out = score(result.q_matrix.to_numpy())
    out["chains"] = chains(result)
    out["loglik"] = result.loglik.mean(axis=1).tolist()
    table = result.summary().drop(index="class_probs", level=0)
    out["rhat"] = float(np.nanmax(table["rhat"]))
    out["prob"] = result.q_matrix_prob
    if not out["exact"]:
        again = estimate_q_matrix_gibbs(y, key=key, initial_q=Q_MATRIX, **settings)
        out["stays"] = score(again.q_matrix.to_numpy())["exact"]
        out["true_loglik"] = again.loglik.mean(axis=1).tolist()
    return out


def run_vb(y: np.ndarray, args: argparse.Namespace, data_set: int) -> dict[str, Any]:
    """Estimate by StochasticVB with its default settings."""
    method = StochasticVB(seed=1000 * args.seed + data_set)
    result = estimate_q_matrix(y, n_attributes=K, method=method)
    return score(result.q_matrix.to_numpy())


def summarize(paths: list[Path]) -> pd.DataFrame:
    """One row per condition and method."""
    lines = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    rows = []
    names = ["model", "method", "n_persons", "rho"]
    for condition, part in pd.DataFrame(lines).groupby(names):
        if part["data_set"].duplicated().any():
            raise SystemExit(f"{condition}: a data set occurs twice.")
        row = dict(zip(names, condition, strict=True))
        row |= {"n": len(part), "exact": part["exact"].sum(), "entries": part["entries"].mean()}
        if "chains" in part and part["chains"].notna().all():
            wrong = part[~part["exact"]]
            mixed = np.array([len(set(c)) > 1 for c in part["chains"]])
            high = part["rhat"] > RHAT_LIMIT
            row |= {
                "true_chains": sum(sum(c) for c in part["chains"]),
                "chains": sum(len(c) for c in part["chains"]),
                "chains_disagree": mixed.sum(),
                "disagree_high_rhat": (mixed & high).sum(),
                "high_rhat": high.sum(),
                "wrong_low_rhat": (~wrong["rhat"].gt(RHAT_LIMIT)).sum(),
                "wrong_truth_stays": int(wrong["stays"].astype(bool).sum()) if len(wrong) else 0,
            }
        row["seconds"] = part["seconds"].median()
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", type=Path, nargs="+", help="print a table of these files")
    parser.add_argument("--method", choices=("gibbs", "vb"), default="gibbs")
    parser.add_argument("--model", choices=("dina", "dino"), default="dina")
    parser.add_argument("--constraint", choices=("strict", "two_identities"), default="strict")
    parser.add_argument("--n-persons", type=int, default=500)
    parser.add_argument("--rho", type=float, default=0.0)
    parser.add_argument("--first", type=int, default=0, help="number of the first data set")
    parser.add_argument("--n-data-sets", type=int, default=50)
    parser.add_argument("--n-chains", type=int, default=4)
    parser.add_argument("--n-warmup", type=int, default=1000)
    parser.add_argument("--n-draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.summarize:
        print(summarize(args.summarize).to_string(index=False))
        return
    if args.method == "vb" and args.model == "dino":
        parser.error("StochasticVB is for the DINA model.")
    warnings.simplefilter("ignore", ExperimentalWarning)
    warnings.simplefilter("ignore", ConvergenceWarning)  # R-hat is part of the output
    for data_set in range(args.first, args.first + args.n_data_sets):
        y = simulate(args.n_persons, args.rho, args.model, args.seed, data_set)
        begin = time.perf_counter()
        out = (run_vb if args.method == "vb" else run_gibbs)(y, args, data_set)
        method = args.method if args.method == "vb" else f"gibbs_{args.constraint}"
        condition = {"model": args.model, "method": method, "n_persons": args.n_persons}
        condition |= {"rho": args.rho, "seed": args.seed, "data_set": data_set}
        print(json.dumps(condition | out | {"seconds": time.perf_counter() - begin}), flush=True)


if __name__ == "__main__":
    main()

r"""Compare variational Bayes for the LLM and the log-linear CDM with EM and Gibbs sampling.

The R packages used for the other comparisons have no such method (variationalDCM estimates the
saturated model with Beta priors), so the approximation is
measured against draws from the exact posterior under the same priors, :math:`\mathcal{N}(0, 2^2)`
on the parameters and :math:`\mathrm{Dir}(1)` on the class proportions. For simulated data with 3
attributes and 24 items (12 that require one attribute, 9 two and 3 three) it prints

- the largest and the median distance of the VB means from the Gibbs means, in posterior standard
  deviations (Gibbs), and of the VB means from the EM estimates, in standard errors;
- the ratio of the posterior standard deviations, VB / Gibbs, for the items by the number of
  required attributes and for the class proportions (median, and the range over the parameters);
- the difference of the persons' posterior mastery probabilities (root mean square), and
- the share of the true parameters inside the central 95% intervals of both, over the data sets.

    uv run python benchmarks/compare_vb_llm.py --n-persons 500 1000 4000 --n-data-sets 5
    uv run python benchmarks/compare_vb_llm.py --model lcdm --n-persons 1000 4000
"""

from __future__ import annotations

import argparse
import time

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from flexpydcm import GDINA, LLM, VB, Model, fit, simulate  # noqa: E402
from flexpydcm.experimental import fit_gibbs  # noqa: E402

ONE = np.eye(3, dtype=int)
Q = pd.DataFrame(np.vstack([ONE, ONE, ONE, ONE, *[1 - ONE] * 3, np.ones((3, 3), dtype=int)]))


def compare(model: str, n_persons: int, error: float, seed: int) -> dict[str, np.ndarray | float]:
    """Fit one simulated data set by the three methods."""
    item_model = LLM() if model == "llm" else GDINA(link="logit")
    spec = Model.uniform(item_model, q_matrix=Q, attribute_names=["A", "B", "C"])
    sim = simulate(spec, n_persons, guessing=error, slip=error, seed=seed)
    data = sim.responses
    start = time.perf_counter()
    vb = fit(spec, data, method=VB(tol=1e-7, max_iter=20000, logit_prior="normal"))
    vb_time = time.perf_counter() - start
    start = time.perf_counter()
    gibbs = fit_gibbs(spec, data, key=jax.random.key(seed), n_draws=2000)
    gibbs_time = time.perf_counter() - start
    em = fit(spec, data).parameters
    table, draws = vb.parameters, gibbs.summary()
    names = [f"{i}[{p}]" for i, p in zip(table["item"], table["param"], strict=True)]
    items = draws.loc["item_params"].loc[names]
    classes = draws.loc["class_probs"].loc[list(vb.classes["pattern"])]
    mean, sd = table["mean"].to_numpy(), table["sd"].to_numpy()
    truth = sim.parameters["value"].to_numpy()
    n_required = Q.sum(axis=1).to_numpy()
    required = np.repeat(n_required, n_required + 1 if model == "llm" else 2**n_required)
    low, high = items["q2.5"].to_numpy(), items["q97.5"].to_numpy()
    return {
        "from_gibbs": np.abs(mean - items["mean"].to_numpy()) / items["sd"].to_numpy(),
        "from_em": np.abs(mean - em["estimate"].to_numpy()) / em["se"].to_numpy(),
        "ratio": sd / items["sd"].to_numpy(),
        "required": required,
        "class_ratio": vb.classes["sd"].to_numpy() / classes["sd"].to_numpy(),
        "persons": float(
            np.sqrt(((vb.score(data).to_numpy() - gibbs.profiles().to_numpy()) ** 2).mean())
        ),
        "covered_vb": np.abs(truth - mean) < 1.96 * sd,
        "covered_gibbs": (low < truth) & (truth < high),
        "rhat": float(draws["rhat"].max()),
        "vb_time": vb_time,
        "gibbs_time": gibbs_time,
    }


def main() -> None:
    """Print the comparison for every sample size and item quality."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--model", choices=["llm", "lcdm"], default="llm")
    parser.add_argument("--n-persons", type=int, nargs="+", default=[500, 1000, 4000])
    parser.add_argument("--error", type=float, nargs="+", default=[0.1, 0.2])
    parser.add_argument("--n-data-sets", type=int, default=5)
    args = parser.parse_args()
    for error in args.error:
        for n_persons in args.n_persons:
            runs = [compare(args.model, n_persons, error, seed) for seed in range(args.n_data_sets)]
            every = {k: np.concatenate([np.atleast_1d(r[k]) for r in runs]) for k in runs[0]}
            print(
                f"\n{args.model}, guessing = slip = {error}, {n_persons} persons, {len(runs)} sets"
            )
            for name, label in (("from_gibbs", "Gibbs (SD)"), ("from_em", "EM (SE)")):
                x = every[name]
                print(f"  VB mean - {label}: median {np.median(x):.3f}, max {x.max():.3f}")
            for k in (1, 2, 3):
                x = every["ratio"][every["required"] == k]
                print(
                    f"  SD ratio VB/Gibbs, {k} attribute(s): median {np.median(x):.2f} "
                    f"({x.min():.2f}-{x.max():.2f})"
                )
            x = every["class_ratio"]
            print(f"  SD ratio, classes: median {np.median(x):.2f} ({x.min():.2f}-{x.max():.2f})")
            print(f"  mastery probabilities, RMS difference: {every['persons'].mean():.4f}")
            print(
                f"  95% intervals cover: VB {every['covered_vb'].mean():.3f}, "
                f"Gibbs {every['covered_gibbs'].mean():.3f}"
            )
            print(
                f"  largest R-hat {every['rhat'].max():.3f}; median seconds VB "
                f"{np.median(every['vb_time']):.2f}, Gibbs {np.median(every['gibbs_time']):.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()

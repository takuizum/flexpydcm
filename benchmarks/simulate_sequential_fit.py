"""Rejection rates and power of item_fit(), item_pair_fit() and person_fit(), sequential models.

There is no reference implementation, so the statistics are checked by simulation. The model is a
sequential DINA model with 12 items (6 with 2 steps, 3 with 3, 3 with 1), 3 attributes, guessing
and slip 0.2 and 1,000 persons. The tables give, at the 5% level:

- under the true model, the rejection rates at the estimates and at the generating values;
- the power against local dependence (a random share of the persons repeats the score of item 1
  on item 2), also for the alternative of one row per pair of steps ("all step pairs") instead of
  the pair of steps with the largest |z| and a Bonferroni correction;
- the power against a wrong Q-matrix (step 1 of item 4 requires A3 instead of A1);
- the power of l_z for persons who answer some items at random;
- the rejection rates of the appropriateness tests of Liu, Douglas & Henson (2009) at the
  generating values, for binary items and with the attempted steps as binary items. They are the
  reason why person_fit() reports l_z only for sequential models.

Run with ``uv run python benchmarks/simulate_sequential_fit.py`` (about 3 minutes on one core).
"""

from __future__ import annotations

import argparse
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from flexpydcm import DINA, FitResult, Model, fit, simulate  # noqa: E402
from flexpydcm._itemfit import margin_fit_tables, sequential_item_fit_tables  # noqa: E402
from flexpydcm._padjust import adjust_p  # noqa: E402
from flexpydcm._personfit import appropriateness, lz_sequential  # noqa: E402

STEPS = (2, 2, 2, 2, 2, 2, 3, 3, 3, 1, 1, 1)
Q_ROWS = ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1])
N_PERSONS = 1000
LEVEL = 0.05


def q_matrix() -> pd.DataFrame:
    """One row per step; the q-vectors cycle through ``Q_ROWS``."""
    index = [(f"i{j + 1}", h + 1) for j, n in enumerate(STEPS) for h in range(n)]
    rows = [Q_ROWS[r % len(Q_ROWS)] for r in range(len(index))]
    return pd.DataFrame(
        rows,
        index=pd.MultiIndex.from_tuples(index, names=["item", "step"]),
        columns=["A1", "A2", "A3"],
    )


def rate(p: np.ndarray) -> float:
    """Share of the defined p-values below the level."""
    p = np.asarray(p, dtype=float)
    return float((p[np.isfinite(p)] < LEVEL).mean())


def replicate(seed: int, out: dict[str, list[float]]) -> None:
    """Add the results of one data set to ``out``."""
    q = q_matrix()
    spec = Model.sequential(DINA(), q_matrix=q)
    sim = simulate(spec, N_PERSONS, guessing=0.2, slip=0.2, seed=seed)
    data = sim.responses
    rng = np.random.default_rng([seed, 1])  # independent of the draws of simulate(seed=seed)

    result = fit(spec, data, se=None)
    pairs = result.item_pair_fit(data)
    out["true model, estimates: proportion"].append(rate(result.item_fit(data)["p_proportion"]))
    out["true model, estimates: correlation"].append(rate(pairs["p_correlation"]))
    out["true model, estimates: log odds ratio"].append(rate(pairs["p_log_odds_ratio"]))
    for name in ("correlation", "log_odds_ratio"):
        out[f"true model, estimates: any {name} (Holm)"].append(
            float((pairs[f"adj_p_{name}"] < LEVEL).any())
        )
    out["true model, estimates: l_z"].append(rate(result.person_fit(data)["p_lz"]))

    design = result._design
    scores = data.to_numpy(dtype=float)
    observed = np.ones_like(scores)
    layout = (design.item_source, design.item_step)
    tables = sequential_item_fit_tables(
        sim.item_class_probs, sim.class_probs, *layout, scores, observed, p_adjust="none"
    )
    out["true model, true values: proportion"].append(rate(tables.items["p_proportion"]))
    out["true model, true values: correlation"].append(rate(tables.pairs["p_correlation"]))
    out["true model, true values: log odds ratio"].append(rate(tables.pairs["p_log_odds_ratio"]))
    true_class = (sim.attributes.to_numpy()[:, None] == design.patterns).all(axis=2).argmax(axis=1)
    lz, p_lz = lz_sequential(sim.item_class_probs, *layout, true_class, scores, observed)
    out["true model, true values: l_z"].append(rate(p_lz))
    out["true model, true values: mean of l_z"].append(float(lz.mean()))
    out["true model, true values: variance of l_z"].append(float(lz.var()))

    for share in (0.05, 0.1, 0.15):
        copied = data.copy()
        same = rng.random(N_PERSONS) < share
        copied.loc[same, "i2"] = copied.loc[same, "i1"]
        misfit = fit(spec, copied, se=None)
        pair = misfit.item_pair_fit(copied).iloc[0]
        for name in ("correlation", "log_odds_ratio"):
            for kind in ("p", "adj_p"):
                key = f"dependence {share:.0%}: {kind}_{name}"
                out[key].append(float(pair[f"{kind}_{name}"] < LEVEL))
        p, mine = step_pair_p_values(misfit, copied.to_numpy(dtype=float))
        out[f"dependence {share:.0%}: all step pairs, mean of p < 0.05"].append(rate(p[mine]))
        out[f"dependence {share:.0%}: all step pairs, any adj_p"].append(
            float((adjust_p(p, "holm")[mine] < LEVEL).any())
        )

    wrong = q.copy()
    wrong.loc[("i4", 1)] = [0, 0, 1]
    pairs = fit(Model.sequential(DINA(), q_matrix=wrong), data, se=None).item_pair_fit(data)
    for name in ("correlation", "log_odds_ratio"):
        out[f"wrong Q-matrix: any {name} (Holm)"].append(
            float((pairs[f"adj_p_{name}"] < LEVEL).any())
        )

    random = data.copy()
    answers = np.column_stack([rng.integers(0, n + 1, 100) for n in STEPS])
    at_random = rng.random(answers.shape) < 0.5
    random.iloc[:100] = np.where(at_random, answers, random.iloc[:100])
    flagged = result.person_fit(random)["p_lz"].iloc[:100]
    out["half of the answers at random: l_z"].append(rate(flagged))


def step_pair_p_values(result: FitResult, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """p-values of the log odds ratios of all pairs of steps, and whether they are of i1 and i2."""
    source, step = result._design.item_source, result._design.item_step
    reach = np.array(
        [
            result.item_class_probs[(source == j) & (step <= h)].prod(axis=0)
            for j, h in zip(source, step, strict=True)
        ]
    )
    tables = margin_fit_tables(
        reach @ result.class_probs,
        (reach * result.class_probs) @ reach.T,
        (scores[:, source] >= step).astype(float),
        np.ones((len(scores), len(source))),
        p_adjust="none",
    )
    first, second = source[tables.first_item], source[tables.second_item]
    other = first != second
    return tables.pairs["p_log_odds_ratio"][other], ((first == 0) & (second == 1))[other]


def appropriateness_rates(steps: tuple[int, ...], n_persons: int = 4000) -> dict[str, float]:
    """Rejection rates of the appropriateness tests at the generating values."""
    rng = np.random.default_rng(1)
    source = np.repeat(np.arange(len(steps)), steps)
    patterns = np.array(list(itertools.product([0, 1], repeat=3)))
    q = np.array([Q_ROWS[r % len(Q_ROWS)] for r in range(len(source))])
    success = np.where((q[:, None] <= patterns).all(axis=2), 0.8, 0.2)
    classes = rng.integers(0, len(patterns), n_persons)
    passed = rng.random((n_persons, len(source))) < success[:, classes].T
    attempted = np.ones_like(passed)
    for r in range(1, len(source)):
        if source[r] == source[r - 1]:
            attempted[:, r] = attempted[:, r - 1] & passed[:, r - 1]
    x, w = (passed & attempted).astype(float), attempted.astype(float)
    class_probs = np.full(len(patterns), 1 / len(patterns))
    return {
        name: rate(appropriateness(success, class_probs, x, w, target=target)["p"])
        for name, target in (("high", 1.0), ("low", 0.0))
    }


def main() -> None:
    """Print the tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replications", type=int, default=240)
    parser.add_argument("--seed", type=int, default=0, help="seed of the first data set")
    args = parser.parse_args()
    out: dict[str, list[float]] = defaultdict(list)
    for r in range(args.replications):
        replicate(args.seed + r, out)
    for name, values in out.items():
        error = np.std(values) / np.sqrt(len(values))
        print(f"{name:56s} {np.mean(values):7.4f} (s.e. {error:.4f})")
    for name, steps in (("12 binary items", (1,) * 12), ("sequential items", STEPS)):
        rates = appropriateness_rates(steps)
        print(f"appropriateness, {name}: " + ", ".join(f"{k} {v:.4f}" for k, v in rates.items()))


if __name__ == "__main__":
    main()

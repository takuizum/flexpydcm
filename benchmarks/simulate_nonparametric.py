"""Recovery of the attribute patterns by NPC, GNPC and EM in small and moderate samples.

Responses are simulated from the DINA, A-CDM and G-DINA models (3 attributes, 20 items, uniform
class proportions; guessing = slip = 0.2, except G-DINA with random item probabilities between
guessing 0.1 to 0.3 and slip 0.1 to 0.3 and the partial-mastery probabilities drawn between them),
and the patterns are classified by

- NPC (gate "and", Hamming distance; Chiu & Douglas, 2013),
- GNPC (Chiu, Sun & Bian, 2018),
- EM of the generating item model with the saturated distribution, the MAP pattern,
- EM of the G-DINA model, the MAP pattern.

The table gives the pattern-wise agreement rate (PAR) with the true patterns, averaged over the
replications. Run with ``uv run python benchmarks/simulate_nonparametric.py [n_replications]``.
"""

from __future__ import annotations

import sys
import warnings

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import ACDM, DINA, EM, GDINA, Model, fit, simulate  # noqa: E402
from flexpydcm.errors import ConvergenceWarning  # noqa: E402
from flexpydcm.nonparametric import GNPC, NPC, classify  # noqa: E402

Q = np.array(
    [
        [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
        [1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1],
        [0, 1, 1], [1, 1, 1],
    ]
)  # fmt: skip
SAMPLE_SIZES = (30, 100, 500)


def gdina_data(n_persons: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Responses from G-DINA items with random monotone success probabilities."""
    patterns = np.array([[(m >> (2 - k)) & 1 for k in range(3)] for m in range(8)])
    probs = np.empty((len(Q), 8))
    for j, q in enumerate(Q):
        guess, slip = rng.uniform(0.1, 0.3, size=2)
        mastered = patterns @ q
        required = q.sum()
        partial = np.sort(rng.uniform(guess, 1 - slip, size=required + 1))
        partial[0], partial[-1] = guess, 1 - slip
        # interactions: partial mastery of the same number of attributes may differ
        noise = rng.uniform(-0.05, 0.05, size=8) * ((mastered > 0) & (mastered < required))
        probs[j] = np.clip(partial[mastered] + noise, 0.01, 0.99)
    alpha = rng.integers(0, 8, size=n_persons)
    responses = (rng.random((n_persons, len(Q))) < probs[:, alpha].T).astype(float)
    return responses, patterns[alpha]


def replicate(model: str, n_persons: int, seed: int) -> dict[str, float]:
    """PAR of every method on one data set."""
    rng = np.random.default_rng(seed)
    if model == "G-DINA":
        responses, truth = gdina_data(n_persons, rng)
        generating = GDINA()
    else:
        generating = DINA() if model == "DINA" else ACDM()
        data = simulate(Model.uniform(generating, q_matrix=Q), n_persons, seed=rng)
        responses, truth = data.responses.to_numpy(), data.attributes.to_numpy()
    rates = {
        "NPC": classify(responses, q_matrix=Q, method=NPC(), seed=seed).patterns.to_numpy(),
        "GNPC": classify(responses, q_matrix=Q, method=GNPC(), seed=seed).patterns.to_numpy(),
    }
    for label, item_model in (("EM (true model)", generating), ("EM (G-DINA)", GDINA())):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            result = fit(
                Model.uniform(item_model, q_matrix=Q), responses, method=EM(max_iter=2000), se=None
            )
        rates[label] = result.score(responses, method="MAP").to_numpy()
    return {
        label: float((estimate == truth).all(axis=1).mean()) for label, estimate in rates.items()
    }


def main(n_replications: int = 20) -> None:
    """Print the average PAR for every model, sample size and method."""
    rows = []
    for model in ("DINA", "A-CDM", "G-DINA"):
        for n_persons in SAMPLE_SIZES:
            results = pd.DataFrame(
                [replicate(model, n_persons, seed) for seed in range(n_replications)]
            )
            rows.append({"model": model, "N": n_persons, **results.mean().round(3).to_dict()})
            print(rows[-1], flush=True)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)

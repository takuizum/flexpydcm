"""Local equating under the simulation conditions of Xin and Zhang (2015).

Both forms have 36 DINA items for 6 independent attributes (64 patterns) and no common items: 12
items each that require one, two and three attributes. Guessing and slip are drawn from U(0.05,
0.25) for every item of each form. The attributes follow a higher-order model,

    P(alpha_k = 1 | theta) = logistic(1.7 (theta - lambda_0k)),  lambda_0 = -1, -0.5, ..., 1.5,

with theta ~ N(mu, 1). The estimates come from the DINA model fitted by EM. The bias of an equated
score is its expectation given the true pattern and the score, minus the true transformation of that
pattern (their Eq. 7). The expectation is taken over 10 new sets of answers of every person of the
new form, whose pattern is estimated from them; scores with a probability below 1e-4 in a pattern
are left out.

What the paper leaves open or could not be taken from it was chosen here: the Q-matrix (balanced
over the attributes, the same for both forms, not that of the paper), new item parameters in every
replication, the MAP estimate of the pattern, a saturated distribution of the patterns in the fit,
the uniform spread of the discrete scores, and that an error reverses an answer (in the data and in
the new answers). The paper shows its results in figures, so only its conclusions can be compared.

Run with ``uv run python benchmarks/simulate_local_equating.py [replications]``.
"""

from __future__ import annotations

import sys

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from compare_ability_linking import class_probs  # noqa: E402

from flexpydcm import DINA, EM, Model, equate_observed_scores, fit  # noqa: E402
from flexpydcm._design import attribute_patterns, pattern_labels  # noqa: E402
from flexpydcm._equating import equipercentile, lord_wingersky  # noqa: E402

K = 6
THRESHOLDS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
PATTERNS = attribute_patterns(K)
LABELS = list(pattern_labels(PATTERNS))
STEPS = [(0,), (0,), (0, 1), (0, 2), (0, 1, 2), (0, 1, 3)]
"""Attributes of the first item of every block; the other 5 items shift them cyclically."""
Q = np.array([[int((k - s) % K in block) for k in range(K)] for block in STEPS for s in range(K)])
CONDITIONS = {
    "equivalent groups, N=10000": (0.0, 0.0, 10_000, 0.0),
    "equivalent groups, N=5000": (0.0, 0.0, 5_000, 0.0),
    "equivalent groups, N=1000": (0.0, 0.0, 1_000, 0.0),
    "new low, old medium, N=10000": (-0.5, 0.0, 10_000, 0.0),
    "new high, old low, N=10000": (0.5, -0.5, 10_000, 0.0),
    "equivalent groups, N=10000, 5% errors": (0.0, 0.0, 10_000, 0.05),
    "equivalent groups, N=10000, 10% errors": (0.0, 0.0, 10_000, 0.10),
}
"""Mean ability of the new and of the old form's population, persons per form, share of errors."""


def success_probs(rng: np.random.Generator) -> np.ndarray:
    """Draw a form: success probabilities, shape (items, patterns)."""
    guessing, slip = rng.uniform(0.05, 0.25, (2, len(Q), 1))
    masters = np.all(PATTERNS[None] >= Q[:, None], axis=2)
    return np.where(masters, 1 - slip, guessing)


def answers(
    probs: np.ndarray, classes: np.ndarray, errors: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Draw the answers of persons with the given classes; ``errors`` of them are reversed."""
    right = rng.random((len(classes), len(probs))) < probs[:, classes].T
    wrong = rng.random(right.shape) < errors
    return pd.DataFrame((right ^ wrong).astype(int), columns=[f"q{j + 1}" for j in range(len(Q))])


def score_probs(probs: np.ndarray) -> np.ndarray:
    """Distribution of the total score in every pattern, shape (scores, patterns)."""
    return lord_wingersky([np.stack([1 - p, p]) for p in probs])


def replication(
    mean_new: float, mean_old: float, n_persons: int, errors: float, seed: int
) -> pd.DataFrame:
    """Return the bias of both methods for every pattern and score.

    Columns ``pattern``, ``score``, ``weight`` (share of the persons), ``equipercentile``, ``local``
    (by the estimated pattern) and ``local_true`` (by the true pattern).
    """
    rng = np.random.default_rng(seed)
    q = pd.DataFrame(
        Q, index=[f"q{j + 1}" for j in range(len(Q))], columns=[f"A{k + 1}" for k in range(K)]
    )
    spec = Model.uniform(DINA(), q_matrix=q)
    forms, persons, fits = [], [], []
    for mean in (mean_new, mean_old):
        forms.append(success_probs(rng))
        proportions = class_probs(np.full(K, 1.7), -1.7 * THRESHOLDS, mean)
        persons.append(rng.choice(len(PATTERNS), n_persons, p=proportions / proportions.sum()))
        data = answers(forms[-1], persons[-1], errors, rng)
        fits.append(fit(spec, data, method=EM(max_iter=5000), se=None))

    one = equate_observed_scores(*fits).table["equated"].to_numpy()
    table = equate_observed_scores(*fits, method="local").table
    local = table.pivot(index="score", columns="pattern", values="equated")[LABELS].to_numpy()
    f, g = (score_probs(form) for form in forms)
    true = np.column_stack([equipercentile(f[:, c], g[:, c]) for c in range(len(PATTERNS))])

    classes = np.repeat(persons[0], 10)
    new = answers(forms[0], classes, errors, rng)
    score = new.to_numpy().sum(axis=1)
    estimated = fits[0].score(new, method="MAP").to_numpy().astype(int)
    position = {tuple(pattern): c for c, pattern in enumerate(PATTERNS)}
    assigned = np.array([position[tuple(pattern)] for pattern in estimated])
    bias = pd.DataFrame(
        {
            "pattern": np.array(LABELS)[classes],
            "score": score,
            "weight": 1 / len(score),
            "equipercentile": one[score] - true[score, classes],
            "local": local[score, assigned] - true[score, classes],
            "local_true": local[score, classes] - true[score, classes],
        }
    )[f[score, classes] >= 1e-4]
    cells = bias.groupby(["pattern", "score"])
    return cells.mean().assign(weight=cells["weight"].sum()).reset_index()


METHODS = ("equipercentile", "local", "local_true")


def summary(bias: pd.DataFrame) -> dict[str, float]:
    """Return the mean absolute bias over patterns and scores, weighted by the persons."""
    return {m: float(np.average(bias[m].abs(), weights=bias["weight"])) for m in METHODS}


def by_pattern(bias: pd.DataFrame) -> pd.DataFrame:
    """Return the mean absolute bias over the scores of every pattern."""
    weighted = bias[list(METHODS)].abs().mul(bias["weight"], axis=0).groupby(bias["pattern"]).sum()
    return weighted.div(bias.groupby("pattern")["weight"].sum(), axis=0)


if __name__ == "__main__":
    replications = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    for name, setting in CONDITIONS.items():
        results = [replication(*setting, seed=seed) for seed in range(replications)]
        means = pd.DataFrame([summary(bias) for bias in results]).agg(["mean", "std"])
        worst = pd.DataFrame([by_pattern(bias).max() for bias in results]).mean()
        smaller = np.mean(
            [(t["local"] < t["equipercentile"]).mean() for t in map(by_pattern, results)]
        )
        print(name)
        for m in METHODS:
            print(
                f"  {m:15} mean |bias| {means.loc['mean', m]:.3f} "
                f"(SD over forms {means.loc['std', m]:.3f}), worst pattern {worst[m]:.3f}"
            )
        print(f"  local smaller in {smaller:.0%} of the patterns", flush=True)

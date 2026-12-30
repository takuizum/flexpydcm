"""Item, item-pair and person fit of sequential models (#245).

There is no reference implementation (R GDINA's sequential ``itemfit()`` is experimental and off
for fitting models), so the statistics are checked by the reduction to the binary ones, by an
independent calculation from the probabilities of all pairs of scores, and by their distribution
at the generating values. ``benchmarks/simulate_sequential_fit.py`` gives rejection rates and
power.
"""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from flexpydcm import DINA, GDINA, Model, Saturated, fit, plotting, simulate
from flexpydcm._itemfit import sequential_item_fit_tables
from flexpydcm._personfit import lz_sequential
from flexpydcm.errors import SpecificationError

STEPS = {"a": 2, "b": 1, "c": 3, "d": 2, "e": 1, "f": 2, "g": 3}
PATTERNS = ([1, 0], [0, 1], [1, 1])


def q_matrix():
    index = [(item, h) for item, n in STEPS.items() for h in range(1, n + 1)]
    return pd.DataFrame(
        [PATTERNS[r % 3] for r in range(len(index))],
        index=pd.MultiIndex.from_tuples(index, names=["item", "step"]),
        columns=["A1", "A2"],
    )


@pytest.fixture(scope="module")
def spec():
    return Model.sequential(DINA(), q_matrix=q_matrix())


@pytest.fixture(scope="module")
def fitted(spec):
    """A fit to data with missing responses."""
    data = simulate(spec, 1200, guessing=0.2, slip=0.15, seed=4).responses.astype(float)
    data = data.mask(np.random.default_rng(3).random(data.shape) < 0.1)
    return fit(spec, data, se=None), data


@pytest.mark.parametrize("model", [DINA(), GDINA()])
def test_one_step_is_the_binary_model(model):
    q = np.array([PATTERNS[j % 3] for j in range(9)])
    binary = Model.uniform(model, q_matrix=q)
    data = simulate(binary, 800, seed=8).responses.astype(float)
    data = data.mask(np.random.default_rng(1).random(data.shape) < 0.05)
    indexed = pd.DataFrame(
        q,
        index=pd.MultiIndex.from_tuples([(name, 1) for name in binary.item_names]),
        columns=binary.attribute_names,
    )
    expected = fit(binary, data, se=None)
    ours = fit(Model.sequential(model, q_matrix=indexed), data, se=None)
    close = {"check_exact": False, "rtol": 1e-7, "atol": 1e-7}

    items = ours.item_fit(data)
    assert (items.pop("step") == 1).all()
    pd.testing.assert_frame_equal(items, expected.item_fit(data), **close)
    pairs = ours.item_pair_fit(data)
    assert (pairs.pop("step_1") == 1).all() and (pairs.pop("step_2") == 1).all()
    pd.testing.assert_frame_equal(pairs, expected.item_pair_fit(data), **close)
    for method in ("MAP", "MLE"):
        person = expected.person_fit(data, method=method)[["lz", "p_lz"]]
        pd.testing.assert_frame_equal(ours.person_fit(data, method=method), person, **close)


def score_tables(result, data, j, k):
    """Observed counts and model probabilities of the scores of two items, by loops."""
    names = list(STEPS)
    probs = result.category_probs
    p_j, p_k = probs.loc[names[j]].to_numpy(), probs.loc[names[k]].to_numpy()
    expected = np.zeros((len(p_j), len(p_k)))
    counts = np.zeros_like(expected)
    for a, b in itertools.product(range(len(p_j)), range(len(p_k))):
        expected[a, b] = sum(p_j[a] * p_k[b] * result.class_probs)
        counts[a, b] = ((data.iloc[:, j] == a) & (data.iloc[:, k] == b)).sum()
    return counts, expected


def correlation(table):
    """Pearson correlation of the scores from the table of two items."""
    a, b = np.indices(table.shape)
    w = table / table.sum()
    mean_a, mean_b = (w * a).sum(), (w * b).sum()
    covariance = (w * (a - mean_a) * (b - mean_b)).sum()
    return covariance / np.sqrt((w * (a - mean_a) ** 2).sum() * (w * (b - mean_b) ** 2).sum())


def test_pairs_against_the_tables_of_all_scores(fitted):
    result, data = fitted
    pairs = result.item_pair_fit(data, p_adjust="none")
    assert len(pairs) == 7 * 6 // 2
    rows = pairs.itertuples()
    for row, (j, k) in zip(rows, itertools.combinations(range(7), 2), strict=True):
        counts, expected = score_tables(result, data, j, k)
        n = counts.sum()
        assert row.n == n
        assert row.correlation == pytest.approx(correlation(counts), abs=1e-10)
        assert row.expected_correlation == pytest.approx(correlation(expected), abs=1e-10)
        z = (np.arctanh(correlation(counts)) - np.arctanh(correlation(expected))) * np.sqrt(n - 3)
        assert row.z_correlation == pytest.approx(z, abs=1e-8)

        best, n_defined = None, 0
        for a, b in itertools.product(range(1, counts.shape[0]), range(1, counts.shape[1])):
            cells, probs = (
                np.array([[t[a:, b:].sum(), t[a:, :b].sum()], [t[:a, b:].sum(), t[:a, :b].sum()]])
                for t in (counts, expected)
            )
            if (cells == 0).any():
                continue
            n_defined += 1
            observed_lor, expected_lor = (
                np.log(t[0, 0] * t[1, 1] / (t[0, 1] * t[1, 0])) for t in (cells, probs)
            )
            z = (observed_lor - expected_lor) / np.sqrt((1 / (n * probs)).sum())
            if best is None or abs(z) > abs(best[-1]):
                best = (a, b, observed_lor, expected_lor, z)
        ours = (
            row.step_1,
            row.step_2,
            row.log_odds_ratio,
            row.expected_log_odds_ratio,
            row.z_log_odds_ratio,
        )
        assert ours == pytest.approx(best, abs=1e-8)
        p = min(1.0, n_defined * 2 * stats.norm.sf(abs(best[-1])))
        assert row.p_log_odds_ratio == pytest.approx(p, abs=1e-10)


def test_items(fitted):
    result, data = fitted
    items = result.item_fit(data)
    assert list(zip(items["item"], items["step"], strict=True)) == list(q_matrix().index)
    probs = result.category_probs @ result.class_probs
    for row in items.itertuples():
        answered = data[row.item].dropna()
        p = probs.loc[row.item].iloc[row.step :].sum()
        assert row.proportion == pytest.approx((answered >= row.step).mean(), abs=1e-12)
        assert row.expected_proportion == pytest.approx(p, abs=1e-12)
        z = (row.proportion - p) / np.sqrt(p * (1 - p) / len(answered))
        assert row.z_proportion == pytest.approx(z, abs=1e-8)
    pairs = result.item_pair_fit(data)
    for name, rows in items.groupby("item"):
        mine = pairs[(pairs["item_1"] == name) | (pairs["item_2"] == name)]
        for statistic in ("correlation", "log_odds_ratio"):
            largest = mine[f"z_{statistic}"].abs().max()
            assert np.allclose(rows[f"max_z_{statistic}"], largest, atol=1e-12)


def test_lz_against_loops(fitted):
    result, data = fitted
    table = result.person_fit(data, method="MLE")
    assert list(table.columns) == ["lz", "p_lz"] and table.index.equals(data.index)
    probs = result.category_probs
    profiles = result.score(data, method="MLE").to_numpy()
    for i in range(0, len(data), 61):
        c = int(np.flatnonzero((result._design.patterns == profiles[i]).all(axis=1))[0])
        l0 = mean = variance = 0.0
        for item, score in data.iloc[i].dropna().items():
            p = probs.loc[item].iloc[:, c].to_numpy()
            l0 += np.log(p[int(score)])
            first = sum(ph * np.log(ph) for ph in p)
            mean += first
            variance += sum(ph * np.log(ph) ** 2 for ph in p) - first**2
        assert table["lz"].iloc[i] == pytest.approx((l0 - mean) / np.sqrt(variance), abs=1e-9)


def test_distribution_at_the_generating_values(spec):
    """Rejection rates near 5% over 200 data sets; l_z has mean 0 and variance 1."""
    counts, statistics = {}, []
    for seed in range(200):
        sim = simulate(spec, 1000, guessing=0.2, slip=0.2, seed=seed)
        if seed == 0:
            design = fit(spec, sim.responses, se=None)._design
        scores = sim.responses.to_numpy(dtype=float)
        arguments = (design.item_source, design.item_step)
        tables = sequential_item_fit_tables(
            sim.item_class_probs,
            sim.class_probs,
            *arguments,
            scores,
            np.ones_like(scores),
            p_adjust="none",
        )
        for name, p in (
            ("proportion", tables.items["p_proportion"]),
            ("correlation", tables.pairs["p_correlation"]),
            ("log_odds_ratio", tables.pairs["p_log_odds_ratio"]),
        ):
            counts.setdefault(name, []).append((p < 0.05).mean())
        same = (sim.attributes.to_numpy()[:, None] == design.patterns).all(axis=2)
        lz, _ = lz_sequential(
            sim.item_class_probs, *arguments, same.argmax(axis=1), scores, np.ones_like(scores)
        )
        statistics.append(lz)
    rates = {name: np.mean(values) for name, values in counts.items()}
    assert 0.035 < rates["proportion"] < 0.065
    # The usual 1 / sqrt(N - 3) is not exact for the correlation of two scores.
    assert 0.035 < rates["correlation"] < 0.09
    assert 0.02 < rates["log_odds_ratio"] < 0.06  # conservative (Bonferroni)
    assert abs(np.mean(statistics)) < 0.01
    assert np.var(statistics) == pytest.approx(1.0, abs=0.02)


def test_local_dependence_and_a_wrong_q_matrix_are_detected(spec):
    data = simulate(spec, 2000, guessing=0.15, slip=0.15, seed=12).responses
    good = fit(spec, data, se=None).item_pair_fit(data)
    assert (good["adj_p_correlation"] > 0.05).all()
    assert (good["adj_p_log_odds_ratio"] > 0.05).all()

    copied = data.copy()
    same = np.random.default_rng(5).random(len(data)) < 0.4
    copied.loc[same, "d"] = copied.loc[same, "a"]
    pairs = fit(spec, copied, se=None).item_pair_fit(copied).set_index(["item_1", "item_2"])
    for statistic in ("correlation", "log_odds_ratio"):
        assert pairs[f"z_{statistic}"].abs().idxmax() == ("a", "d")
        assert pairs.loc[("a", "d"), f"adj_p_{statistic}"] < 1e-3

    wrong = q_matrix()
    wrong.loc[("a", 1)] = [0, 1]  # requires A1
    table = fit(Model.sequential(DINA(), q_matrix=wrong), data, se=None).item_fit(data)
    assert table.loc[table["item"] == "a", "adj_p_max_z_log_odds_ratio"].max() < 0.01


def test_lz_flags_random_answers():
    index = [(f"i{j}", h) for j in range(20) for h in (1, 2)]
    q = pd.DataFrame(
        [PATTERNS[r % 3] for r in range(40)],
        index=pd.MultiIndex.from_tuples(index, names=["item", "step"]),
        columns=["A1", "A2"],
    )
    spec = Model.sequential(DINA(), q_matrix=q)
    data = simulate(spec, 1000, guessing=0.1, slip=0.1, seed=3).responses
    result = fit(spec, data, se=None)
    assert (result.person_fit(data)["p_lz"] < 0.05).mean() < 0.08
    answers = pd.DataFrame(np.random.default_rng(2).integers(0, 3, (100, 20)), columns=data.columns)
    assert (result.person_fit(answers)["p_lz"] < 0.05).mean() > 0.8


def test_empty_cells(spec):
    data = simulate(spec, 300, seed=1).responses
    result = fit(spec, data, se=None)
    data["d"] = data["a"]  # every pair of the same step has empty cells
    data["e"] = data["b"]
    pairs = result.item_pair_fit(data).set_index(["item_1", "item_2"])
    empty = pairs.loc[("b", "e")]
    assert pd.isna(empty["step_1"]) and pd.isna(empty["log_odds_ratio"])
    assert pd.isna(empty["p_log_odds_ratio"])
    assert pairs.drop(index=[("a", "d"), ("b", "e")])["step_1"].notna().all()


def test_figure(fitted):
    pytest.importorskip("matplotlib").use("Agg")
    result, data = fitted
    axes = plotting.plot_item_pair_fit(result, data)
    assert [label.get_text() for label in axes.get_xticklabels()] == list(STEPS)
    assert axes.images[0].get_array().shape == (7, 7)


def test_unsupported(spec):
    data = simulate(spec, 400, seed=2).responses
    weighted = fit(spec, data, weights=np.repeat([1.0, 2.0], 200), se=None)
    for call in (weighted.item_fit, weighted.item_pair_fit):
        with pytest.raises(SpecificationError, match="sampling weights"):
            call(data)
    groups = np.repeat(["x", "y"], 200)
    two = fit(spec.with_groups(x=Saturated(), y=Saturated()), data, group=groups, se=None)
    for call in (two.item_fit, two.item_pair_fit, two.person_fit):
        with pytest.raises(SpecificationError, match="multiple-group"):
            call(data)

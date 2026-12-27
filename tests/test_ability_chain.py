"""``chain_ability_links()``: the ability scale along three or more forms.

The reference file is written by ``benchmarks/compare_ability_linking.py --write-reference`` (R
equateIRT 2.5.2 ``chainec()``: Haebara and Stocking-Lord constants with their covariance). The
minimum distance method, longer chains and groups are compared with exact transformations and
numerical derivatives; the coverage is simulated by ``benchmarks/simulate_ability_chain.py``.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from flexpydcm import EM, HigherOrder, chain_ability_links, fit, link_abilities, simulate
from flexpydcm.errors import FlexpydcmWarning, SpecificationError

sys.path.insert(0, str(Path(__file__).parents[1] / "benchmarks"))
from compare_ability_linking import INTERCEPTS, class_probs, fit_chain, form

REFERENCE = json.loads((Path(__file__).parent / "reference" / "ability_chain.json").read_text())
METHODS = ("minimum_distance", "haebara", "stocking_lord")


@pytest.fixture(scope="module")
def forms():
    return fit_chain()


def with_latent(result, params):
    return replace(result, _latent_params=np.asarray(params, dtype=float))


def mirrored(result):
    """The same model with the ability -theta."""
    params, vcov = result._latent_params.copy(), result.vcov.copy()
    params[5:] *= -1
    vcov[-5:] *= -1
    vcov[:, -5:] *= -1
    return replace(with_latent(result, params), vcov=vcov)


def constants(chain):
    return chain.table[["A", "B"]].to_numpy()


@pytest.mark.parametrize("method", ["haebara", "stocking_lord"])
def test_matches_equateirt(forms, method):
    chain, expected = chain_ability_links(forms, method=method), REFERENCE[method]
    first = chain.table.iloc[0]
    for name in ("A", "B"):
        assert first[name] == pytest.approx(expected[name], abs=1e-6)
        assert first[f"{name}_se"] == pytest.approx(expected[f"{name}_se"], abs=1e-5)
    assert chain.vcov[0, 1] == pytest.approx(expected["cov"], abs=1e-6)


def test_the_last_links_are_those_of_link_abilities(forms):
    chain = chain_ability_links(forms)
    assert chain.table["form"].tolist() == ["first", "second", "third"]
    _, second, third = forms.values()
    link = link_abilities(second, third)
    assert np.allclose(constants(chain)[1], [link.A, link.B], atol=1e-12)
    assert np.allclose(chain.vcov[2:4, 2:4], link.vcov, atol=1e-14)
    assert np.allclose(chain.vcov[4:], 0)
    assert constants(chain)[2].tolist() == [1.0, 0.0]
    assert chain.links[1].x2 == pytest.approx(link.x2)
    assert "3 forms" in repr(chain)
    pair = chain_ability_links([second, third])
    assert pair.table["form"].tolist() == ["1", "2"]
    assert np.allclose(pair.vcov[:2, :2], link.vcov, atol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_exact_transformations(forms, method):
    """The constants multiply up along four forms, whatever the signs of the abilities."""
    last = forms["third"]
    d, a = np.split(last._latent_params, 2)
    true = np.array([[0.6, 1.1], [1.4, -0.3], [0.8, 0.5], [1.0, 0.0]])
    chain = [with_latent(last, np.concatenate([d + B * a, A * a])) for A, B in true]
    linked = chain_ability_links(chain, method=method)
    assert np.allclose(constants(linked), true, atol=1e-6)
    signs = [chain[0], mirrored(chain[1]), chain[2], mirrored(chain[3])]
    again = chain_ability_links(signs, method=method)
    assert np.allclose(constants(again), true, atol=1e-6)
    assert np.allclose(again.vcov, linked.vcov, atol=1e-9)


def test_links_that_orient_a_form_differently(forms):
    """A form whose slopes have both signs is mirrored between links by different attributes."""
    last = forms["third"]
    d = last._latent_params[:5]
    a = np.array([1.5, 1.2, 1.4, -1.6, -1.1])
    A, B = np.array([0.7, 1.3, 0.8, 1.0]), np.array([0.4, -0.6, 0.3, 0.0])
    # The links use attributes with positive, negative and positive slopes: the ability of the last
    # form is not mirrored, that of the forms before the second link is.
    chain = [
        with_latent(last, np.concatenate([d + b * a, s * a])) for s, b in zip(A, B, strict=True)
    ]
    names = last.spec.attribute_names
    by = [names[:3], names[3:], names[:3]]
    linked = chain_ability_links(chain, attributes=by, method="minimum_distance")
    assert np.allclose(constants(linked), np.column_stack([A, B]), atol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_the_covariance_is_the_delta_method(forms, method):
    """The covariance is that of the numerical derivative by the estimates of all forms."""
    results = list(forms.values())
    chain = chain_ability_links(results, method=method)
    step, total = 1e-5, np.zeros((6, 6))
    for which, result in enumerate(results):
        columns = []
        for k in range(10):
            ends = []
            for sign in (1, -1):
                params = result._latent_params.copy()
                params[k] += sign * step
                moved = [*results]
                moved[which] = with_latent(result, params)
                ends.append(constants(chain_ability_links(moved, method=method)).ravel())
            columns.append((ends[0] - ends[1]) / (2 * step))
        D = np.array(columns).T
        total += D @ result.vcov[-10:, -10:] @ D.T
    assert np.allclose(chain.vcov, total, rtol=1e-4, atol=1e-9)


def test_groups_and_fixed_slopes():
    """Two groups of one fit and another fit: the covariance between the groups is used."""
    spec = form(4, slopes="fixed")
    means = (0.8, 0.4, 0.0)
    parts = [
        simulate(
            spec, 1500, class_probs=class_probs(np.ones(4), INTERCEPTS[:4], mean), seed=seed
        ).responses.to_numpy()
        for seed, mean in enumerate(means)
    ]
    grouped = spec.with_groups(a=HigherOrder(slopes="fixed"), b=HigherOrder(slopes="fixed"))
    both = fit(
        grouped, np.vstack(parts[:2]), group=np.repeat(["a", "b"], 1500), method=EM(tol=1e-8)
    )
    last = fit(spec, parts[2], method=EM(tol=1e-8))
    chain = chain_ability_links([both, both, last], groups=["a", "b", None])
    assert np.all(chain.table["A"] == 1)
    assert np.all(chain.table["A_se"] == 0)
    assert np.all(np.abs(chain.table["B"] - np.array(means)) <= 3 * chain.table["B_se"])

    # B_1* = w'(d_a - d_b) + u'(d_b - d_last) with the weights of generalised least squares
    V, W = both.vcov[-8:, -8:], last.vcov[-4:, -4:]
    C, one = np.hstack([np.eye(4), -np.eye(4)]), np.ones(4)
    w = np.linalg.solve(C @ V @ C.T, one)
    u = np.linalg.solve(V[4:, 4:] + W, one)
    w, u = w / w.sum(), u / u.sum()
    by_both = np.concatenate([w, u - w])
    expected = by_both @ V @ by_both + u @ W @ u
    assert chain.table["B_se"].iloc[0] == pytest.approx(np.sqrt(expected), rel=1e-6)


def test_errors_and_warnings(forms):
    first, second, third = forms.values()
    for bad, message in [
        (lambda: chain_ability_links(first), "sequence or a mapping"),
        (lambda: chain_ability_links([first]), "at least two"),
        (lambda: chain_ability_links([first, second, first]), "1 and 3 are the same population"),
        (lambda: chain_ability_links([first, second, third], attributes=["A3"]), "2 in all"),
        (
            lambda: chain_ability_links([first, second], attributes=["A3"]),
            "must be given as a list",
        ),
        (lambda: chain_ability_links([first, second], attributes={"A3": "A3"}), "per link"),
        (lambda: chain_ability_links([first, second], groups=["a"]), "per fit"),
        (
            lambda: chain_ability_links({"x": first, "y": second, "z": replace(third, vcov=None)}),
            "Link from form y .* needs the covariance",
        ),
    ]:
        with pytest.raises(SpecificationError, match=message):
            bad()
    d = second._latent_params[:5]
    opposite = with_latent(second, np.r_[d, 3.0, -1.0, 1.0, -1.0, -1.0])
    with pytest.warns(FlexpydcmWarning, match="positive A") as caught:
        chain = chain_ability_links([opposite, second, third], method="haebara")
    assert caught[0].filename == __file__
    assert np.isnan(chain.table.iloc[0, 1:].astype(float)).all()
    assert np.isfinite(chain.table.iloc[1:, 1:].to_numpy(dtype=float)).all()
    assert np.isfinite(chain.vcov[2:, 2:]).all()

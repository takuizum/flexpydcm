r"""Compare ``fit_mc_sdt`` with the Julia implementation of the stick-breaking MC-SDT VB.

The reference is the author's Julia code for the IMPS 2026 talk (repository
``takuizum/PGDA_SDT_Choice``, private): ``StickBreakingVB(exact_s=true)`` (mean field) and
``CollapsedStickBreakingVB(exact_s=true)`` (collapsed). Both use the same model as
``fit_mc_sdt``: the key first, the distractors in ascending order of their codes, centring
offsets, utilities relative to the key, and the updates in the order :math:`q(S)`,
:math:`q(\lambda)`, :math:`q(\theta)`. They start elsewhere (zero means, identity
covariances) and stop on the relative change of the bound, so the converged fits are compared:
the posterior means of :math:`d_j`, :math:`b_{jh}` and :math:`\lambda_i`, and the bound.

The data are drawn from DeCarlo's (2021) softmax form, with items of 3 to 5 options.

Run with ``uv run python benchmarks/compare_mc_sdt_julia.py --julia-project PATH`` (the Julia
repository; ``--julia "julia +1.12"`` chooses the Julia command). ``--write-reference`` saves
the data and the Julia estimates for ``tests/test_mc_sdt.py``, which then runs without Julia.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import VB, NormalPrior, fit_mc_sdt  # noqa: E402

REFERENCE = Path(__file__).parents[1] / "tests" / "reference" / "mc_sdt_julia.json"
PRIOR = {"a": 1.0, "b": 1.0, "intercept": (0.0, 1.0), "discrimination": (2.0, 1.0)}
TOL = 1e-12
MAX_ITER = 50000

JULIA_SCRIPT = r"""
using Pkg; Pkg.activate(ARGS[1]); Pkg.instantiate(io=devnull)
include(joinpath(ARGS[1], "src", "core", "MCSDT.jl")); using .MCSDT
using DelimitedFiles
dir = ARGS[2]
X = Int.(readdlm(joinpath(dir, "responses.txt")))
key = vec(Int.(readdlm(joinpath(dir, "keys.txt"))))
n_options = vec(Int.(readdlm(joinpath(dir, "n_options.txt"))))
s = vec(readdlm(joinpath(dir, "settings.txt")))  # a b mu_b sd_b mu_d sd_d tol max_iter
prior = MCSDTPrior(α_λ=s[1], β_λ=s[2], μ_b=s[3], σ_b=s[4], μ_d=s[5], σ_d=s[6])
model = MCSDTModel(X, key, prior; key_is_reference=true, order_mode=:key_first,
                   categories=n_options)
for (name, method) in [
    ("mean_field", StickBreakingVB(max_iter=Int(s[8]), tol=s[7], exact_s=true)),
    ("collapsed", CollapsedStickBreakingVB(max_iter=Int(s[8]), tol=s[7], exact_s=true)),
]
    res = fit(model, method; verbose=false)
    writedlm(joinpath(dir, "$(name)_d.txt"), res.d)
    writedlm(joinpath(dir, "$(name)_b.txt"), res.b)
    writedlm(joinpath(dir, "$(name)_lambda.txt"), res.λ)
    writedlm(joinpath(dir, "$(name)_info.txt"),
             [res.elbo_history[end], Float64(res.converged), Float64(res.iterations)])
end
writedlm(joinpath(dir, "version.txt"), [string(VERSION)])
"""


def simulate(seed: int = 20261220) -> dict[str, Any]:
    """Draw responses from the softmax MC-SDT model (DeCarlo, 2021)."""
    rng = np.random.default_rng(seed)
    n_persons, n_options = 400, [4, 4, 3, 5, 4, 4, 3, 4, 5, 4]
    ability = rng.beta(2, 2, n_persons)
    responses, keys = [], []
    for n in n_options:
        key = int(rng.integers(1, n + 1))
        known = rng.random(n_persons) < ability
        utility = np.tile(np.append(0.0, rng.normal(0, 0.5, n - 1)), (n_persons, 1))
        utility[:, 0] += rng.uniform(1.5, 3.0) * known  # the key's utility, first
        probs = np.exp(utility - utility.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        position = (rng.random((n_persons, 1)) > probs.cumsum(axis=1)).sum(axis=1)
        order = np.array([key] + [h for h in range(1, n + 1) if h != key])
        responses.append(order[np.minimum(position, n - 1)])
        keys.append(key)
    return {
        "responses": np.column_stack(responses).tolist(),
        "keys": keys,
        "n_options": n_options,
        "prior_a": PRIOR["a"],
        "prior_b": PRIOR["b"],
        "intercept": list(PRIOR["intercept"]),
        "discrimination": list(PRIOR["discrimination"]),
        "tol": TOL,
        "max_iter": MAX_ITER,
    }


def run_julia(data: dict[str, Any], project: str, julia: str) -> dict[str, Any]:
    """Run the Julia fits on ``data``."""
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "responses.txt", np.array(data["responses"]), fmt="%d")
        np.savetxt(tmp / "keys.txt", np.array(data["keys"]), fmt="%d")
        np.savetxt(tmp / "n_options.txt", np.array(data["n_options"]), fmt="%d")
        settings = [
            data["prior_a"],
            data["prior_b"],
            *data["intercept"],
            *data["discrimination"],
            data["tol"],
            data["max_iter"],
        ]
        np.savetxt(tmp / "settings.txt", np.array(settings, dtype=float))
        (tmp / "fit.jl").write_text(JULIA_SCRIPT)
        subprocess.run([*shlex.split(julia), str(tmp / "fit.jl"), project, str(tmp)], check=True)
        out: dict[str, Any] = {"julia": (tmp / "version.txt").read_text().strip()}
        for name in ("mean_field", "collapsed"):
            elbo, converged, iterations = np.loadtxt(tmp / f"{name}_info.txt")
            out[name] = {
                "d": np.loadtxt(tmp / f"{name}_d.txt").tolist(),
                "b": np.loadtxt(tmp / f"{name}_b.txt").tolist(),
                "lambda": np.loadtxt(tmp / f"{name}_lambda.txt").tolist(),
                "elbo": float(elbo),
                "converged": bool(converged),
                "iterations": int(iterations),
            }
        return out


def flexpydcm_fits(data: dict[str, Any]) -> dict[str, Any]:
    """Fit both variants with ``fit_mc_sdt``; return the estimates in the Julia layout."""
    responses = pd.DataFrame(
        data["responses"], columns=[f"i{j + 1}" for j in range(len(data["keys"]))]
    )
    keys = dict(zip(responses.columns, data["keys"], strict=True))
    options = {
        item: list(range(1, n + 1))
        for item, n in zip(responses.columns, data["n_options"], strict=True)
    }
    method = VB(
        tol=TOL,
        max_iter=MAX_ITER,
        intercept_prior=NormalPrior(*data["intercept"]),
        discrimination_prior=NormalPrior(*data["discrimination"]),
    )
    out = {}
    for inference in ("mean_field", "collapsed"):
        result = fit_mc_sdt(
            responses, keys=keys, options=options, method=method, inference=inference
        )
        parameters = result.parameters
        out[inference] = {
            "d": parameters.query("param == 'discrimination'")["mean"].tolist(),
            "b": {
                (item, int(option)): mean
                for item, option, mean in parameters.query("param == 'intercept'")[
                    ["item", "option", "mean"]
                ].itertuples(index=False)
            },
            "lambda": result.abilities["mean"].tolist(),
            "elbo": result.elbo,
            "converged": result.converged,
            "items": list(responses.columns),
        }
    return out


def differences(reference: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Largest absolute differences from the Julia estimates, per variant."""
    ours = flexpydcm_fits(reference["data"])
    out = {}
    for inference in ("mean_field", "collapsed"):
        julia, mine = reference["julia"][inference], ours[inference]
        b_diff = max(
            abs(mean - julia["b"][j][option - 1])
            for (item, option), mean in mine["b"].items()
            for j in [mine["items"].index(item)]
        )
        out[inference] = {
            "d": float(np.abs(np.array(mine["d"]) - julia["d"]).max()),
            "b": float(b_diff),
            "lambda": float(np.abs(np.array(mine["lambda"]) - julia["lambda"]).max()),
            "elbo": abs(mine["elbo"] - julia["elbo"]),
            "converged": float(mine["converged"]),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--julia-project", help="path of the Julia repository")
    parser.add_argument("--julia", default="julia", help="Julia command")
    parser.add_argument("--write-reference", action="store_true")
    args = parser.parse_args()
    if args.julia_project:
        data = simulate()
        reference = {"data": data, "julia": run_julia(data, args.julia_project, args.julia)}
        if args.write_reference:
            REFERENCE.write_text(json.dumps(reference))
    else:
        reference = json.loads(REFERENCE.read_text())
    for inference, values in differences(reference).items():
        print(inference, {name: f"{value:.2e}" for name, value in values.items()})


if __name__ == "__main__":
    main()

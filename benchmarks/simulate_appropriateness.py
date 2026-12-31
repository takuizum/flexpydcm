r"""Rejection rates of the appropriateness tests of person_fit() under the true model (#248).

The likelihood ratio tests of Liu, Douglas & Henson (2009) compare the marginal likelihood of a
person at rho = 0 with its maximum over rho in [0, 1], and refer twice the log ratio to an equal
mixture of 0 and a chi-square distribution with one degree of freedom. This script measures, at the
5% level and for persons who respond regularly:

- ``grid``: the rejection rates by number of items, persons and attributes and by item model, at the
  generating values and at the estimates, for all persons and by class ("none": no attribute
  mastered, "all": all mastered, "some": the others);
- ``causes``: the rates when the test is given the true class, which removes the uncertainty about
  the class and keeps everything else, and the rates and the median statistic of one class when only
  its proportion pi changes, next to 2 log(1 / pi);
- ``options``: the rates and the power (rho = 0.3) of three alternatives: a reference distribution
  simulated from the model, the test within the class with the highest posterior probability (MAP),
  and both;
- ``conditional``: ``person_fit(likelihood="conditional")``, the test within the MAP class, next to
  the default and to the test within the true class: the rates of regular persons and the power by
  the share rho of the responses that is replaced, at the estimates, as rejected at the 5% level and
  with the critical value that rejects 5% of the regular persons (size-adjusted), and the share of
  persons classified correctly. The power within the MAP class can fall when rho grows;
- ``cdm``: the rates of R CDM ``personfit.appropriateness()`` for the same responses and
  probabilities (needs R with CDM and jsonlite).

Run with ``uv run python benchmarks/simulate_appropriateness.py [part ...]``. Only ``cdm`` needs R.
All parts take about 40 minutes on one core.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from flexpydcm import DINA, GDINA, Model, fit, simulate  # noqa: E402
from flexpydcm._personfit import appropriateness  # noqa: E402

LEVEL = 0.05
TARGETS = {"high": 1.0, "low": 0.0}
GUESSING = SLIP = 0.2

R_SCRIPT = r"""
suppressMessages({library(CDM); library(jsonlite)})
dir <- commandArgs(trailingOnly = TRUE)[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
P <- as.matrix(read.csv(file.path(dir, "p.csv"), header = FALSE))
pi <- scan(file.path(dir, "pi.csv"), quiet = TRUE)
probs <- array(0, dim = c(nrow(P), 2, ncol(P)))
probs[, 1, ] <- 1 - P
probs[, 2, ] <- P
run <- function(...) {
  invisible(capture.output(f <- personfit.appropriateness(X, probs, pi, progress = FALSE, ...)))
  list(high = f$personfit.appr.type1$p, low = f$personfit.appr.type0$p)
}
write(toJSON(list(default = run(), strict = run(h = 1e-6, maxiter = 500, conv = 1e-12)),
             digits = NA), file.path(dir, "out.json"))
"""


def q_matrix(n_items: int, n_attributes: int) -> np.ndarray:
    """Items requiring one attribute and two neighbouring attributes, in turn."""
    single = np.eye(n_attributes, dtype=int)
    double = np.maximum(single, np.roll(single, 1, axis=1))
    rows = np.vstack([single, double])
    return rows[np.arange(n_items) % len(rows)]


def run_test(
    probs: np.ndarray,
    class_probs: np.ndarray,
    responses: np.ndarray,
    target: float,
    classes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Statistic and p-value of every person, in batches that bound the memory."""
    batch = max(50, int(1e6 // probs.size))
    parts = [
        appropriateness(
            probs,
            class_probs,
            responses[i : i + batch],
            np.ones_like(responses[i : i + batch]),
            target=target,
            classes=None if classes is None else classes[i : i + batch],
        )
        for i in range(0, len(responses), batch)
    ]
    return np.concatenate([p["x2"] for p in parts]), np.concatenate([p["p"] for p in parts])


def by_class(rejected: np.ndarray, n_mastered: np.ndarray, n_attributes: int) -> str:
    """Rejection rates of all persons and by class."""
    groups = {
        "none": n_mastered == 0,
        "some": (n_mastered > 0) & (n_mastered < n_attributes),
        "all": n_mastered == n_attributes,
    }
    parts = [f"{name} {rejected[mask].mean():.3f}" for name, mask in groups.items()]
    return f"{rejected.mean():.3f} ({', '.join(parts)})"


def grid() -> None:
    """Rates by design, 8,000 persons in total for every design."""
    base = {"n_items": 24, "n_persons": 1000, "n_attributes": 3, "model": DINA()}
    designs = [base | {"n_items": n} for n in (12, 24, 48, 96, 240)]
    designs += [base | {"n_persons": n} for n in (250, 4000)]
    designs += [base | {"n_attributes": k} for k in (2, 5)]
    designs += [base | {"model": GDINA(), "n_items": n} for n in (24, 96)]
    for design in designs:
        n_attributes = design["n_attributes"]
        spec = Model.uniform(design["model"], q_matrix=q_matrix(design["n_items"], n_attributes))
        rejected: dict[tuple[str, str], list[np.ndarray]] = {}
        mastered = []
        for seed in range(8000 // design["n_persons"]):
            sim = simulate(spec, design["n_persons"], guessing=GUESSING, slip=SLIP, seed=seed)
            mastered.append(sim.attributes.sum(axis=1).to_numpy())
            result = fit(spec, sim.responses, se=None)
            x = sim.responses.to_numpy(dtype=float)
            values = {
                "true values": (sim.item_class_probs, sim.class_probs),
                "estimates": (result.item_class_probs, result.class_probs),
            }
            for (name, (probs, pi)), (kind, target) in itertools.product(
                values.items(), TARGETS.items()
            ):
                p = run_test(probs, pi, x, target)[1]
                rejected.setdefault((kind, name), []).append(p < LEVEL)
        model = type(design["model"]).__name__
        print(
            f"{model}, {design['n_items']} items, {design['n_persons']} persons, "
            f"{n_attributes} attributes"
        )
        for (kind, name), values_ in rejected.items():
            rates = by_class(np.concatenate(values_), np.concatenate(mastered), n_attributes)
            print(f"  {kind:4s} {name:11s} {rates}", flush=True)


def design_values(n_items: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Probabilities of the DINA model with 3 attributes, class proportions and patterns."""
    patterns = np.array(list(itertools.product([0, 1], repeat=3)))
    masters = (q_matrix(n_items, 3)[:, None] <= patterns).all(axis=2)
    return np.where(masters, 1 - SLIP, GUESSING), np.full(8, 1 / 8), patterns


def draw(
    probs: np.ndarray, class_probs: np.ndarray, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Classes and responses of ``n`` regular persons."""
    classes = rng.choice(len(class_probs), n, p=class_probs)
    return classes, (rng.random((n, len(probs))) < probs[:, classes].T).astype(float)


def causes() -> None:
    """The known class, and the proportion of the true class."""
    rng = np.random.default_rng(1)
    for n_items in (12, 24, 96):
        probs, pi, patterns = design_values(n_items)
        classes, x = draw(probs, pi, 8000, rng)
        for kind, target in TARGETS.items():
            known = np.zeros(len(x), dtype=bool)
            for c in range(len(pi)):
                mine = classes == c
                known[mine] = run_test(probs[:, [c]], np.ones(1), x[mine], target)[1] < LEVEL
            rates = by_class(known, patterns[classes].sum(axis=1), 3)
            print(f"true class given, {n_items} items, {kind}: {rates}", flush=True)
    probs, pi, _ = design_values(24)
    for kind, target, c in (("high", 1.0, 7), ("low", 0.0, 0)):
        x = (rng.random((4000, 24)) < probs[:, c]).astype(float)
        for share in (0.02, 0.125, 0.3, 0.6, 0.9):
            pi = np.full(8, (1 - share) / 7)
            pi[c] = share
            x2, p = run_test(probs, pi, x, target)
            print(
                f"{kind}, persons of class {'all' if c else 'none'}, pi = {share}: "
                f"rejected {(p < LEVEL).mean():.3f}, median statistic {np.median(x2):.2f}, "
                f"2 log(1 / pi) = {2 * np.log(1 / share):.2f}",
                flush=True,
            )


def map_classes(probs: np.ndarray, class_probs: np.ndarray, responses: np.ndarray) -> np.ndarray:
    """Class with the highest posterior probability of every person."""
    clipped = np.clip(probs, 1e-10, 1 - 1e-10)
    loglik = responses @ np.log(clipped) + (1 - responses) @ np.log1p(-clipped)
    return (loglik + np.log(class_probs)).argmax(axis=1)


def options() -> None:
    """Alternatives to the present test, at the generating values."""
    rng = np.random.default_rng(2)
    for n_items in (24, 48):
        probs, pi, patterns = design_values(n_items)

        def statistics(
            x: np.ndarray, target: float, probs: np.ndarray = probs, pi: np.ndarray = pi
        ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
            return {
                "present test": run_test(probs, pi, x, target),
                "MAP class": run_test(probs, pi, x, target, map_classes(probs, pi, x)),
            }

        classes, x = draw(probs, pi, 6000, rng)
        _, reference = draw(probs, pi, 6000, rng)
        mastered = patterns[classes].sum(axis=1)
        for kind, target in TARGETS.items():
            aberrant = np.where(rng.random(x.shape) < 0.3, target, x)
            regular, power = statistics(x, target), statistics(aberrant, target)
            for name, (simulated, _) in statistics(reference, target).items():
                critical = np.quantile(simulated, 1 - LEVEL)
                for label, null, alternative in (
                    ("chi-square", regular[name][1] < LEVEL, power[name][1] < LEVEL),
                    ("simulated", regular[name][0] > critical, power[name][0] > critical),
                ):
                    print(
                        f"{n_items} items, {kind:4s} {name}, {label} reference: regular "
                        f"{by_class(null, mastered, 3)}; aberrant "
                        f"{by_class(alternative, mastered, 3)}",
                        flush=True,
                    )


CONDITIONAL_DESIGNS = [
    (model, varying, n_items)
    for model, varying, lengths in (
        (DINA(), False, (12, 24, 48)),
        (DINA(), True, (12, 24, 48, 96)),
        (GDINA(), False, (24,)),
        (GDINA(), True, (12, 24, 48)),
    )
    for n_items in lengths
]
"""Item model, whether guessing and slip vary over the items (0.05 to 0.35), number of items."""
SHARES = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7)


def conditional_design(
    model: DINA | GDINA, varying: bool, n_items: int, n_replications: int = 8
) -> dict[tuple[str, str, float], np.ndarray]:
    """P-values of all persons by target, test and share rho; "right": the class is right."""
    spec = Model.uniform(model, q_matrix=q_matrix(n_items, 3))
    out: dict[tuple[str, str, float], list[np.ndarray]] = {}
    for seed in range(n_replications):
        rng = np.random.default_rng([seed, 5])
        guessing, slip = (
            (rng.uniform(0.05, 0.35, n_items), rng.uniform(0.05, 0.35, n_items))
            if varying
            else (GUESSING, SLIP)
        )
        sim = simulate(spec, 1000, guessing=guessing, slip=slip, seed=seed)
        result = fit(spec, sim.responses, se=None)
        probs, pi = result.item_class_probs, result.class_probs
        patterns = np.asarray(result._design.patterns)
        attributes = sim.attributes.to_numpy()
        true = (attributes[:, None] == patterns[None]).all(axis=2).argmax(axis=1)
        out.setdefault(("", "mastered", 0.0), []).append(attributes.sum(axis=1))
        for (kind, target), share in itertools.product(TARGETS.items(), SHARES):
            draws = np.random.default_rng([seed, int(target), int(share * 10)])
            regular = sim.responses.to_numpy(dtype=float)
            x = np.where(draws.random(regular.shape) < share, target, regular)
            best = map_classes(probs, pi, x)
            values = {
                "marginal": run_test(probs, pi, x, target)[1],
                "conditional": run_test(probs, pi, x, target, best)[1],
                "true class": run_test(probs, pi, x, target, true)[1],
                "right": best == true,
            }
            for name, value in values.items():
                out.setdefault((kind, name, share), []).append(value)
    return {key: np.concatenate(value) for key, value in out.items()}


def conditional() -> None:
    """The test within the MAP class against the default, 8,000 persons for every design."""
    for model, varying, n_items in CONDITIONAL_DESIGNS:
        values = conditional_design(model, varying, n_items)
        items = "0.05 to 0.35" if varying else "0.2"
        print(f"{type(model).__name__}, {n_items} items, guessing and slip {items}")
        for kind in TARGETS:
            for name in ("marginal", "conditional", "true class"):
                p = {share: values[kind, name, share] for share in SHARES}
                critical = np.quantile(p[0.0], LEVEL)
                rates = " ".join(f"{(v < LEVEL).mean():.3f}" for v in p.values())
                adjusted = " ".join(f"{(v < critical).mean():.3f}" for v in p.values())
                null = by_class(p[0.0] < LEVEL, values["", "mastered", 0.0], 3)
                print(f"  {kind:4s} {name:11s} regular {null}")
                print(f"       by rho {rates}; size-adjusted {adjusted}")
            right = " ".join(f"{values[kind, 'right', share].mean():.3f}" for share in SHARES)
            print(f"       classified correctly {right}", flush=True)


def cdm() -> None:
    """R CDM and flexpydcm on the same responses and probabilities."""
    probs, pi, patterns = design_values(24)
    classes, x = draw(probs, pi, 4000, np.random.default_rng(3))
    mastered = patterns[classes].sum(axis=1)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        pd.DataFrame(x.astype(int)).to_csv(path / "x.csv", header=False, index=False)
        pd.DataFrame(probs).to_csv(path / "p.csv", header=False, index=False)
        np.savetxt(path / "pi.csv", pi)
        (path / "run.R").write_text(R_SCRIPT)
        subprocess.run(["Rscript", str(path / "run.R"), folder], check=True)
        out = json.loads((path / "out.json").read_text())
    for kind, target in TARGETS.items():
        ours = run_test(probs, pi, x, target)[1] < LEVEL
        print(f"{kind:4s} flexpydcm            {by_class(ours, mastered, 3)}")
        for name in ("strict", "default"):
            theirs = np.asarray(out[name][kind], dtype=float) < LEVEL
            print(
                f"{kind:4s} CDM, {name:7s} settings {by_class(theirs, mastered, 3)}; "
                f"same decision for {(theirs == ours).mean():.4f} of the persons"
            )


PARTS = {
    "grid": grid,
    "causes": causes,
    "options": options,
    "conditional": conditional,
    "cdm": cdm,
}


def main() -> None:
    """Run the chosen parts."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("parts", nargs="*", metavar="part", help=", ".join(PARTS))
    chosen = parser.parse_args().parts or list(PARTS)
    for name in chosen:
        if name not in PARTS:
            parser.error(f"unknown part {name!r}; choose from {', '.join(PARTS)}")
        print(f"== {name}")
        PARTS[name]()


if __name__ == "__main__":
    main()

"""Compare the nonparametric classification methods with R NPCDTools ``NPC()`` and ``GNPC()``.

Three data sets: the bundled ECPE (3 attributes) and fraction subtraction (8 attributes) data,
and responses simulated from the A-CDM (4 attributes, 24 items, 400 persons), where the ideal
responses of the G-DINA family differ from those of the DINA model.

NPCDTools draws among the patterns at the smallest distance at random. The reference therefore
holds, for ``NPC()``, the distances (``loss.matrix``), the number of tied patterns and the class
of every person, compared where there is no tie. ``GNPC()`` is compared iteration by iteration
(``track.convergence = TRUE``): from NPCDTools' classes of iteration t - 1, flexpydcm's update
must give its ideal responses of iteration t and, where there is no tie, its classes. The final
classification is compared when it does not depend on NPCDTools' seed (several seeds give the
same result).

Run with ``uv run python benchmarks/compare_nonparametric.py``; ``--write-reference`` saves the
results for ``tests/test_nonparametric.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import ACDM, Model, simulate  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402
from flexpydcm.datasets import load_ecpe, load_fraction_subtraction  # noqa: E402
from flexpydcm.nonparametric import GNPC, NPC, classify  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(NPCDTools))
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
cases <- fromJSON(file.path(dir, "cases.json"), simplifyVector = FALSE)
out <- list()
for (name in names(cases)) {
  case <- cases[[name]]
  Y <- as.matrix(read.csv(file.path(dir, paste0(name, "_y.csv")), header = FALSE))
  Q <- as.matrix(read.csv(file.path(dir, paste0(name, "_q.csv")), header = FALSE))
  res <- list()
  for (setting in case$npc) {
    set.seed(1)
    f <- NPC(Y, Q, distance = setting$distance, gate = setting$gate,
             wg = setting$wg, ws = setting$ws)
    res[[setting$label]] <- list(pattern = f$pattern, class = f$est.class, n_tie = f$n.tie,
                                 loss = t(f$loss.matrix))
  }
  for (setting in case$gnpc) {
    runs <- lapply(1:3, function(seed) {
      set.seed(seed)
      GNPC(Y, Q, fixed.w = setting$fixed_w, tol = 0, max.iter = 100)
    })
    f <- runs[[1]]
    same <- all(sapply(runs, function(r) identical(r$class, f$class)))
    conv <- f$convergence
    res[[setting$label]] <- list(
      pattern = f$pattern, class = f$class, seed_invariant = same,
      n_iter = f$algorithm.status$n.iter, converged = f$algorithm.status$converged,
      ideal = f$ideal.response, total_distance = conv$total.distance,
      history_class = conv$classifications,
      history_ideal = lapply(conv$ideal.response.history, unname))
  }
  out[[name]] <- res
}
write(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE),
      file.path(dir, "out.json"))
cat(as.character(packageVersion("NPCDTools")), "\n")
"""

REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "nonparametric.json"

NPC_SETTINGS = {
    "and_hamming": NPC(gate="and", distance="hamming"),
    "or_hamming": NPC(gate="or", distance="hamming"),
    "and_weighted": NPC(gate="and", distance="weighted_hamming"),
    "and_penalized": NPC(gate="and", distance="weighted_hamming", slip_weight=2.0),
}
R_NPC = {
    "and_hamming": {"distance": "hamming", "gate": "AND", "wg": 1, "ws": 1},
    "or_hamming": {"distance": "hamming", "gate": "OR", "wg": 1, "ws": 1},
    "and_weighted": {"distance": "whamming", "gate": "AND", "wg": 1, "ws": 1},
    "and_penalized": {"distance": "penalized", "gate": "AND", "wg": 1, "ws": 2},
}
GNPC_SETTINGS = {
    "gnpc": GNPC(),
    "gnpc_proportional": GNPC(start="proportional"),
}
R_GNPC = {"gnpc": {"fixed_w": False}, "gnpc_proportional": {"fixed_w": True}}

SIMULATED_Q = np.array(
    [
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
        [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
        [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1],
        [1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1],
        [1, 1, 1, 0], [0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1],
        [1, 1, 0, 0], [0, 1, 1, 0], [1, 1, 1, 1], [1, 0, 1, 0],
    ]
)  # fmt: skip


def datasets() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Responses and Q-matrix of every case."""
    ecpe = load_ecpe()
    fraction = load_fraction_subtraction()
    simulated = simulate(
        Model.uniform(ACDM(), q_matrix=SIMULATED_Q), 400, guessing=0.15, slip=0.15, seed=11
    )
    return {
        "ecpe": (ecpe.responses.to_numpy(), ecpe.q_matrix.to_numpy()),
        "fraction": (fraction.responses.to_numpy(), fraction.q_matrix.to_numpy()),
        "simulated": (simulated.responses.to_numpy(), SIMULATED_Q),
    }


def pattern_order(r_patterns: Any, n_attributes: int) -> np.ndarray:
    """``order[r] = flexpydcm's index of NPCDTools' pattern r``."""
    ours = attribute_patterns(n_attributes)
    powers = 2 ** np.arange(n_attributes - 1, -1, -1)
    theirs = np.asarray(r_patterns).reshape(-1, n_attributes) @ powers
    assert np.array_equal(ours @ powers, np.arange(len(ours)))
    return theirs.astype(int)


def compare_npc(responses: np.ndarray, q: np.ndarray, method: NPC, r: dict[str, Any]) -> dict:
    """Differences of flexpydcm's NPC from NPCDTools'."""
    order = pattern_order(r["pattern"], q.shape[1])
    result = classify(responses, q_matrix=q, method=method)
    loss = np.empty((len(responses), len(order)))
    loss[:, order] = np.asarray(r["loss"])
    n_tie = np.asarray(r["n_tie"])
    r_tied = np.where(n_tie == 0, 1, n_tie)
    untied = r_tied == 1
    classes = order[np.asarray(r["class"]) - 1]
    ours = np.array([int(label, 2) for label in result.classes])
    return {
        "distance": float(np.abs(result.distances.to_numpy() - loss).max()),
        "same_ties": bool(np.array_equal(result.n_tied.to_numpy(), r_tied)),
        "n_tied_persons": int((~untied).sum()),
        "same_classes": bool(np.array_equal(ours[untied], classes[untied])),
    }


def compare_gnpc(responses: np.ndarray, q: np.ndarray, method: GNPC, r: dict[str, Any]) -> dict:
    """Iteration-wise and final differences of flexpydcm's GNPC from NPCDTools'."""
    from flexpydcm.nonparametric import _assign, _Problem, gnpc_ideal_responses

    n_attributes = q.shape[1]
    order = pattern_order(r["pattern"], n_attributes)
    spec = Model.uniform(ACDM(), q_matrix=q)
    observed = np.ones_like(responses, dtype=float)
    problem = _Problem.build(spec, responses.astype(float), observed)
    history_class = order[np.asarray(r["history_class"]).reshape(r["n_iter"], -1) - 1]
    ideal_difference = 0.0
    class_mismatch = 0
    for t in range(1, r["n_iter"]):
        theirs = np.empty((len(order), q.shape[0]))
        theirs[order] = np.asarray(r["history_ideal"][t])
        ideal = gnpc_ideal_responses(problem, history_class[t - 1])
        ideal_difference = max(ideal_difference, float(np.abs(ideal - theirs).max()))
        distances = problem.distances(ideal, 2)
        classes, n_tied = _assign(distances, np.random.default_rng(0))
        untied = n_tied == 1
        class_mismatch += int((classes[untied] != history_class[t][untied]).sum())
    result = classify(responses, q_matrix=q, method=method)
    ours = np.array([int(label, 2) for label in result.classes])
    final = order[np.asarray(r["class"]) - 1]
    theirs_ideal = np.empty((len(order), q.shape[0]))
    theirs_ideal[order] = np.asarray(r["ideal"])
    return {
        "iterations_checked": r["n_iter"] - 1,
        "ideal": ideal_difference,
        "class_mismatch": class_mismatch,
        "seed_invariant": bool(r["seed_invariant"]),
        "same_final_classes": bool(np.array_equal(ours, final)),
        "final_agreement": float(np.mean(ours == final)),
        "total_distance": (
            float(result.history["total_distance"].iloc[-1]),
            float(r["total_distance"][-1]),
        ),
        "r_converged": bool(r["converged"]),
        "final_ideal": float(np.abs(result.ideal_responses.to_numpy() - theirs_ideal).max()),
        "n_iter": (result.n_iter, r["n_iter"]),
    }


def run_r(data: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[str, dict[str, Any]]:
    """Run NPCDTools on every case."""
    cases = {
        name: {
            "npc": [{"label": label, **setting} for label, setting in R_NPC.items()],
            "gnpc": [{"label": label, **setting} for label, setting in R_GNPC.items()],
        }
        for name in data
    }
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        for name, (responses, q) in data.items():
            np.savetxt(tmp / f"{name}_y.csv", responses, fmt="%d", delimiter=",")
            np.savetxt(tmp / f"{name}_q.csv", q, fmt="%d", delimiter=",")
        (tmp / "cases.json").write_text(json.dumps(cases))
        (tmp / "run.R").write_text(R_SCRIPT)
        version = (
            subprocess.run(
                ["Rscript", str(tmp / "run.R"), str(tmp)],
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()[-1]
        )
        return version, json.loads((tmp / "out.json").read_text())


def reference_subset(r: dict[str, Any], name: str) -> dict[str, Any]:
    """The part of NPCDTools' output saved for the tests.

    The distances of the first 10 persons and every person's smallest distance; the history of
    GNPC only for the simulated data.
    """
    history = ("history_class", "history_ideal") if name == "simulated" else ()
    saved: dict[str, Any] = {}
    for label, value in r.items():
        if label in R_NPC:
            loss = np.asarray(value["loss"])
            saved[label] = {
                "pattern": value["pattern"],
                "class": value["class"],
                "n_tie": value["n_tie"],
                "min_loss": loss.min(axis=1).tolist(),
                "loss_head": loss[:10].tolist(),
            }
        else:
            saved[label] = {
                key: value[key]
                for key in (
                    "pattern",
                    "class",
                    "seed_invariant",
                    "n_iter",
                    "converged",
                    "ideal",
                    "total_distance",
                    *history,
                )
            }
    return saved


def main(*, write_reference: bool = False) -> None:
    """Run NPCDTools and print the differences from flexpydcm."""
    data = datasets()
    version, r = run_r(data)
    print(f"NPCDTools {version}")
    for name, (responses, q) in data.items():
        print(
            f"== {name}: {responses.shape[0]} persons, {q.shape[0]} items, {q.shape[1]} attributes"
        )
        for label, method in NPC_SETTINGS.items():
            print(f"  {label}: {compare_npc(responses, q, method, r[name][label])}")
        for label, method in GNPC_SETTINGS.items():
            print(f"  {label}: {compare_gnpc(responses, q, method, r[name][label])}")
    if write_reference:
        saved = {
            "npcdtools_version": version,
            "simulated_responses": data["simulated"][0].astype(int).tolist(),
            **{name: reference_subset(r[name], name) for name in data},
        }
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH} ({REFERENCE_PATH.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

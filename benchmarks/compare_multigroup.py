"""Compare multiple-group estimation with R CDM and GDINA.

Two groups with different attribute distributions; two items work differently in the second
group. DINA and G-DINA models are fitted with all items shared across groups (measurement
invariance), with the two items freed, and with every item freed, by CDM's
``gdina(group =, invariance =)`` and (all items shared) GDINA's ``GDINA(group =)``. The
log-likelihoods, numbers of parameters, item-by-class probabilities and class proportions of
every group are compared with flexpydcm's ``Model.with_groups`` / ``free_across_groups`` fits.

Run with ``uv run python benchmarks/compare_multigroup.py``; ``--write-reference`` saves the
results for ``tests/test_multigroup.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, EM, GDINA, Model, Saturated, fit, simulate  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(CDM))
suppressMessages(library(GDINA))
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
g <- scan(file.path(dir, "g.csv"), quiet = TRUE)
colnames(X) <- paste0("item", seq_len(ncol(X)))
freed <- scan(file.path(dir, "freed.csv"), what = "", quiet = TRUE)
invariances <- list(all = TRUE, two = setdiff(colnames(X), freed), none = FALSE)
out <- list()
for (model in c("DINA", "GDINA")) {
  for (case in names(invariances)) {
    f <- gdina(X, Q, group = g, invariance = invariances[[case]], rule = model,
               conv.crit = 1e-9, dev.crit = 1e-9, maxit = 10000, progress = FALSE)
    irf <- IRT.irfprob(f)
    out[[paste(model, case)]] <- list(
      loglik = unbox(as.numeric(logLik(f))), n_params = unbox(f$Npars),
      items = dimnames(irf)[[1]], patterns = attr(irf, "theta"),
      item_class_probs = irf[, 2, ], class_probs = t(attr(irf, "prob.theta")))
  }
  h <- GDINA(X, Q, group = g, model = model, verbose = 0,
             control = list(conv.crit = 1e-9, maxitr = 10000))
  out[[paste(model, "gdina")]] <- list(
    loglik = unbox(as.numeric(logLik(h))), n_params = unbox(npar(h)$`No. of parameters`),
    patterns = extract(h, "attributepattern"), item_class_probs = extract(h, "LCprob.parm"),
    class_probs = extract(h, "posterior.prob"))
}
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("CDM")), as.character(packageVersion("GDINA")), "\n")
"""

Q_MATRIX = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 2 + [[1, 1, 1]] * 2
)
ITEM_MODELS = {"DINA": DINA(), "GDINA": GDINA()}
FREED = ["item7", "item13"]
FREE = {"all": [], "two": FREED, "none": [f"item{j + 1}" for j in range(len(Q_MATRIX))]}
GROUPS = ("g1", "g2")
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "multigroup.json"


def simulate_groups(n_per_group: int = 1500) -> tuple[np.ndarray, np.ndarray]:
    """Responses of two groups and every person's group label."""
    spec = Model.uniform(GDINA(), q_matrix=Q_MATRIX)
    patterns = attribute_patterns(Q_MATRIX.shape[1])
    mastery = patterns.sum(axis=1)
    class_probs = [np.exp(-0.4 * mastery), np.exp(0.4 * mastery)]
    guessing = np.full(len(Q_MATRIX), 0.2)
    slip = np.full(len(Q_MATRIX), 0.15)
    responses = []
    for g, probs in enumerate(class_probs):
        if g == 1:  # the freed items are harder in the second group
            guessing[[6, 12]], slip[[6, 12]] = 0.05, 0.35
        data = simulate(
            spec,
            n_per_group,
            guessing=guessing,
            slip=slip,
            class_probs=probs / probs.sum(),
            seed=20 + g,
        )
        responses.append(data.responses.to_numpy())
    labels = np.repeat(GROUPS, n_per_group)
    return np.vstack(responses), labels


def our_fit(model: str, case: str, responses: np.ndarray, labels: np.ndarray):  # type: ignore[no-untyped-def]
    """flexpydcm's fit of a model and invariance case."""
    spec = Model.uniform(ITEM_MODELS[model], q_matrix=Q_MATRIX).with_groups(
        g1=Saturated(), g2=Saturated()
    )
    if FREE[case]:
        spec = spec.free_across_groups(items=FREE[case])
    return fit(spec, responses, group=labels, method=EM(tol=1e-10, max_iter=20000), se=None)


def r_item_name(item: str, group: str | None) -> str:
    """CDM's name of a (possibly group-specific) item."""
    return item if group is None else f"{item}_group{GROUPS.index(group) + 1}"


def reorder_classes(r_patterns, values):  # type: ignore[no-untyped-def]
    """Put R's classes (last axis) into flexpydcm's pattern order."""
    r_patterns = np.asarray(r_patterns)
    order = [
        int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
        for row in attribute_patterns(Q_MATRIX.shape[1])
    ]
    return np.asarray(values)[..., order]


def main(*, write_reference: bool = False) -> None:
    """Run CDM and GDINA and print the largest differences from flexpydcm."""
    responses, labels = simulate_groups()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", responses, fmt="%d", delimiter=",")
        np.savetxt(tmp / "q.csv", Q_MATRIX, fmt="%d", delimiter=",")
        np.savetxt(tmp / "g.csv", [GROUPS.index(label) + 1 for label in labels], fmt="%d")
        (tmp / "freed.csv").write_text("\n".join(FREED) + "\n")
        (tmp / "fit.R").write_text(R_SCRIPT)
        versions = (
            subprocess.run(
                ["Rscript", str(tmp / "fit.R"), str(tmp)],
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()[-1]
            .split()
        )
        r_out = json.loads((tmp / "out.json").read_text())

    saved: dict[str, object] = {
        "cdm_version": versions[0],
        "gdina_version": versions[1],
        "q_matrix": Q_MATRIX.tolist(),
        "responses": responses.astype(int).tolist(),
        "groups": labels.tolist(),
    }
    print(f"CDM {versions[0]}, GDINA {versions[1]}, N={len(responses)}")
    for model in ITEM_MODELS:
        for case in [*FREE, "gdina"]:
            r = r_out[f"{model} {case}"]
            result = our_fit(model, "all" if case == "gdina" else case, responses, labels)
            r_items = r.get("items", [f"item{j + 1}" for j in range(len(Q_MATRIX))])
            rows = [r_items.index(r_item_name(*row)) for row in result._design.item_rows]
            item_class_probs = reorder_classes(r["patterns"], r["item_class_probs"])[rows]
            class_probs = reorder_classes(r["patterns"], r["class_probs"])
            print(
                f"{model} {case:5s}: loglik {result.loglik - r['loglik']:+.1e}, "
                f"n_params {result.n_params} vs {r['n_params']}, "
                f"max |item prob diff| "
                f"{np.abs(result.item_class_probs - item_class_probs).max():.1e}, "
                f"max |class prob diff| {np.abs(result.class_probs - class_probs).max():.1e}"
            )
            saved[f"{model} {case}"] = {
                "loglik": r["loglik"],
                "n_params": r["n_params"],
                "item_class_probs": item_class_probs.tolist(),
                "class_probs": class_probs.tolist(),
            }

    if write_reference:
        REFERENCE_PATH.parent.mkdir(exist_ok=True)
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

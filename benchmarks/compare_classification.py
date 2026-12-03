"""Compare classification accuracy and consistency with R CDM and GDINA.

At each package's estimates (item-by-class probabilities and class proportions), flexpydcm's
statistics are compared with ``Pa_est`` / ``Pc_est`` of CDM's ``cdm.est.class.accuracy()``
(MAP and MLE classification, patterns and attributes) and with ``tau`` / ``tau_k`` / the
diagonal of the classification matrix of GDINA's ``CA()``.

Run with ``uv run python benchmarks/compare_classification.py``; ``--write-reference`` saves
the results for ``tests/test_classification.py``, which then runs without R.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from flexpydcm import GDINA, Model, _core, simulate  # noqa: E402
from flexpydcm._classification import classification_statistics  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(CDM))
suppressMessages(library(GDINA))
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
out <- list()
for (case in c("dina", "gdina", "dina_missing")) {
  X <- as.matrix(read.csv(file.path(dir, paste0(case, ".csv")), header = FALSE,
                          na.strings = "NaN"))
  rule <- if (case == "gdina") "GDINA" else "DINA"
  f <- gdina(X, Q, rule = rule, progress = FALSE, conv.crit = 1e-8, dev.crit = 1e-8,
             maxit = 5000)
  irf <- IRT.irfprob(f)
  acc <- cdm.est.class.accuracy(f, n.sims = 0)$statistics
  g <- GDINA(X, Q, model = rule, verbose = 0, control = list(conv.crit = 1e-8, maxitr = 5000))
  ca <- CA(g, what = "MAP")
  out[[case]] <- list(
    cdm = list(patterns = attr(irf, "theta"), item_class_probs = irf[, 2, ],
               class_probs = attr(irf, "prob.theta"), statistic = rownames(acc),
               pa = acc$Pa_est, pc = acc$Pc_est),
    gdina = list(patterns = extract(g, "attributepattern"),
                 item_class_probs = extract(g, "LCprob.parm"),
                 class_probs = c(extract(g, "posterior.prob")),
                 tau = ca$tau, tau_k = unname(ca$tau_k), tau_l = unname(ca$tau_l)))
}
write(toJSON(out, digits = NA, matrix = "rowmajor"), file.path(dir, "out.json"))
cat(as.character(packageVersion("CDM")), as.character(packageVersion("GDINA")), "\n")
"""

Q_MATRIX = np.array(
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]] * 2 + [[1, 1, 0], [1, 0, 1], [0, 1, 1]] * 2 + [[1, 1, 1]] * 2
)
REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "classification.json"


def our_statistics(item_class_probs, class_probs, responses, method):  # type: ignore[no-untyped-def]
    """flexpydcm's statistics at given probabilities, in flexpydcm's class order."""
    observed = ~np.isnan(responses)
    x = jnp.asarray(np.where(observed, responses, 0.0))
    w = jnp.asarray(observed.astype(float))
    log_p = jnp.log(jnp.asarray(item_class_probs))
    log_1mp = jnp.log1p(-jnp.asarray(item_class_probs))
    log_prior = jnp.log(jnp.asarray(class_probs))
    posterior = np.asarray(_core.class_posterior(log_p, log_1mp, log_prior, x, w)[0])
    likelihood = np.asarray(_core.class_posterior(log_p, log_1mp, 0 * log_prior, x, w)[0])
    ranking = posterior if method == "MAP" else likelihood
    return classification_statistics(
        posterior,
        ranking.argmax(axis=1),
        np.asarray(class_probs),
        attribute_patterns(Q_MATRIX.shape[1]),
    )


def reorder(r_patterns, item_class_probs, class_probs):  # type: ignore[no-untyped-def]
    """Put R's classes into flexpydcm's pattern order."""
    r_patterns = np.asarray(r_patterns)
    order = [
        int(np.flatnonzero((r_patterns == row).all(axis=1))[0])
        for row in attribute_patterns(Q_MATRIX.shape[1])
    ]
    return np.asarray(item_class_probs)[:, order], np.asarray(class_probs)[order], order


def main(n_persons: int = 1000, *, write_reference: bool = False) -> None:
    """Run CDM and GDINA and print the largest differences from flexpydcm."""
    complete = simulate(
        Model.uniform(GDINA(), q_matrix=Q_MATRIX), n_persons, guessing=0.2, slip=0.15, seed=7
    ).responses.to_numpy()
    datasets = {
        "dina": complete,
        "gdina": complete,
        "dina_missing": np.where(
            np.random.default_rng(8).random(complete.shape) < 0.1, np.nan, complete
        ),
    }
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        for name, values in datasets.items():
            np.savetxt(tmp / f"{name}.csv", values, delimiter=",", fmt="%g")
        np.savetxt(tmp / "q.csv", Q_MATRIX, fmt="%d", delimiter=",")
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
        )  # CDM also prints its table
        r_out = json.loads((tmp / "out.json").read_text())

    saved: dict[str, object] = {
        "cdm_version": versions[0],
        "gdina_version": versions[1],
        "q_matrix": Q_MATRIX.tolist(),
        "responses": complete.astype(int).tolist(),
        "responses_missing": datasets["dina_missing"].tolist(),
    }
    print(f"CDM {versions[0]}, GDINA {versions[1]}, N={n_persons}")
    for name, responses in datasets.items():
        cdm = r_out[name]["cdm"]
        item_class_probs, class_probs, _ = reorder(
            cdm["patterns"], cdm["item_class_probs"], cdm["class_probs"]
        )
        largest = 0.0
        for method in ("MAP", "MLE"):
            accuracy, consistency, attr_accuracy, attr_consistency, _, _ = our_statistics(
                item_class_probs, class_probs, responses, method
            )
            rows = [f"{method}_patt"] + [f"{method}_V{k + 1}" for k in range(3)]
            index = [cdm["statistic"].index(row) for row in rows]
            ours_pa = np.concatenate([[accuracy], attr_accuracy])
            ours_pc = np.concatenate([[consistency], attr_consistency])
            largest = max(
                largest,
                np.abs(ours_pa - np.asarray(cdm["pa"])[index]).max(),
                np.abs(ours_pc - np.asarray(cdm["pc"])[index]).max(),
            )
        gdina = r_out[name]["gdina"]
        g_items, g_classes, order = reorder(
            gdina["patterns"], gdina["item_class_probs"], gdina["class_probs"]
        )
        accuracy, _, attr_accuracy, _, class_accuracy, _ = our_statistics(
            g_items, g_classes, responses, "MAP"
        )
        gdina_difference = max(
            abs(accuracy - gdina["tau"][0]),
            np.abs(attr_accuracy - np.asarray(gdina["tau_k"])).max(),
            np.nanmax(np.abs(class_accuracy - np.asarray(gdina["tau_l"])[order])),
        )
        print(
            f"{name}: CDM Pa/Pc max |difference| {largest:.1e}, "
            f"GDINA tau/tau_k/tau_l max |difference| {gdina_difference:.1e}"
        )
        saved[name] = {
            "cdm": {
                "item_class_probs": item_class_probs.tolist(),
                "class_probs": class_probs.tolist(),
                "statistic": cdm["statistic"],
                "pa": cdm["pa"],
                "pc": cdm["pc"],
            },
            "gdina": {
                "item_class_probs": g_items.tolist(),
                "class_probs": g_classes.tolist(),
                "tau": gdina["tau"][0],
                "tau_k": gdina["tau_k"],
                "tau_l": np.asarray(gdina["tau_l"])[order].tolist(),
            },
        }

    if write_reference:
        REFERENCE_PATH.parent.mkdir(exist_ok=True)
        REFERENCE_PATH.write_text(json.dumps(saved).replace("NaN", "null"))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

"""Compare the Hull method and the identifiability conditions with R cdmTools.

The data and the misspecified Q-matrix are those of ``benchmarks/compare_q_validation.py``.
cdmTools' ``valQ(iterative = "none")`` gives the suggested Q-matrices for the PVAF and McFadden's
R2, and its internal ``extract.Hull()`` and ``select.q()`` the fit indices and the ratios of
slopes. flexpydcm's are computed at GDINA's estimates and from its own fit.

``is.Qid(model = "DINA")`` is compared on random Q-matrices: its ``strict`` flag (Conditions A,
B and C of Gu & Xu, 2021) and, where flexpydcm decides, its ``generic`` flag. Its check for
other models is not used as a reference: it does not test the diagonals of the two blocks of
Condition D.

Run with ``uv run python benchmarks/compare_q_hull.py``; ``--write-reference`` saves the results
for ``tests/test_q_hull.py``, which then runs without R. Without an installed cdmTools (its
dependencies need Rust and GMP), set ``CDMTOOLS_SOURCE`` to the unpacked source package from
CRAN: its R files are then sourced, which needs R GDINA only.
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

sys.path.insert(0, str(Path(__file__).parent))
from compare_q_validation import WRONG_Q, posterior_at, simulate_responses  # noqa: E402

from flexpydcm import EM, GDINA, Model, check_identifiability, fit  # noqa: E402
from flexpydcm._design import attribute_patterns  # noqa: E402
from flexpydcm._qmatrix import mcfadden_r2, pvaf, suggest_by_hull  # noqa: E402

R_SCRIPT = r"""
suppressMessages(library(GDINA))
suppressMessages(library(jsonlite))
dir <- commandArgs(trailingOnly = TRUE)[1]
src <- Sys.getenv("CDMTOOLS_SOURCE")
if (src == "") {
  ct <- asNamespace("cdmTools")
  version <- as.character(packageVersion("cdmTools"))
} else {
  ct <- new.env()
  for (f in c("helper.R", "valQ.R", "is.Qid.R")) sys.source(file.path(src, "R", f), envir = ct)
  version <- paste(read.dcf(file.path(src, "DESCRIPTION"))[, "Version"], "(source)")
}
X <- as.matrix(read.csv(file.path(dir, "x.csv"), header = FALSE))
Q <- as.matrix(read.csv(file.path(dir, "q.csv"), header = FALSE))
f <- GDINA(X, Q, model = "GDINA", verbose = 0, control = list(conv.crit = 1e-9, maxitr = 10000))
out <- list(patterns = extract(f, "attributepattern"),
            item_class_probs = extract(f, "LCprob.parm"),
            class_probs = c(extract(f, "posterior.prob")))
for (index in c("PVAF", "R2")) {
  M <- ct$extract.Hull(f, index)[[1]]
  s <- ct$select.q(M, NULL)
  v <- ct$valQ(f, index = index, iterative = "none", verbose = FALSE)
  H <- s$H; H[is.na(H)] <- -999; H[is.infinite(H)] <- 999
  out[[index]] <- list(candidates = rownames(M), index = unname(t(M)),
                       best = unname(t(s$bKj$best.M)), st = unname(t(H)),
                       suggested = unname(v$sug.Q))
}
qs <- fromJSON(file.path(dir, "qs.json"), simplifyMatrix = FALSE)
out$identifiability <- lapply(qs, function(q) {
  q <- do.call(rbind, q); rownames(q) <- 1:nrow(q)
  r <- tryCatch(ct$is.Qid(q, model = "DINA"), error = function(e) NULL)
  if (is.null(r)) c(-1, -1) else c(as.integer(r$strict), as.integer(r$generic))
})
write(toJSON(out, digits = NA, matrix = "rowmajor", auto_unbox = TRUE),
      file.path(dir, "out.json"))
cat(version, "\n")
"""

REFERENCE_PATH = Path(__file__).parents[1] / "tests" / "reference" / "q_hull.json"
INDEX_NAMES = {"PVAF": "pvaf", "R2": "r2"}


def random_q_matrices(n: int = 300) -> list[list[list[int]]]:
    """Q-matrices with two to four attributes that contain the identity, and some that do not."""
    rng = np.random.default_rng(5)
    matrices = []
    for index in range(n):
        n_attributes = int(rng.integers(2, 5))
        extra = rng.integers(0, 2, size=(int(rng.integers(1, 7)), n_attributes))
        extra = extra[extra.sum(axis=1) > 0]
        identity = np.eye(n_attributes, dtype=int)
        blocks = [identity] * int(rng.integers(1, 3)) if index % 5 else []
        q = np.vstack([*blocks, extra]) if len(extra) or blocks else identity
        if (q.sum(axis=0) > 0).all():
            matrices.append(q.tolist())
    return matrices


def hull_at(item_class_probs, class_probs, responses, index):  # type: ignore[no-untyped-def]
    """flexpydcm's fit index, best values, st and suggested Q at given probabilities."""
    posterior = posterior_at(item_class_probs, class_probs, responses)
    observed = np.ones_like(responses)
    patterns = attribute_patterns(3)
    if index == "pvaf":
        values = pvaf(posterior, responses, observed, np.asarray(class_probs), patterns)[1]
    else:
        values = mcfadden_r2(posterior, responses, observed, patterns)
    suggested, _, best, statistics = suggest_by_hull(values, 3)
    return values, best, statistics, suggested


def st_array(values) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Decode the ratios of slopes saved by R (-999 for NA, 999 for infinite)."""
    st = np.asarray(values, dtype=float)
    st[st == -999] = np.nan
    st[st == 999] = np.inf
    return st


def main(*, write_reference: bool = False) -> None:
    """Run cdmTools and print the largest differences from flexpydcm."""
    responses = simulate_responses()
    matrices = random_q_matrices()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        np.savetxt(tmp / "x.csv", responses, fmt="%d", delimiter=",")
        np.savetxt(tmp / "q.csv", WRONG_Q, fmt="%d", delimiter=",")
        (tmp / "qs.json").write_text(json.dumps(matrices))
        (tmp / "fit.R").write_text(R_SCRIPT)
        version = (
            subprocess.run(
                ["Rscript", str(tmp / "fit.R"), str(tmp)],
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()[-1]
        )
        r = json.loads((tmp / "out.json").read_text())

    r_patterns = np.asarray(r["patterns"])
    order = [
        int(np.flatnonzero((r_patterns == row).all(axis=1))[0]) for row in attribute_patterns(3)
    ]
    item_class_probs = np.asarray(r["item_class_probs"])[:, order]
    class_probs = np.asarray(r["class_probs"])[order]
    print(f"cdmTools {version}, N={len(responses)}")
    result = fit(Model.uniform(GDINA(), q_matrix=WRONG_Q), responses, method=EM(tol=1e-9), se=None)
    for name, index in INDEX_NAMES.items():
        values, _, statistics, suggested = hull_at(item_class_probs, class_probs, responses, index)
        theirs = st_array(r[name]["st"])
        finite = np.isfinite(theirs)
        own = result.validate_q_matrix(responses, method="hull", hull_index=index)
        print(
            f"{name} at GDINA's estimates: max relative difference of the index "
            f"{np.abs(values / np.asarray(r[name]['index']) - 1).max():.1e}, of st "
            f"{np.abs(statistics[finite] / theirs[finite] - 1).max():.1e}; same hull vertices "
            f"{np.array_equal(np.isnan(statistics), np.isnan(theirs))}; same suggested Q "
            f"{np.array_equal(suggested, r[name]['suggested'])}; own fit: same suggested Q "
            f"{np.array_equal(own.q_matrix.to_numpy(), r[name]['suggested'])}"
        )

    flags = np.asarray(r["identifiability"])
    ours = [check_identifiability(q) for q in matrices]
    ran = flags[:, 0] >= 0
    strict = np.array([int(o.strict) for o in ours])
    decided = np.array([o.generic is not None for o in ours]) & ran
    generic = np.array([int(bool(o.generic)) for o in ours])
    print(
        f"is.Qid(model='DINA') on {ran.sum()} Q-matrices ({(~ran).sum()} errors in R): strict "
        f"agrees on {(strict[ran] == flags[ran, 0]).sum()}; generic decided for "
        f"{decided.sum()}, agrees on {(generic[decided] == flags[decided, 1]).sum()}"
    )
    for i in np.flatnonzero(decided & (generic != flags[:, 1]))[:5]:
        print("  generic differs:", matrices[i], "ours", ours[i].generic, "is.Qid", flags[i, 1])

    if write_reference:
        saved = {
            "cdmtools_version": version,
            "item_class_probs": item_class_probs.tolist(),
            "class_probs": class_probs.tolist(),
            **{INDEX_NAMES[name]: r[name] for name in INDEX_NAMES},
            "q_matrices": matrices,
            "identifiability": flags.tolist(),
        }
        REFERENCE_PATH.write_text(json.dumps(saved))
        print(f"wrote {REFERENCE_PATH}")


if __name__ == "__main__":
    main(write_reference="--write-reference" in sys.argv)

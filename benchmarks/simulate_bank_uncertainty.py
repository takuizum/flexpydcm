"""Coverage of the standard errors of forms linked to an item bank, with and without its error.

Form a (the bank) and form b share six items and have six items each of their own; the populations
differ. The bank is fitted, form b is fitted with ``fix_common_items()``, and form c with the items
of form b fixed (six common, six new). For the item parameters and the log-odds of the classes of
b and c the rates at which the nominal 95% intervals contain the true values are printed for the
standard errors of the fit (the bank taken as known) and for those of
``propagate_bank_uncertainty()``, and the ratios of the mean standard error to the standard
deviation of the estimates. Forms a and b are also fitted together, for comparison.

Run with ``uv run python benchmarks/simulate_bank_uncertainty.py [model n_bank n_new]``, e.g.
``GDINA 500 2000`` for one condition.
"""

from __future__ import annotations

import sys
import warnings

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

from flexpydcm import (  # noqa: E402
    DINA,
    GDINA,
    LinkedFitResult,
    Model,
    Saturated,
    fit,
    fix_common_items,
    propagate_bank_uncertainty,
    simulate,
)

REQUIRED = [[1, 0], [0, 1], [1, 1]] * 2
BLOCKS = {"a": "xa", "b": "xb", "c": "bc"}  # the items of every form: blocks of six items
CLASS_PROBS = {"a": [0.4, 0.2, 0.2, 0.2], "b": [0.2, 0.2, 0.2, 0.4], "c": [0.15, 0.15, 0.2, 0.5]}
GUESSING = 0.2
SLIP = 0.2


def form(model, blocks):  # type: ignore[no-untyped-def]
    """Return the model of a form."""
    items = [f"{block}{j + 1}" for block in blocks for j in range(6)]
    q_matrix = pd.DataFrame(REQUIRED * len(blocks), index=items, columns=["A1", "A2"])
    return Model.uniform(model, q_matrix=q_matrix)


def truth(names, items, class_probs):  # type: ignore[no-untyped-def]
    """Return the true value of every row of ``free_parameters``."""
    patterns = dict(zip(("00", "01", "10", "11"), class_probs, strict=True))
    values = []
    for block, item, param in names:
        if block == "latent":
            a, b = param.removeprefix("log(").removesuffix(")").split("/")
            values.append(np.log(patterns[a] / patterns[b]))
        else:
            values.append(items[item, param])
    return np.array(values)


def intervals(frame, items, class_probs, column):  # type: ignore[no-untyped-def]
    """Return estimate minus truth and the standard error, by block and parameter."""
    names = list(zip(frame["block"], frame["item"], frame["param"], strict=True))
    labels = [f"{b} {i} {p}" if b == "item" else f"{b} {p}" for b, i, p in names]
    error = frame["estimate"].to_numpy() - truth(names, items, class_probs)
    return pd.DataFrame({"error": error, "se": frame[column].to_numpy()}, index=labels)


def condition(model, n_bank: int, n_new: int, replications: int = 300) -> None:  # type: ignore[no-untyped-def]
    """Print the coverage rates and the ratios of the standard errors."""
    specs = {name: form(model, blocks) for name, blocks in BLOCKS.items()}
    joint = form(model, "xab").with_groups(a=Saturated(), b=Saturated())
    runs: dict[tuple[str, str], list[pd.DataFrame]] = {}
    for seed in range(replications):
        samples = {
            name: simulate(
                spec,
                n_bank if name == "a" else n_new,
                guessing=GUESSING,
                slip=SLIP,
                class_probs=CLASS_PROBS[name],
                seed=10 * seed + g,
            )
            for g, (name, spec) in enumerate(specs.items())
        }
        data = {name: s.responses for name, s in samples.items()}
        items = pd.concat([s.parameters for s in samples.values()])
        items = dict(
            zip(zip(items["item"], items["param"], strict=True), items["value"], strict=True)
        )
        bank = fit(specs["a"], data["a"])
        previous: LinkedFitResult | None = None
        for name in ("b", "c"):
            source = bank if previous is None else previous
            result = fit(fix_common_items(specs[name], source), data[name])
            previous = propagate_bank_uncertainty(result, source, data[name])
            for column in ("se_fixed", "se"):
                runs.setdefault((name, column), []).append(
                    intervals(previous.parameters, items, CLASS_PROBS[name], column)
                )
        both = pd.concat([data["a"], data["b"]], ignore_index=True)
        together = fit(joint, both, group=np.repeat(["a", "b"], [n_bank, n_new]))
        frame = together.free_parameters.assign(se=np.sqrt(np.diag(together.vcov)))
        own = (frame["group"] == "b") if "group" in frame else frame["param"].str.startswith("b")
        keep = (frame["item"].astype(str).str.startswith("b")) | (
            (frame["block"] == "latent") & own
        )
        runs.setdefault(("b", "together"), []).append(
            intervals(frame[keep], items, CLASS_PROBS["b"], "se")
        )
    for (name, column), frames in runs.items():
        table = pd.concat(frames)
        table["covered"] = table["error"].abs() <= 1.959964 * table["se"]
        for block in ("item", "latent"):
            rows = table[table.index.str.startswith(block)]
            by = rows.groupby(level=0)
            # The reference class of the log-odds is the largest one and can differ.
            enough = by.size() > replications / 2
            cover = by["covered"].mean()[enough]
            ratio = (by["se"].mean() / by["error"].std())[enough]
            print(
                f"{type(model).__name__:5} bank {n_bank} new {n_new} form {name} {column:8} "
                f"{block:6}: coverage {cover.mean():.3f} ({cover.min():.3f} to {cover.max():.3f}), "
                f"SE / SD {ratio.mean():.2f} ({ratio.min():.2f} to {ratio.max():.2f})",
                flush=True,
            )


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    MODELS = {"DINA": DINA(), "GDINA": GDINA()}
    if len(sys.argv) > 3:
        condition(MODELS[sys.argv[1]], int(sys.argv[2]), int(sys.argv[3]), *map(int, sys.argv[4:]))
    else:
        for item_model in MODELS.values():
            for sizes in ((500, 2000), (2000, 2000)):
                condition(item_model, *sizes)

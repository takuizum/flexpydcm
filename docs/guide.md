# User guide

English | [日本語](https://takuizum.github.io/flexpydcm/ja/guide/)

How to specify, fit and interpret diagnostic classification models with flexpydcm. The code on this
page runs top to bottom as one script, on simulated data. For analyses of real data with their
output, see the [examples](examples.md); for one kind of analysis at a time, explained step by step in
notebooks, the [tutorials](https://github.com/takuizum/flexpydcm-tutorials); for the limits of each feature, [features](features.md);
for the arguments of each function, the [API reference](reference.md).

1. [Setup and data](#1-setup-and-data)
2. [Specifying a model](#2-specifying-a-model)
3. [Fitting](#3-fitting)
4. [Reading the results](#4-reading-the-results)
5. [Variational Bayes](#5-variational-bayes)
6. [Fit and classification accuracy](#6-fit-and-classification-accuracy)
7. [Comparing models](#7-comparing-models)
8. [The distribution of the attributes](#8-the-distribution-of-the-attributes)
9. [The Q-matrix](#9-the-q-matrix)
10. [Groups, mixtures and clusters](#10-groups-mixtures-and-clusters)
11. [Polytomous responses](#11-polytomous-responses)
12. [Multiple-choice responses](#12-multiple-choice-responses)
13. [Longitudinal data](#13-longitudinal-data)
14. [Polytomous attributes](#14-polytomous-attributes)
15. [Nonparametric classification](#15-nonparametric-classification)
16. [Errors and warnings](#16-errors-and-warnings)
17. [Figures](#17-figures)
18. [Gibbs sampling (experimental)](#18-gibbs-sampling-experimental)

## 1. Setup and data

flexpydcm needs 64-bit floating point. `jax_enable_x64` is a global JAX setting, so the library
leaves it to you: enable it once, before the first fit. Otherwise `fit()` raises `PrecisionError`.

```python
import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import pandas as pd

from flexpydcm import DINA, EM, GDINA, VB, Model, fit, pool_plausible_values, simulate
```

- **Responses**: a DataFrame with one row per person and one column per item. Values are 0/1, and
  missing responses are NaN (missing at random; they are left out of the likelihood).
- **Q-matrix**: a DataFrame with items as rows and attributes as columns; 1 means that the item
  requires the attribute. Its index and columns give the item and attribute names, and the columns
  of the responses must be exactly the items of the model.

NumPy arrays also work; name the items and attributes with `items=` and `attribute_names=` when you
build the model. The data of this page are 1000 persons who answer 15 items on 3 attributes:

```python
patterns = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]]
q_matrix = pd.DataFrame(
    patterns * 2 + patterns[:3],
    index=[f"q{j}" for j in range(1, 16)],
    columns=["A1", "A2", "A3"],
)
spec = Model.uniform(GDINA(), q_matrix=q_matrix)
data = simulate(spec, 1000, guessing=0.2, slip=0.1, seed=1)
df = data.responses  # persons x items
data.attributes  # the true attribute patterns
```

`simulate()` also generates data for sequential, MC-DINA and longitudinal models. It refuses models with groups, mixture components or clusters: simulate each group, component or cluster from the model without them, with its own `class_probs`, and concatenate the responses.

### polars DataFrames

polars DataFrames are accepted wherever a DataFrame is (`pip install "flexpydcm[polars]"`); results are pandas. polars has no row labels, so persons are matched by their position, and a Q-matrix is read as follows:

- one row per item: a first string column gives the item names; without one, the rows are in item order, as for an array;
- one row per (item, option) or (item, step): the first two columns are those two.

### Item analysis before fitting

Before specifying a model, the items can be checked without one. These functions come from [flexpyctt](https://pypi.org/project/flexpyctt/), which is installed with flexpydcm (it needs only NumPy, SciPy and pandas); flexpydcm re-exports them as they are, as flexpyirt does. They take a pandas DataFrame or a NumPy array.

```python
from flexpydcm import coefficient_alpha, item_analysis, mantel_haenszel

item_analysis(df)  # difficulty, item-total and item-rest correlations
coefficient_alpha(df).alpha
group = np.where(np.arange(len(df)) % 2 == 0, "r", "f")
mantel_haenszel(df, group=group, focal="f").table  # DIF matched on the observed score
```

## 2. Specifying a model

A `Model` holds the item models, the Q-matrix and the distribution of the attributes. It is
immutable: every method returns a new model.

```python
Model.uniform(DINA(), q_matrix=q_matrix)  # the same model for every item

items = {item: GDINA() if item == "q4" else DINA() for item in q_matrix.index}
Model.from_items(items, q_matrix=q_matrix)  # one model per item
```

The item models for binary attributes are `GDINA` (saturated; link `"identity"`, `"logit"` or
`"log"`), `DINA`, `DINO`, `ACDM`, `LLM` and `RRUM`.

### Monotone items

With `monotone=True` the success probability never decreases when an attribute is added (for DINA,
guessing stays below one minus slip):

```python
fit(Model.uniform(GDINA(monotone=True), q_matrix=q_matrix), df)
```

### Your own item models

A subclass of `ItemModel` is an item model. It defines two class variables, which choose the
effects of the required attributes and the scale on which they add up:

| `structure` | Effects in the model | Built-in models |
|---|---|---|
| `"saturated"` | every main effect and interaction | `GDINA` |
| `"conjunctive"` | having all required attributes | `DINA` |
| `"disjunctive"` | having at least one required attribute | `DINO` |
| `"additive"` | main effects only | `ACDM`, `LLM`, `RRUM` |

`link` is `"identity"`, `"logit"` or `"log"`. For example, DINO on the logit scale:

```python
from typing import ClassVar

from flexpydcm import ItemModel


class LogitDINO(ItemModel):
    structure: ClassVar = "disjunctive"
    link: ClassVar = "logit"


fit(Model.uniform(LogitDINO(), q_matrix=q_matrix), df)
```

A subclass works like the built-in model with the same `structure` and `link`: estimation,
standard errors, scoring, model fit and the diagnostics of the result, sampling weights, the
bootstrap, profile-likelihood intervals, DIF screening and linking by common items, with the limits
these have for the built-in model. `monotone=True` takes the saturated, conjunctive and
disjunctive structures only, and `VB` the additive structure only with the logit link. Two things take the built-in classes only and refuse a subclass with
`SpecificationError`: saving with `to_json()`, and the experimental Gibbs sampler.

This is all that a subclass can change. flexpydcm does not read methods or other fields that you
add, so a new response function or design matrix cannot be written this way. A missing or unknown
`structure` or `link` raises `SpecificationError`. Leave the class variables `uses_levels` and
`level_effects` of polytomous attributes `False`: items then use mastery of the required level, as
the pG-DINA does.

### Fixed and equal parameters

Parameters have the names of `res.parameters` and values on the scale of the item's link:

```python
fit(spec.fix(item="q4", intercept=0.2), df)  # fix the intercept of q4 at 0.2
fit(spec.fix(item="q4", **{"A1:A2": 0.0}), df)  # drop an interaction
fit(spec.equal_across_items(items=None, params=["intercept"]), df)  # one guessing for all
```

## 3. Fitting

`fit()` estimates by marginal maximum likelihood with the EM algorithm unless told otherwise.

```python
res = fit(spec, df)
print(res.summary())
```

The settings of the algorithm are in `EM`, and `se` selects the standard errors:

```python
fit(spec, df, method=EM(tol=1e-7, max_iter=5000))
fit(spec, df, se="opg")  # "hessian" (default), "opg", "sandwich" or None
```

EM is accelerated by SQUAREM wherever the model supports it (see [features](features.md#estimation-methods)). It stops by
the same criterion as plain EM and reaches the same maximum in fewer EM steps. When the likelihood
has several local maxima, though, the two can stop at different ones; compare several starts with
`EM(n_starts=...)`. `EM(squarem=False)` gives plain EM.

`"hessian"` inverts the observed information, `"opg"` uses the outer product of the scores (as
R GDINA with `SE.type = 3`), and `"sandwich"` combines both.

### Several starting points

The likelihood of some models has several local maxima. `EM(n_starts=...)` runs a short EM from
random starting points, continues the best ones to convergence and keeps the highest maximum:

```python
multi = fit(spec, df, method=EM(n_starts=10, seed=1))
multi.starts  # log-likelihood of every start
```

### Posterior modes, starting values and a fixed mastery proportion

With priors, `EM` finds the posterior mode instead of the maximum of the likelihood, which keeps the
estimates of small samples away from 0 and 1. The priors add pseudo-counts to the M-step, so their
shapes must be at least 1:

```python
from flexpydcm import BetaPrior, DirichletPrior

priors = EM(item_prior=BetaPrior(1.5, 1.5), class_prior=DirichletPrior(1.25))
mode = fit(spec, df, method=priors)
mode.loglik  # the log-likelihood at the posterior mode
```

`item_prior` also takes a mapping from item names to priors; items left out get none. `init` starts
from an earlier fit of the same model, and `fixed_mastery` fixes the mastery proportion of one
attribute. Fits over a grid of values give its profile likelihood:

```python
attribute = spec.attribute_names[0]
profile = {
    p: fit(spec, df, method=EM(fixed_mastery={attribute: p}, init=res), se=None).loglik
    for p in (0.3, 0.4, 0.5)
}
```

### Editing the parameter table

`Model.parameter_table()` lists every parameter with its starting value, whether it is free, its prior
and its number `free_id`. Edit the table with pandas and pass it to `fit(..., table=...)`:

```python
table = spec.parameter_table()
table.loc["q4.intercept", ["value", "free"]] = [0.2, False]  # fix the intercept of q4 at 0.2
table.loc["q2.intercept", "free_id"] = table.loc["q1.intercept", "free_id"]  # make them equal
table.loc["q3.intercept", "value"] = 0.1  # change only the starting value
edited = fit(spec, df, table=table)
```

The table replaces the fixed and equal parameters of the model. Settings that it cannot express raise
an error that names the rows.

`FitResult.parameter_table()` is the same table with the estimates as values. Rows have the same names
in every model, so the values of an item bank can be copied into the table of a new form:

```python
bank = res.parameter_table()
common = table.index[table["item"].isin(["q1", "q2", "q3"])]
new = spec.parameter_table()
new.loc[common, "value"] = bank.loc[common, "value"]
new.loc[common, "free"] = False
fit(spec, df, table=new).n_params  # the other items and the class proportions
```

### Sampling weights

For a sample drawn with unequal probabilities (large-scale assessments, other surveys), pass one weight
per person with `weights=`. The estimates then maximise the weighted log-likelihood
$\sum_i w_i \log L_i$. Use `se="sandwich"`, the design-based standard errors (Binder, 1983):

```python
weights = np.random.default_rng(7).uniform(0.5, 2.0, len(df))  # yours come with the survey
weights *= len(df) / weights.sum()  # optional: the weights sum to the number of persons
survey = fit(spec, df, weights=weights, se="sandwich")
print(survey.summary())  # "persons: ... (sum of weights ...)"
```

The weights are used as given, not rescaled:

- `loglik`, `deviance`, `aic` and `bic` are on the scale of the weights, and `bic` uses the logarithm of
  the sum of the weights in place of $\log N$. Rescale the weights as above to compare them with an
  unweighted fit. R CDM always rescales them so.
- The estimates and the sandwich standard errors do not change when all weights are multiplied by the
  same number. With the priors of `EM(item_prior=..., class_prior=...)` they do, because the
  pseudo-counts of a prior are not weighted.
- `n_persons` counts the persons with a positive weight. Persons with weight 0 do not enter the
  estimation, but keep their row in `posterior`.

Integer weights give the same fit as repeating the rows. Only then are `se="hessian"` (the default) and
`se="opg"` valid, so `fit()` warns when `weights` is used with them.

What you can do with a weighted fit:

| | |
|---|---|
| Uses the weighted estimates and their covariance | `parameters`, `classes`, `attributes`, `latent`, `score()`, `person_fit()`, `component_membership()`, `discrimination()`, `wald()`, `item_model_tests()`, `dif_effect_sizes()`, `parameter_table()`, `fix_common_items()`, `propagate_bank_uncertainty()`, `screen_common_items()`, `score_distribution()`, `equate_observed_scores()` |
| Fits again with the same weights | `dif()`, `screen_common_items(data=...)`; `dif_screen()` takes `weights=` itself |
| Information criteria only, no tests | `compare_fits()`; the fits must have the same weights |
| `SpecificationError` | `m2()`, `item_fit()`, `item_pair_fit()`, `classification_accuracy()`, `reliability()`, `validate_q_matrix()`, `lagrange()`, `bootstrap()`, `profile_ci()`, `lr_test()`, and `test="lr"` of `item_model_tests()`, `dif()` and `dif_screen()` |

The functions in the last row count every person once, or their reference distribution does not hold
for a weighted likelihood. The Wald tests take their covariance from `se=`, so they too need
`se="sandwich"`.

`weights` needs `EM` and does not support covariates, multilevel or longitudinal models yet. Clusters and
strata of the sampling design are not taken into account; persons sampled within schools usually have
larger standard errors than those reported here. (`cluster=` is the argument of
[multilevel models](#multilevel-models), not of the standard errors.)

### Watching a fit

`fit(..., progress=True)` shows one status line on `stderr`, and `verbose=1` or `2` logs through the
`flexpydcm` logger. `track=True` records the iterations (also in `VB`), without the extrapolated points of SQUAREM:

```python
tracked = fit(spec, df, method=EM(track=True))
tracked.history.trace  # iter, loglik, max_change
tracked.history.parameters  # iter, item, param, estimate
```

### Reusing compiled programs

`fit()` compiles its programs with JAX the first time a process sees a model of a given size. For scripts that are run again and again (simulation studies), `fd.enable_compilation_cache()` (with `import flexpydcm as fd`), called before the first fit, keeps the compiled programs on disk for later processes. It is off unless you call it, because it changes JAX's configuration for the whole process. Estimates do not change. The default directory is `~/.cache/flexpydcm/jax` on Linux.

## 4. Reading the results

```python
res.parameters  # item, param, estimate, se
res.item_probabilities  # item, pattern, probability
res.classes  # pattern, proportion
res.attributes  # attribute, prevalence
res.loglik, res.aic, res.bic, res.n_params
res.vcov  # covariance matrix of the free parameters, in the order of res.free_parameters
```

Attribute mastery comes from `score()`, for the fitted persons or for new ones:

```python
res.score(df)  # "EAP": posterior mastery probability of each attribute
res.score(df, method="MAP")  # 0/1 pattern with the highest posterior probability
res.score(df, method="MLE")  # 0/1 pattern with the highest likelihood
```

### Total scores

`score_distribution()` gives the distribution of the total score that the model implies, for example to
compare it with the observed scores or to see how well the total score separates the classes:

```python
from flexpydcm import score_distribution

score_distribution(res)  # score, probability
score_distribution(res, items=["q1", "q2", "q3"])  # of these items only
score_distribution(res, by_class=True)  # pattern, score, probability: one per class
```

It is the distribution of complete answers. If persons took only some of the items, name these items.
A sequential item scores the steps completed, and a multiple-group model needs `group=`.

### Bootstrap

`bootstrap()` gives standard errors and percentile intervals of the item parameters, class
proportions and attribute prevalences without relying on the asymptotic approximation:

```python
import jax

boot = res.bootstrap(df, n_replicates=1000, key=jax.random.key(0))
boot.parameters  # item, param, estimate, se, boot_mean, boot_se, bias, lower, upper
boot.classes, boot.attributes  # the same columns, without se
boot.interval(0.9)  # intervals at another level
boot.n_converged  # replicates that converged; the others are left out
```

`method="nonparametric"` (the default) draws persons with replacement and `method="parametric"`
simulates responses from the fitted model.

### Plausible values

A point estimate hides how uncertain a classification is, so analyses that relate mastery to other
variables should not treat it as observed. Plausible values are draws of each person's attribute
pattern from its posterior distribution. Run the analysis on every set and combine the results by
Rubin's rules:

```python
pv = res.score(df, method="PV", n_draws=20, key=jax.random.key(0))
pv[1]  # the first set; columns A1, A2, A3
sets = [pv[m]["A1"] for m in range(1, 21)]
pooled = pool_plausible_values(
    [a.mean() for a in sets], [a.var() / len(a) for a in sets], names=["prevalence of A1"]
)
pooled.summary()
```

The `key` is required: the same key, data and model give the same draws. `"PV"` works wherever the
EAP does: single and multiple groups (`group=`), covariates (`covariates=`, each person's own
prior), mixtures (the pattern is drawn, not the component), sequential, multiple-choice and
polytomous-attribute models (levels are drawn), EM and variational Bayes. A longitudinal result
draws whole paths over the time points (`long.score(df_long, method="PV", key=key)`), so the changes
within a set are draws too. Multilevel results have no `score()` and so no plausible values.

The draws are conditional on the estimated parameters (the variational expectations for VB): they
carry the uncertainty about a person's pattern, not about the parameters. To relate the pattern to a
variable without bias, put that variable into the model as a covariate.

### Saving and loading

`to_json()` saves a fit as plain JSON (never `pickle`), and `from_json()` of the same class (`FitResult`, `VBFitResult`, `LongitudinalFitResult` and so on; `fit_mc_sdt` returns an `MCSDTResult`) loads it without fitting again: the tables are the same to the last bit, and `score()` and the diagnostics work as before (those that take the data need the same data again).

```python
text = res.to_json()  # or res.to_json("fit.json") to write a file
from_json = type(res).from_json(text)  # or FitResult.from_json("fit.json")
from_json.score(df)
```

The file has a schema version and is read strictly: an unknown or missing field, or a version this flexpydcm does not know, is an error. It holds the posterior class probabilities (and, if used, the sampling weights) of every fitted person, and for multilevel and MC-SDT models also the labels of the clusters or persons, so treat it as you treat the data. `EM(init=...)` and user-defined item models are not saved, and labels that are dates, categories or tuples cannot be saved.

## 5. Variational Bayes

`VB` is a deterministic coordinate ascent with conjugate priors, for `GDINA`, `DINA` and `DINO`
items, multiple-choice models and longitudinal models:

```python
from flexpydcm import BetaPrior

vb = fit(spec, df, method=VB(item_prior=BetaPrior(1, 1)))
vb.elbo  # lower bound of the log marginal likelihood, for model comparison
vb.parameters  # item, param, mean, sd
vb.item_probabilities  # item, pattern, probability, sd
```

`LLM` items get normal priors on the intercept and on the main effects, and normal posteriors on the
logit scale (Pólya-Gamma augmentation; Polson, Scott & Windle, 2013). The defaults are those of
[Gibbs sampling](#18-gibbs-sampling-experimental):

```python
from flexpydcm import LLM, NormalPrior

llm_vb = fit(
    Model.uniform(LLM(), q_matrix=q_matrix),
    df,
    method=VB(intercept_prior=NormalPrior(0, 2), effect_prior=NormalPrior(0, 2)),
)
llm_vb.parameters  # item, param, mean, sd on the logit scale
```

The saturated log-linear CDM, `GDINA(link="logit")`, keeps the Beta prior on the success probabilities
by default, which gives the fit of `GDINA()`: its updates are closed form without augmentation, but the
parameters on the logit scale have no posterior in closed form. `logit_prior="normal"` gives it the normal
priors instead, and `parameters` their posterior:

```python
lcdm = Model.uniform(GDINA(link="logit"), q_matrix=q_matrix)
fit(lcdm, df, method=VB(logit_prior="normal")).parameters
```

The standard deviations of `VB` are too small, because the approximation treats the item parameters
and the persons' classes as independent: with 24 items they are typically 0.7 to 0.85 of those of
[Gibbs sampling](#18-gibbs-sampling-experimental), and about 85% of the 95% intervals contain the true value. Use `EM` or Gibbs sampling for standard errors and intervals. With
normal priors all items of the model must have the logit link, with binary attributes and a single group. An
`LLM` in which every item requires one attribute only is the saturated model, and `logit_prior` applies to it.

## 6. Fit and classification accuracy

```python
res.m2(df)  # M2, RMSEA2 with its 90% interval, SRMSR, TLI, CFI
res.item_fit(df)  # per item: proportion-correct residual, largest |z| with other items
res.item_pair_fit(df)  # residual correlations and log odds ratios of item pairs
res.person_fit(df)  # per person: lz, and LR tests of spuriously high / low responding
res.reliability(df)  # per attribute: test-retest reliability, kappa and other agreement measures
res.classification_accuracy(df)  # accuracy and consistency of the classification
res.discrimination()  # GDI, P(1) - P(0) and CDI of the items, attributes and test
```

The likelihood ratio tests of `person_fit()` flag too many regular persons. A small `p_high` says little
about a person who masters all attributes, and a small `p_low` little about one who masters none: in
simulations with 24 items and no misfit, 48% to 99% of the persons who master all attributes had
`p_high < 0.05`, and 19% to 78% of those who master none had `p_low < 0.05`. For the persons in
between it was 3% to 7%. See
[Accuracy](accuracy.md#model-item-and-person-fit).

```python
res.person_fit(df, likelihood="conditional")  # the tests within the class of each person
```

`likelihood="conditional"` tests within the class the person is classified into, instead of summing over
the classes. It flags at most 5% of the regular persons in our simulations, but it treats the class as
known although it is estimated. To find aberrant persons, use the default: the variant misses most of
the strongly aberrant ones, because their responses move them to another class, which then explains the
responses. With 48 DINA items and 30% of the responses replaced by correct ones it flagged 65% of the
persons, and with 50% replaced only 35%; the default flagged 87% and 95%. A large p-value is therefore
no evidence of regular responding. The variant is flexpydcm's own and not compared with R: it is checked
against the default test of a model with one class, against a separate calculation, and by simulation.

## 7. Comparing models

`lr_test()` compares nested models fitted to the same data, and `item_model_tests()` tests item by
item whether G-DINA can be replaced by a reduced model:

```python
from flexpydcm import lr_test

dina = fit(Model.uniform(DINA(), q_matrix=q_matrix), df)
lr_test(dina, res)  # restricted model first

opg = fit(spec, df, se="opg")
opg.item_model_tests()  # Wald tests: item, model, x2, df, p, adj_p
opg.item_model_tests(df, test="lr", items=["q4"])  # likelihood ratio tests, refitting the item
```

Use item models without `monotone=True` here, both in the fit and in `models=`. The tests assume that
no order constraint is active; a constrained reduced model raises an error, and an item fitted with
`monotone=True` gives a warning, because its p-values can be too large. A likelihood ratio test of such an item is NaN when the
reduced model reverses the order and fits better.

`compare_fits()` puts any number of models in one table: the information criteria (AIC, BIC, CAIC,
SABIC) and the likelihood ratio test of each model against the one before it. Give nested models
from the most restricted to the least restricted. The test is left out (NaN) when a model does not
have more parameters than the one before it. As in `lr_test()`, nothing else about the nesting is
checked, so read the test only for models that are nested:

```python
from flexpydcm import ACDM, compare_fits

acdm = fit(Model.uniform(ACDM(), q_matrix=q_matrix), df)
compare_fits(dina, acdm, res, names=["DINA", "ACDM", "G-DINA"])
```

`wald()` tests your own hypotheses about the free parameters, linear or not:

```python
res.free_parameter_names()  # ["q1.intercept", "q1.A1", ..., "latent.log(001/111)", ...]
res.wald({"q1.intercept": 1, "q2.intercept": -1})  # equal intercepts: x2, df, p
res.wald(lambda p: p["q1.A1"] / p["q2.A2"], rhs=1)  # equal effects, by the delta method
```

`lagrange()` tests whether to release a constraint from the restricted fit alone, which is quick when
there are many candidates:

```python
dina.lagrange(df, release="item_model")  # G-DINA instead of DINA, item by item
fixed = fit(spec.fix(item="q1", intercept=0.2), df, se=None)
fixed.lagrange(df, release="fixed")  # released, x2, df, p, adj_p, expected_change
```

`profile_ci()` gives confidence intervals from the likelihood ratio. They stay inside the range of the
parameter, so use them instead of the standard errors for success probabilities or mastery proportions
near 0 or 1:

```python
dina.profile_ci(df, parameters=["q1.intercept", "mastery.A1"])  # estimate, lower, upper, ...
```

Every interval refits the model about ten times; without `parameters` it covers all item parameters
and mastery proportions.

## 8. The distribution of the attributes

By default every attribute pattern has a free proportion (`Saturated`), which takes $2^K - 1$
parameters. `with_latent()` selects a structural model with fewer:

```python
from flexpydcm import BayesNet, HigherOrder, Independent, LogLinear, Tetrachoric

higher_order = fit(spec.with_latent(HigherOrder(slopes="equal")), df)
higher_order.latent  # param, estimate, se (intercepts and slopes)
fit(spec.with_latent(Independent()), df)  # independent attributes
fit(spec.with_latent(LogLinear(max_order=2)), df)  # log-linear, up to two-way interactions
# dichotomised multivariate normal: thresholds and correlations (corr[A1,A2], ...)
fit(spec.with_latent(Tetrachoric()), df, se=None)  # its standard errors take long to compute
# Bayesian network (soft hierarchy): P(mastery | parents), rows A2|A1=0, A2|A1=1, ...
fit(spec.with_latent(BayesNet(edges=[("A1", "A2"), ("A2", "A3")])), df)
```

`Tetrachoric(structure="one_factor")` reports loadings on one factor instead of correlations.

### Attribute hierarchies

A hierarchy removes the patterns it forbids. It combines with any of the distributions above:

```python
# no A2 without A1, no A3 without A2
linear = spec.with_hierarchy([("A1", "A2"), ("A2", "A3")])
hierarchical_df = simulate(linear, 1000, seed=2).responses
fit(linear, hierarchical_df).classes
```

### Person covariates

The attribute distribution can depend on numeric covariates (latent class regression). The table of
covariates has one row per person, in the order of the responses:

```python
rng = np.random.default_rng(3)
df_person = pd.DataFrame({"grade": rng.normal(size=1000), "female": rng.integers(0, 2, 1000)})
regressed = spec.with_latent(Independent()).with_covariates(["grade", "female"])
reg = fit(regressed, df, covariates=df_person)
reg.latent  # param, covariate, estimate, se (a logistic regression per attribute)
reg.prior_class_probs(df_person)  # class proportions of every person
reg.score(df, covariates=df_person)  # the persons' own priors
```

With `HigherOrder` the ability is regressed on the covariates, $\theta_i \sim N(x_i^\top\gamma, 1)$.

## 9. The Q-matrix

### Validation

`validate_q_matrix()` suggests corrections of the Q-matrix from a G-DINA fit:

```python
check = res.validate_q_matrix(df)  # PVAF
check.q_matrix  # suggested Q-matrix
check.changed  # entries that differ: item, attribute, original, suggested
res.validate_q_matrix(df, method="stepwise_wald")
res.validate_q_matrix(df, method="hull").hull  # the Hull method and its table
```

`check_identifiability()` checks whether a Q-matrix can be identified (Gu & Xu, 2021):

```python
from flexpydcm import check_identifiability

check_identifiability(q_matrix, model="dina")  # strict, generic, conditions
```

Check this before you read the estimates. When the data cannot tell some classes apart, the EM still
converges, but the proportions of these classes, and the mastery probabilities that depend on them,
stay where the starting values put them. An example is a DINA model in which `A2` is measured only by
items that also require `A1`: persons without `A1` answer in the same way with and without `A2`.
`fit()` gives an `IdentificationWarning` and no standard errors for such parameters, but only when it
computes standard errors: not with `se=None`, nor with `VB`.

`refine_q_matrix()` corrects a provisional Q-matrix without a parametric model (Chiu, 2013). It
replaces the q-vector of the item with the largest residual sum of squares under the
[NPC](#15-nonparametric-classification) classification by the one that minimises it, item by item:

```python
from flexpydcm import refine_q_matrix

refined = refine_q_matrix(df, q_matrix=q_matrix)
refined.q_matrix  # refined Q-matrix
refined.modified  # changed entries: item, attribute, initial, refined
```

### Estimation from the responses

`estimate_q_matrix()` needs only the responses and the number of attributes. The order of the
attributes it returns is arbitrary; `align_q_matrix()` puts them in the order of a reference.

`FactorLoading` dichotomises the loadings of an exploratory factor analysis (Wang, Song & Ding,
2018). It is fast and deterministic, and gives a first guess:

```python
from flexpydcm import FactorLoading, align_q_matrix, estimate_q_matrix

est = estimate_q_matrix(df, n_attributes=3, method=FactorLoading())
est.loadings  # quartimin-rotated loadings (tetrachoric correlations, least squares)
aligned, order = align_q_matrix(est.q_matrix, q_matrix)
```

`StochasticVB` estimates the Q-matrix of the DINA model (Oka & Okada, 2023). The mini-batches and the
initial Q-matrices are random, so a seed is required; the same seed gives the same result. The
settings below are smaller than the defaults, to keep the example short:

```python
from flexpydcm import StochasticVB

est = estimate_q_matrix(
    df, n_attributes=3, method=StochasticVB(seed=0, n_runs=2, n_iter=100, n_discard=20)
)
est.mean_q  # average over the iterations, before rounding
```

`PenalizedEM` does not assume the DINA model (Chen, Liu, Xu & Ying, 2015). Every item gets the
saturated logit model over all attributes, and the Q-matrix is read from the coefficients that a
SCAD, lasso or truncated lasso penalty leaves non-zero. BIC chooses the penalty weight. The starting
values are random, so a seed is required:

```python
from flexpydcm import PenalizedEM

est = estimate_q_matrix(
    df,
    n_attributes=3,
    method=PenalizedEM(seed=0, penalty="scad", penalty_weights=(0.01, 0.03), n_starts=2),
)
est.coefficients  # intercept, A1, ..., A1:A2, ... of the refit without a penalty
est.path  # per penalty weight: non-zero coefficients, log-likelihood, BIC
```

These methods return one Q-matrix. The posterior distribution of the Q-matrix of a DINA or DINO model is
in [section 18](#18-gibbs-sampling-experimental) (experimental).

### Number of attributes

```python
from flexpydcm import compare_n_attributes, parallel_analysis

parallel_analysis(df, seed=0).n_attributes  # eigenvalues against permuted data
compare_n_attributes(df, candidates=range(2, 5)).table  # AIC of the fitted models
```

Read these suggestions with care: with the default G-DINA model `compare_n_attributes()` can favour
too many attributes (see [accuracy and validation](accuracy.md#q-matrix-and-number-of-attributes)).

## 10. Groups, mixtures and clusters

### Multiple groups and DIF

Every group has its own attribute distribution; the item parameters are shared unless freed:

```python
from flexpydcm import Saturated

group = np.repeat(["grade4", "grade5"], 500)  # group label of each person
grouped = spec.with_groups(grade4=Saturated(), grade5=Saturated())
mg = fit(grouped, df, group=group)  # a pandas Series needs the same index as df
mg.classes  # group, pattern, proportion
mg.score(df, group=group)
fit(grouped.free_across_groups(items=["q3", "q7"]), df, group=group)  # q3, q7 per group
fit(grouped, df, group=group, method=VB()).classes  # group, pattern, proportion, sd
mg.dif(df, group=group, items=["q1", "q4"])  # DIF tests: item, converged, x2, df, p, adj_p
mg.item_model_tests()  # reduced models, with the information of all groups
```

`item_model_tests()` tests an item that is free across groups once: the reduced model holds in every
group. To test a group by itself, fit the model to that group only.

`dif()` tests an item with all other items as anchors. If some of those have DIF too, items without
DIF are flagged as well. Name items known to be free of DIF with `anchors=`, or let `dif_screen()`
remove the flagged items from the anchors:

```python
from flexpydcm import dif_screen

screen = dif_screen(grouped, df, group=group, items=["q1", "q2", "q3"], scheme="add_sequential")
screen.table  # every item tested against the final anchors
screen.flagged_items, screen.anchor_items
screen.history  # the tests of every round
screen.fit  # the model with the flagged items free across groups
```

With `scheme="drop_sequential"` a flag is never removed, so an item flagged in the first round
because of the other items stays flagged; read its `adj_p` in `screen.table`.

In a large sample a small difference is significant too. `dif_effect_sizes()` gives the size of the
differences between the groups in score points, per item and for the whole test:

```python
from flexpydcm import dif_effect_sizes

freed = fit(grouped.free_across_groups(items=["q3", "q7"]), df, group=group)
dif_effect_sizes(freed)  # signed_, unsigned_ and maximum_difference; also takes `screen`
```

Items shared across groups have differences of 0. `flexpydcm.plotting.plot_dif_effects(freed)` draws
the signed and unsigned differences of the freed items ([Figures](#17-figures)).

### Forms with common items

With a correct model and the saturated distribution of the attributes, the item parameters of a DCM do
not depend on the population (de la Torre & Lee, 2010). Forms with common items therefore need no
transformation of a scale. Either estimate the forms together, with one group per form and missing
values for the items of the other form:

```python
import pandas as pd

form_a, form_b = df.iloc[:500, :8], df.iloc[500:, 4:]  # items 5 to 8 are in both forms
forms = pd.concat([form_a, form_b])  # NaN where a form lacks an item
form = np.repeat(["a", "b"], [500, 500])
both = spec.with_groups(a=Saturated(), b=Saturated())
fit(both, forms, group=form, se=None).classes  # the item parameters are shared
```

or fix the common items at the values of an earlier fit, the item bank, and estimate the new items and
the class proportions of the new population:

```python
from flexpydcm import fix_common_items, screen_common_items

spec_a = Model.uniform(GDINA(), q_matrix=q_matrix.loc[form_a.columns])
spec_b = Model.uniform(GDINA(), q_matrix=q_matrix.loc[form_b.columns])
bank = fit(spec_a, form_a)
linked_b = fit(fix_common_items(spec_b, bank), form_b)  # bank: also a saved parameter_table()
```

The standard errors of this fit take the values of the bank as known, so they are too small, above all
those of the class proportions. `propagate_bank_uncertainty()` adds the sampling error of the bank:

```python
from flexpydcm import propagate_bank_uncertainty

linked = propagate_bank_uncertainty(linked_b, bank, form_b)
linked.parameters  # se_fixed (bank taken as known) and the corrected se
linked.fit  # the same estimates with the corrected vcov, e.g. for wald()
```

`linked` is also the bank of the next form, with the items of both forms and their joint covariance:
fit `fix_common_items(spec_c, linked)` and pass `linked` as `bank` again, so that the errors add up
along the chain. The persons of the bank and of the new form must be different.

Check first whether common items have changed since the bank was made (item parameter drift), which the
standard errors do not show:

```python
alone = fit(spec_b, form_b)  # the new form by itself
screened = screen_common_items(alone, bank, data=form_b)
screened.table  # item, x2, df, p, adj_p, rmsd, maximum_difference, flagged
screened.fit  # form_b with the unflagged common items fixed at the bank's values
```

The Wald tests flag small changes in large samples; `statistic="rmsd"` flags by the size of the
difference instead. An item model that does not fit also makes the parameters differ between
populations. To test the common items within the joint model use `dif_screen(both, forms, group=form,
items=[...])` with the names of the common items.

### Linking the ability of higher-order models

The item parameters need no transformation, but the ability behind `HigherOrder` does: every fit gives
its population the mean 0 and the standard deviation 1. `link_abilities()` puts the ability $\theta$ of
one fit on the scale of another, $\theta^* = A\theta + B$. The attributes take the place of the common
items, so the forms need no items in common:

```python
from flexpydcm import link_abilities

# related attributes: simulated class proportions of two populations, 000, 001, ..., 111
probs_a = [0.27, 0.05, 0.07, 0.04, 0.12, 0.07, 0.12, 0.26]
probs_b = [0.15, 0.03, 0.06, 0.05, 0.09, 0.08, 0.13, 0.41]
ho_a = spec_a.with_latent(HigherOrder(slopes="equal"))
ho_b = spec_b.with_latent(HigherOrder(slopes="equal"))
ability_a = fit(ho_a, simulate(ho_a, 2000, class_probs=probs_a, seed=1).responses)
ability_b = fit(ho_b, simulate(ho_b, 2000, class_probs=probs_b, seed=2).responses)
link = link_abilities(ability_b, ability_a)
link.B, link.A  # mean and standard deviation of the ability in population b on the scale of a
link.p  # test that the attributes depend on the ability in the same way in both populations
link.attributes  # intercepts and slopes of b on the scale of a, their difference and its se
```

If the test rejects, look for the attribute with the largest `difference / se` and link by the others
with `attributes=[...]`. When the attributes are hardly related, their slopes are near 0 and there is no
scale: the constants are NaN, with a warning. `method="haebara"` and `method="stocking_lord"` compare
the curves $P(\alpha_k = 1 \mid \theta)$ instead of the parameters. Polytomous attributes are linked in the
same way, with one intercept per level; the attributes must have the same levels in both fits. For a multiple-group fit give the
same result twice, with `source_group=` and `target_group=`.

The constants depend on the few attributes alone, so they are imprecise in small samples: with three or
four attributes take a few thousand persons (see [accuracy and validation](accuracy.md)). The levels of the `GDM` are fixed numbers: it has no scale
to link.

`chain_ability_links()` follows the links of three or more forms or occasions, given in their order. The
last one gives the scale:

```python
from flexpydcm import chain_ability_links

probs_c = [0.08, 0.02, 0.04, 0.04, 0.07, 0.08, 0.13, 0.54]
ability_c = fit(ho_a, simulate(ho_a, 2000, class_probs=probs_c, seed=3).responses)
chain = chain_ability_links({"2025": ability_c, "2024": ability_b, "2023": ability_a})
chain.table  # form, A, A_se, B, B_se: the ability of every population on the scale of 2023
chain.links[0].p  # test of invariance between 2025 and 2024

growth = chain.table["B"][0] - chain.table["B"][1]  # from 2024 to 2025
contrast = np.array([0, 1, 0, -1, 0, 0])  # chain.vcov: A and B of 2025, A and B of 2024, ...
growth_se = np.sqrt(contrast @ chain.vcov @ contrast)
```

Only neighbouring forms need common attributes, so the forms can measure partly different ones. The
covariance includes that two neighbouring links use the same estimates of the form between them. The
errors of the links add up: if the first and the last form have enough attributes in common whose
parameters have not changed, link them directly.

### One ability scale for several groups

If the data of all populations are at hand, `with_common_ability()` estimates them on one scale in a
single fit. The attributes have the same intercepts and slopes in every group; the ability has the mean 0
and the standard deviation 1 in the reference group, and its own mean and standard deviation in the
others:

```python
x = pd.concat(
    [
        simulate(ho_a, 1000, class_probs=p, seed=s).responses
        for s, p in enumerate([probs_a, probs_b])
    ]
)
year = np.repeat(["2023", "2024"], 1000)
own = spec_a.with_groups(
    **{"2023": HigherOrder(slopes="equal"), "2024": HigherOrder(slopes="equal")}
)
common = own.with_common_ability(reference="2023")
growth = fit(common, x, group=year)
growth.ability  # group, mean, mean_se, sd, sd_se
growth.latent  # the shared intercepts and slopes

lr_test(growth, fit(own, x, group=year))  # do the attributes work in the same way in both groups?
```

With three or more groups this replaces a chain of links, and in small samples the slopes are more stable
than in separate fits. Use `link_abilities()` when only the earlier fits are available, when single
attributes have changed (`attributes=[...]`), or when the groups measure partly different attributes.
With `HigherOrder(slopes="fixed")` only the means differ between the groups.

### Equating total scores

`equate_observed_scores()` gives the total score on an old form that is equivalent to each score on a
new one. Under the model the forms need no common items for this, only the same attributes with the same
meaning (common items are a way to check that):

```python
from flexpydcm import equate_observed_scores

equate_observed_scores(alone, bank).table  # score, equated: in the population of the new form
equate_observed_scores(alone, bank, population="synthetic", synthetic_weight=0.5).table
```

One transformation for everybody does not give persons with the same attributes equivalent scores.
`method="local"` equates within every latent class (van der Linden, 2000, 2002; Xin & Zhang, 2015). The
class of a person is not known: use the transformation of the class with the highest posterior
probability, or the mean of all transformations over the posterior probabilities of the person:

```python
local = equate_observed_scores(alone, bank, method="local").table  # pattern, score, equated
total = form_b.sum(axis=1).astype(int)
pattern = alone.score(form_b, method="MAP").astype(str).agg("".join, axis=1)
persons = pd.DataFrame({"pattern": pattern, "score": total})
persons.merge(local, on=["pattern", "score"], how="left")  # by the estimated class

per_class = local.pivot(index="score", columns="pattern", values="equated")
posterior = pd.DataFrame(alone.posterior, columns=alone.classes["pattern"])[per_class.columns]
(posterior.to_numpy() * per_class.loc[total].to_numpy()).sum(axis=1)  # posterior mean
```

Compare the Q-matrices before you equate. Xin and Zhang (2015) ask that
they are equal, or that both contain the reachability matrix of the attribute hierarchy (without a
hierarchy an item for every single attribute) and are similar: in their study the forms have the same
number of items that require one, two and three attributes. Forms with very different Q-matrices, such
as tests for different grades, should not be equated, even with the same attributes and hierarchy.
`method="local"` warns if the Q-matrices differ and one of them does not contain the reachability
matrix. Whether they are similar is for you to judge.

There are no standard errors of the equated scores yet. Leave out persons with missing answers: their
total score is too low.

### Mixture models

The groups are not observed. Use several starts, because the likelihood can have several maxima:

```python
mix_spec = spec.with_mixture(2).free_across_groups(items=["q3", "q7"])  # q3, q7 per component
n_quick = EM(n_starts=4, seed=1, tol=1e-4)  # use more starts and the default tol in practice
mix = fit(mix_spec, df, method=n_quick, se=None)
mix.mixture_probs  # component, proportion (decreasing)
mix.component_membership(df)  # posterior probability of each component, per person
```

### Multilevel models

Persons are nested in clusters such as schools. Every cluster belongs to a latent cluster class with
its own attribute distribution:

```python
school = np.repeat(np.arange(50), 20)  # cluster of each person
ml = fit(spec.with_clusters(2), df, cluster=school, method=n_quick, se=None)
ml.cluster_classes  # cluster_class, proportion (decreasing)
ml.cluster_membership  # posterior probability of each cluster class, per cluster
ml.classes  # cluster_class, pattern, proportion
```

## 11. Polytomous responses

Responses `0, 1, ..., H` follow the sequential model (Ma & de la Torre, 2016). The Q-matrix has one
row per step, indexed by (item, step):

```python
steps = [(item, step) for item in q_matrix.index for step in (1, 2)]
q_steps = pd.DataFrame(
    np.repeat(q_matrix.to_numpy(), 2, axis=0),
    index=pd.MultiIndex.from_tuples(steps, names=["item", "step"]),
    columns=q_matrix.columns,
)
seq_spec = Model.sequential(GDINA(), q_matrix=q_steps)
df_poly = simulate(seq_spec, 1000, seed=4).responses  # values 0, 1, 2
seq = fit(seq_spec, df_poly, se="opg")
seq.parameters  # item, step, param, estimate, se
seq.category_probs  # P(X_j = h | class), index (item, category)
seq.item_model_tests()  # per step: item, step, model, x2, df, p, adj_p
seq.validate_q_matrix(df_poly, method="stepwise_wald").q_matrix  # one row per (item, step)
seq.item_fit(df_poly)  # per item and step: proportion with a score of at least `step`, worst pair
seq.item_pair_fit(df_poly)  # correlation of the scores, log odds ratio at step_1 and step_2
seq.person_fit(df_poly)  # lz
```

The steps of an item may require different attributes, and items may have different numbers of steps.
Item and pair fit extend the statistics for binary responses to polytomous scores in flexpydcm's own
way. The tests are conservative: a true model is rejected less often than the nominal level
(see [Accuracy](accuracy.md#model-item-and-person-fit)).

## 12. Multiple-choice responses

The responses are option codes, and the Q-matrix has one row per option, indexed by (item, option).

### MC-DINA

In the MC-DINA model (de la Torre, 2009) distractors can be coded to attributes too. Uncoded
distractors have a row of zeros, and the key's q-vector contains those of the other options:

```python
options = {}
for item, q in q_matrix.iterrows():  # option 1 is the key, 2 a coded distractor, 3 uncoded
    partial = q.to_numpy() * (np.cumsum(q) == 1) if q.sum() > 1 else 0 * q.to_numpy()
    options |= {(item, 1): q.to_numpy(), (item, 2): partial, (item, 3): 0 * q.to_numpy()}
q_mc = pd.DataFrame(options, index=q_matrix.columns).T
q_mc.index.names = ["item", "option"]

mc_spec = Model.mc_dina(q_matrix=q_mc)
df_mc = simulate(mc_spec, 1000, seed=5).responses  # values 1, 2, 3
mc = fit(mc_spec, df_mc)
mc.parameters  # item, group (options coded for the group), option, estimate, se
mc.category_probs  # P(X_j = option | class)
fit(mc_spec, df_mc, method=VB()).parameters  # Dirichlet priors: item, group, option, mean, sd
```

The classification of the persons is evaluated as for binary responses, also for the MC-rDINA model
below:

```python
mc.classification_accuracy(df_mc)  # accuracy and consistency of the classification
mc.reliability(df_mc)  # per attribute: test-retest reliability and agreement measures
```

Both are somewhat too high in small samples, as for binary responses: with 500 simulated persons the
estimated accuracy of the patterns was 0.79 and the actual one 0.75. The tests of model and item fit
and the other diagnostics of [section 6](#6-fit-and-classification-accuracy) are not available for
multiple-choice models.

### MC-rDINA

The MC-rDINA model (DeCarlo, 2025) puts the item parameters on the logit scale: every distractor has
a utility relative to the key, `b + d * eta`, where `eta` is 1 for the persons who master the key's
attributes and 0 for the others. flexpydcm writes it by
stick-breaking on the differences of the utilities of consecutive options, which gives normal
posteriors under Pólya-Gamma augmentation (`fit()` takes `VB` only; for draws from the posterior see
[section 18](#18-gibbs-sampling-experimental)). This is DeCarlo's softmax model in other
coordinates only when the distractors are not coded to attributes, so only such items are allowed:

```python
from flexpydcm import NormalPrior

q_key = q_mc.copy()
q_key.loc[q_key.index.get_level_values("option") != 1] = 0  # only the keys are coded
rdina_spec = Model.mc_rdina(q_matrix=q_key)
rdina = fit(rdina_spec, df_mc, method=VB(discrimination_prior=NormalPrior(0, 2)))
rdina.parameters  # item, param (intercept, discrimination), option, mean, sd
rdina.monotonicity  # do masters choose the key more often? (not enforced)

# one d for all distractors of an item; per item: {"q1": "equal"}
Model.mc_rdina(q_matrix=q_key, distractor_discrimination="equal")
```

### Signal detection (MC-SDT)

The multiple-choice signal detection model (DeCarlo, 2021) has no attributes: a person knows the
answer to an item or not, with a probability `lambda` of their own, and knowing it raises the key's
utility by `d`:

```python
from flexpydcm import fit_mc_sdt

sdt = fit_mc_sdt(df_mc, keys=dict.fromkeys(df_mc.columns, 1))
sdt.parameters  # item, param (intercept, discrimination), option, mean, sd
sdt.abilities  # posterior of lambda per person: mean, sd, a, b
sdt.knowledge  # q(knows the answer) per person and item
sdt.option_probs  # P(option | does not know, knows)
```

The estimates of `d` are biased upwards, above all with few items; see
[features](features.md#mc-sdt-model) for the size of the bias.
[Gibbs sampling](#18-gibbs-sampling-experimental) avoids the approximation behind it.

## 13. Longitudinal data

In the hidden Markov DCM the attribute patterns follow a first-order Markov chain over the time
points (with two time points, the transition DCM). The data have one column per item and time point,
named `f"{item}_{time}"`:

```python
long_spec = Model.uniform(DINA(), q_matrix=q_matrix).longitudinal(times=["pre", "post"])
df_long = simulate(long_spec, 1000, seed=6).responses  # q1_pre, ..., q1_post, ...
long = fit(long_spec, df_long)
long.transitions  # from_time, to_time, from, to, probability
long.attribute_transitions  # P(attribute at t + 1 | attribute at t)
long.attributes  # time, attribute, prevalence
long.score(df_long)  # mastery per person; columns (time, attribute)
fit(long_spec, df_long, method=VB()).transitions  # Dirichlet priors on the transition rows
```

The item parameters are the same at every time point; `invariant=False` estimates them per time
point. The transitions can be restricted (EM and Gibbs sampling):

```python
dina_spec = Model.uniform(DINA(), q_matrix=q_matrix)
dina_spec.longitudinal(times=3, no_forgetting=["A1"])  # A1 is never lost once mastered
dina_spec.longitudinal(times=3, homogeneous=True)  # the same transitions between all time points
independent = dina_spec.longitudinal(times=["pre", "post"], transitions="independent")
fit(independent, df_long).attribute_transition_params  # learn and forget probabilities, se
```

## 14. Polytomous attributes

Attributes can have levels `0, ..., M_k - 1`. A Q-matrix entry is then the level that the item
requires:

```python
from flexpydcm import FAM, GDM, SPCDM

levels = [[1, 0], [2, 0], [0, 1], [0, 2], [2, 1], [1, 2]]
q_levels = pd.DataFrame(levels * 3, index=[f"p{j}" for j in range(1, 19)], columns=["A1", "A2"])
level_spec = Model.uniform(GDINA(), q_matrix=q_levels, attribute_levels=3)
df_levels = simulate(level_spec, 2000, guessing=0.15, slip=0.1, seed=7).responses
level_res = fit(level_spec, df_levels)
level_res.attributes  # attribute, level, proportion
level_res.score(df_levels)  # P(level) per person; columns (attribute, level)
level_res.score(df_levels, method="MAP")  # levels
```

| Item model | Use of the levels |
|---|---|
| `GDINA`, `DINA`, ... | Indicators "level >= required level" (pG-DINA; Chen & de la Torre, 2013) |
| `SPCDM` | An effect for every level and every combination of levels of the required attributes (de la Torre, Qiu & Santos, 2025) |
| `FAM` | The main effects of `SPCDM` only; `required_level="maximum"` or `"minimum"` uses the required level as a bound |
| `GDM` | The levels themselves on the logit scale (von Davier, 2008) |

```python
Model.uniform(SPCDM(), q_matrix=q_levels, attribute_levels=3)
Model.uniform(FAM(required_level="maximum"), q_matrix=q_levels, attribute_levels=3)
gdm_spec = Model.uniform(GDM(), q_matrix=(q_levels > 0).astype(int), attribute_levels=3)
# several local maxima are common: try more starts (for example 20)
fit(gdm_spec, df_levels, method=EM(n_starts=4, seed=1), se=None).starts
```

A hierarchy among polytomous attributes relates levels. `"A1>=2"` names a level, and a name alone
means level 1 or higher:

```python
# no level of A2 without level 2 of A1
advanced_first = level_spec.with_hierarchy([("A1>=2", "A2")])
hierarchy_levels_df = simulate(advanced_first, 1000, seed=8).responses
fit(advanced_first, hierarchy_levels_df).classes  # 01, 02, 11 and 12 have proportion 0

# the level of A2 never exceeds the level of A1
level_spec.with_hierarchy([("A1", "A2"), ("A1>=2", "A2>=2")])
```

Multiple groups and monotone items work as for binary attributes. The success probability of a
monotone item never decreases when a level rises:

```python
from flexpydcm import Saturated

form = np.repeat(["a", "b"], len(df_levels) // 2)  # one label per person
two_groups = level_spec.with_groups(a=Saturated(), b=Saturated())
fit(two_groups, df_levels, group=form).attributes  # group, attribute, level, proportion

monotone_spec = Model.uniform(SPCDM(monotone=True), q_matrix=q_levels, attribute_levels=3)
fit(monotone_spec, df_levels).item_probabilities
```

Item fit and the DIF tests are called as for binary attributes:

```python
level_res.item_fit(df_levels)
fit(two_groups, df_levels, group=form).dif(df_levels, group=form, items=["p5"])
```

`item_model_tests()` tests whether a simpler model can replace the model of an item. For `SPCDM`
items the default candidates are the pG-DINA (`GDINA`: only reaching the required level matters)
and the fA-M (`FAM`: no interactions), and other special cases can be named:

```python
level_res.item_model_tests()  # DINA, DINO, ACDM, LLM and RRUM of the required levels

sp_spec = Model.uniform(SPCDM(), q_matrix=q_levels, attribute_levels=3)
sp_res = fit(sp_spec, df_levels, se="opg")
sp_res.item_model_tests()  # GDINA, FAM, FAM(link='logit'), FAM(link='log')
sp_res.item_model_tests(items=["p5"], models=[GDINA(), DINA(), GDM()])
```

## 15. Nonparametric classification

`classify()` estimates no item parameters and no distribution of the attribute patterns, so it suits
samples too small for EM. Every person is assigned to the pattern whose ideal responses are closest
to the person's responses. Ties are broken at random, reproducibly for a seed.

- `NPC` uses the ideal responses of the DINA (`gate="and"`) or DINO (`gate="or"`) model and the
  Hamming distance (Chiu & Douglas, 2013).
- `GNPC` estimates the ideal responses of partial mastery from the data, alternately with the
  classification, and so suits any model of the G-DINA family (Chiu, Sun & Bian, 2018).
- `MCNPC` classifies multiple-choice responses whose distractors are coded to attributes (Wang, Chiu
  & Köhn, 2023). The coded distractors need not be nested in the key.

```python
from flexpydcm import GNPC, MCNPC, NPC, classify

small = df.head(50)
npc = classify(small, q_matrix=q_matrix, method=NPC(distance="weighted_hamming"))
npc.patterns  # persons x attributes (0/1)
npc.distances  # distance of every person to every pattern
npc.n_tied  # patterns at the smallest distance (above 1: drawn at random)

gnpc = classify(small, q_matrix=q_matrix, method=GNPC(), seed=0)
gnpc.ideal_responses  # estimated ideal responses: patterns x items
gnpc.history  # iteration, changed (proportion of persons), total_distance

mcnpc = classify(df_mc.head(50), q_matrix=q_mc, method=MCNPC(keys={"q1": 1}))
mcnpc.ideal_responses  # ideal option: patterns x items (NaN: any non-coded option)
```

## 16. Errors and warnings

All errors derive from `flexpydcm.errors.FlexpydcmError` and all warnings from
`flexpydcm.errors.FlexpydcmWarning`.

| Class | Meaning |
|---|---|
| `SpecificationError` | The model, the data and the method do not fit together. Raised before estimation starts |
| `UnsupportedResultError` | This kind of result does not have the method or attribute. The message gives the reason and, where there is one, the alternative |
| `PrecisionError` | `jax_enable_x64` is off |
| `ConvergenceWarning` | `max_iter` was reached. Raise it, or check whether the model is identified |
| `IdentificationWarning` | Some standard errors cannot be computed, or structural parameters diverge |

`UnsupportedResultError` is raised when a method or attribute of `FitResult` is used on the result of
another method or model: `VBFitResult`, `UtilityVBFitResult`, `LogitVBFitResult`, and the longitudinal and multilevel
results. For example, `m2()` needs maximum likelihood estimates, so a `VB` fit does not have it. The
error is also a `SpecificationError` and an `AttributeError`, so `hasattr(result, "m2")` is `False`.

## 17. Figures

`flexpydcm.plotting` draws the tables of a result with matplotlib, an optional dependency:
`pip install "flexpydcm[plot]"`. Every function draws into one matplotlib `Axes` (the one given as
`ax`, or a new figure) and returns it. The [API reference](reference.md#plotting) lists the figures.

```python
import jax

jax.config.update("jax_enable_x64", True)

from flexpydcm import EM, GDINA, Model, datasets, fit, plotting

ecpe = datasets.load_ecpe()
model = Model.uniform(GDINA(), q_matrix=ecpe.q_matrix)
result = fit(model, ecpe.responses, method=EM(track=True))

plotting.plot_item_probabilities(result, "E1")
plotting.plot_attributes(result)
plotting.plot_profile(result, ecpe.responses, persons=[0, 1])
plotting.plot_item_pair_fit(result, ecpe.responses)
plotting.plot_q_validation(result.validate_q_matrix(ecpe.responses), "E1")
plotting.plot_history(result)
```

## 18. Gibbs sampling (experimental)

`flexpydcm.experimental` holds estimators whose interface may still change; calling one emits an
`ExperimentalWarning`. `fit_gibbs()` draws from the posterior of a DINA or DINO model
(Culpepper, 2015) with `guessing < 1 - slip`, or of a G-DINA model (see below). Unlike variational Bayes it does not approximate the
posterior, so its standard deviations are not too small. It needs a random `key`; the same key gives
the same draws.

```python
import warnings

from flexpydcm.experimental import ExperimentalWarning, GibbsPriors, fit_gibbs

warnings.simplefilter("ignore", ExperimentalWarning)
gibbs = fit_gibbs(
    Model.uniform(DINA(), q_matrix=q_matrix),
    simulate(Model.uniform(DINA(), q_matrix=q_matrix), 1000, seed=1).responses,
    key=jax.random.key(0),
    n_warmup=500,
    n_draws=500,
    priors=GibbsPriors(slip=BetaPrior(1, 1)),
)
gibbs.summary()  # mean, sd, 95% interval, R-hat and effective sample sizes per parameter
gibbs.draws["slip"]  # chains x draws x items
gibbs.profiles()  # posterior mastery probabilities of the persons
```

Check `rhat` (close to 1; a `ConvergenceWarning` above 1.05) and the effective sample sizes before
using the results. `gibbs.to_inference_data()` converts the draws for ArviZ, which the extra
`flexpydcm[arviz]` installs.

A G-DINA item with the identity link has one success probability per pattern of its required attributes, each with the
Beta prior `GibbsPriors(success=...)`. With `monotone=True` every draw satisfies the constraint
that mastering more attributes never lowers the success probability (Yamaguchi & Templin, 2022).
Prefer it to the default `monotone=False`: without the constraint a chain may exchange the meaning
of the classes.

```python
gdina = Model.uniform(GDINA(monotone=True), q_matrix=q_matrix)
gibbs = fit_gibbs(
    gdina,
    simulate(gdina, 1000, seed=1).responses,
    key=jax.random.key(0),
    n_warmup=500,
    n_draws=500,
)
gibbs.summary().loc["success_probs"]  # one row per item and pattern, e.g. q4[10]
gibbs.draws["success_probs"]  # chains x draws x items x patterns, NaN where an item has fewer
```

Items on the logit scale, `LLM` and `GDINA(link="logit")` (the log-linear CDM), have normal priors on
their intercept and effects and are drawn by Pólya-Gamma augmentation (Balamuta & Culpepper, 2022).
They cannot be mixed with the item models above. The draws also hold the coefficients. The
chains need more draws than those of the other models for the same effective sample size.

The Pólya-Gamma variables of these items, of the MC-rDINA model and of the MC-SDT model below are drawn
in one of two ways. The default, `polya_gamma="approximate"`, draws their sum over the persons of a class
at once: the time hardly depends on the number of persons, and the approximation is far below the
Monte Carlo error (see [accuracy](accuracy.md)). `polya_gamma="exact"` draws one variable per response
without approximation, in a time proportional to the number of persons: with 1000 persons and 15
items it took about ten times as long. The two give different draws for the same `key`.

```python
from flexpydcm import LLM, NormalPrior

llm = Model.uniform(LLM(), q_matrix=q_matrix)
gibbs = fit_gibbs(
    llm,
    simulate(llm, 300, seed=1).responses,
    key=jax.random.key(0),
    n_chains=2,
    n_warmup=200,
    n_draws=800,
    priors=GibbsPriors(intercept=NormalPrior(-1, 2), effects=NormalPrior(1, 2)),
)
gibbs.summary().loc["item_params"]  # one row per coefficient, e.g. q4[intercept] and q4[A1]
```

If the meaning of a class changes along a chain, `rhat` is large. A prior on the effects with a
positive mean, as here, makes that less likely; `LLM(monotone=True)` and
`GDINA(link="logit", monotone=True)` do not allow the success probability to fall when an attribute is
added, for the `LLM` by keeping every effect at 0 or above. `EM` does not fit `LLM(monotone=True)`.

An MC-DINA model ([section 12](#12-multiple-choice-responses)) has option probabilities in every
group of an item, each with the Dirichlet prior `GibbsPriors(options=...)`:

```python
gibbs = fit_gibbs(mc_spec, df_mc, key=jax.random.key(0), n_warmup=500, n_draws=500)
gibbs.summary().loc["option_probs"]  # q4[2]:1 is option 1 in the group coded to option 2
gibbs.draws["option_probs"]  # chains x draws x items x groups x options
```

The chains start where every group prefers the options coded to it, but nothing enforces that. When the
options do not separate the groups, other labels of the classes may fit as well. With more than a few
persons the chains then stay near the labels they start with, and `rhat` need not show it. With
`relabel=True` every sweep also redraws the labels, so that the chains visit each labelling in proportion
to its posterior probability:

```python
relabelled = fit_gibbs(
    mc_spec, df_mc, key=jax.random.key(0), n_warmup=500, n_draws=500, relabel=True
)
relabelled.summary().loc["option_probs"]  # as without relabel=True if the data determine the labels
```

If the two summaries agree, the data determine the labels. If they do not, the posterior means over all
labels mix classes with different meanings; the run without `relabel=True` then describes only the
labels near its start, and the choice of these labels rests on the coding of the options and not on the
data. When every item codes a single attribute, exchanging mastery and non-mastery always fits equally
well. `relabel=True` also works for `GDINA()` items without the monotonicity constraint, but not for
longitudinal models, and needs at most 4 attributes.

An MC-rDINA model ([section 12](#12-multiple-choice-responses)) has normal priors on the utilities of
the distractors, `GibbsPriors(intercept=...)` for `b` and `GibbsPriors(effects=...)` for `d`. The draws
hold the utilities and the option probabilities that follow from them:

```python
gibbs = fit_gibbs(rdina_spec, df_mc, key=jax.random.key(0), n_chains=2, n_warmup=300, n_draws=500)
gibbs.summary().loc["item_params"]  # e.g. q1[intercept:2] and q1[discrimination:2]
key_probs = gibbs.draws["option_probs"][..., 0]  # the key is the first option of rdina_spec.options
(key_probs[..., 1] > key_probs[..., 0]).mean(axis=(0, 1))  # P(masters choose the key more often)
```

The means agree with `VB` here, but the standard deviations are larger (0.13 instead of 0.09 for the
first intercept), as `VB` ignores the uncertainty of the persons' classes. Nothing enforces that masters
prefer the key: the chains start there, and with few persons they may move to other labels of the
classes. `relabel=True` does not work for this model; compare the chains.

The priors are on the utilities, and `order` decides how these give the probabilities. The same priors
with another `order` are therefore another prior of the probabilities, which matters more the fewer
persons there are.

The MC-SDT model ([section 12](#12-multiple-choice-responses)) has its own function, as it has no
attributes. The arguments are those of `fit_mc_sdt()` and the priors separate arguments:

```python
from flexpydcm.errors import ConvergenceWarning
from flexpydcm.experimental import fit_mc_sdt_gibbs

with warnings.catch_warnings():
    # too short to converge: shows the output only
    warnings.simplefilter("ignore", ConvergenceWarning)
    gibbs = fit_mc_sdt_gibbs(
        df_mc.head(200),
        keys=dict.fromkeys(df_mc.columns, 1),
        key=jax.random.key(0),
        n_chains=2,
        n_warmup=100,
        n_draws=200,
        ability_prior=BetaPrior(2, 2),
    )
gibbs.summary().loc["item_params"]  # e.g. q1[intercept:2] and q1[discrimination]
gibbs.abilities  # posterior mean and sd of lambda per person
gibbs.knowledge  # P(knows the answer) per person and item
```

The chains mix slowly, as the knowledge states and `d` are drawn in turn: start with the default of
1000 warm-up sweeps and 1000 draws and check `rhat`. With 1500 persons and 30 items the default took
about a minute on 6 cores, and about 20 with `polya_gamma="exact"`. `d` depends on the prior of `lambda` even with many persons, so repeat
the analysis with another `ability_prior` (see [features](features.md#mc-sdt-model)). Every `d` is
constrained to be positive. With `monotone=False` an item with a wrong key can show a negative `d`.

When the Q-matrix is not known, `estimate_q_matrix_gibbs()` draws it together with the parameters of a
DINA or DINO model (Chen, Culpepper, Chen & Douglas, 2018). It needs only the responses and the number of
attributes:

```python
from flexpydcm.experimental import estimate_q_matrix_gibbs

gibbs = estimate_q_matrix_gibbs(
    df, n_attributes=3, key=jax.random.key(0), n_chains=2, n_warmup=300, n_draws=300
)
gibbs.q_matrix  # posterior mode
gibbs.q_matrix_prob  # its posterior probability
gibbs.q_probs  # P(the item requires the attribute)
aligned, order = align_q_matrix(gibbs.q_matrix, q_matrix)
```

Compare the chains: `rhat` of `n_required` and `loglik` in `gibbs.summary()` is large when they have
settled at different Q-matrices. In our simulations up to 10% of the chains stayed at a wrong one, with a
much lower `loglik` than the others ([accuracy](accuracy.md)), so use at least the default of 4 chains.
The results pool all chains; if one has stayed behind, repeat the analysis with another `key`. A small `q_matrix_prob` means that many Q-matrices fit about equally
well; then read `q_probs`. Only identifiable Q-matrices are considered, so every attribute has an item
that measures nothing else (see [features](features.md#estimation-gibbs-sampling)). If your items cannot
meet this, the result is wrong however large the sample.

If the items may follow other models than DINA or DINO, `estimate_general_q_matrix_gibbs()` draws the
Q-matrix of a general model (Chen, Culpepper & Liang, 2020): a G-DINA model with a probit link in which
every main effect and interaction can be zero:

```python
from flexpydcm.experimental import estimate_general_q_matrix_gibbs

items = q_matrix.index[q_matrix["A3"] == 0]  # 8 items on 2 attributes, to save time
gibbs = estimate_general_q_matrix_gibbs(
    df[items], n_attributes=2, key=jax.random.key(0), n_chains=2, n_warmup=1000, n_draws=2000
)
gibbs.q_matrix  # posterior mode
gibbs.effect_probs  # P(the effect is not zero), with columns A1, A2 and A1:A2
gibbs.threshold_q_matrix()  # attributes with large effects only
```

The chains mix slowly. With 3 attributes the largest `rhat` is often between 1.05 and 1.2 with the
default of 4 chains, 2000 warm-up sweeps and 2000 draws, and with 4 attributes nearly always above 1.05.
Then use `n_warmup=5000, n_draws=10000`; in our simulations this brought it to about 1.06 with 4
attributes, and the Q-matrix was right about as often. An `rhat` far above that means that a chain has stayed
at a wrong Q-matrix, with a much lower `loglik` (in 19 of 50 data sets with 4 attributes and 2000
persons, see [accuracy](accuracy.md)), or that `n_attributes` is wrong: compare the chains, and
repeat the analysis with another `key`. An attribute counts as required in `q_matrix` even when its
effect is tiny, and `threshold_q_matrix()` leaves out small effects, the rule of the paper; with 3
attributes it was right more often. The model needs at least `2 * n_attributes + 1` items, two of
which measure only the attribute, for every attribute.

A longitudinal model ([section 13](#13-longitudinal-data)) with binary items works in the same way. Every
row of the transition matrices has the Dirichlet prior `GibbsPriors(transitions=...)`, and a sweep draws
the whole path of a person at once:

```python
gibbs = fit_gibbs(long_spec, df_long, key=jax.random.key(0), n_warmup=300, n_draws=500)
gibbs.summary().loc["transition_probs"]  # one row per move, e.g. pre->post: 000->100
gibbs.draws["attribute_probs"]  # chains x draws x time points x attributes
gibbs.profiles()  # mastery per person; columns (time, attribute)
```

When few persons are in a class, the data say little about the moves from it, and the posterior of that
row stays close to the prior. Restricting the transitions helps then. All restrictions of
`Model.longitudinal` work, in any combination: with `no_forgetting` the prior of a row covers only the
classes that can be reached, and `homogeneous=True` pools the moves of all time points. With
`transitions="independent"` the learning and forgetting probabilities of every attribute have the Beta
priors `GibbsPriors(learning=..., forgetting=...)`:

```python
gibbs = fit_gibbs(independent, df_long, key=jax.random.key(0), n_warmup=300, n_draws=500)
gibbs.summary().loc[["learning_probs", "forgetting_probs"]]  # e.g. pre->post: A1
```

The higher-order model ([section 8](#8-the-distribution-of-the-attributes)) works too, for binary and
MC-DINA items. The intercept and slope of every attribute have the normal priors
`GibbsPriors(attribute_intercepts=..., attribute_slopes=...)`; the slopes are positive:

```python
higher = Model.uniform(DINA(), q_matrix=q_matrix).with_latent(HigherOrder(slopes="equal"))
class_probs = [0.3, 0.1, 0.05, 0.05, 0.1, 0.05, 0.05, 0.3]  # the attributes go together
data = simulate(higher, 1000, class_probs=class_probs, seed=1).responses
gibbs = fit_gibbs(higher, data, key=jax.random.key(0), n_warmup=500, n_draws=1000)
gibbs.summary().loc[["attribute_intercepts", "attribute_slopes"]]  # the common slope is named *
```

The prior matters more for free slopes (`slopes="free"`) than for a common one, above all with few
attributes. In this example a prior standard deviation of 1, 2 and 5 gives a common slope of 2.8, 2.9
and 2.9, but a free slope of `A2` of 3.1, 3.7 and 4.6: repeat the analysis with another prior before
reading the slopes. An attribute hierarchy cannot be combined with this model.

Two methods check a result. `label_switching()` looks for classes that exchange their meaning along a
chain or between the chains, which can happen without a monotonicity constraint.
`posterior_predictive_check()` compares the statistics of `item_fit()` and `item_pair_fit()` with those
of data sets drawn from the posterior. Neither supports multiple-choice models yet:

```python
dina = Model.uniform(DINA(), q_matrix=q_matrix)
data = simulate(dina, 1000, seed=1).responses
gibbs = fit_gibbs(dina, data, key=jax.random.key(0), n_warmup=500, n_draws=500)

switching = gibbs.label_switching()
switching.within, switching.between  # both False here
switching.chains  # per chain: its labels, number of switches, share of switched draws

check = gibbs.posterior_predictive_check(data, key=jax.random.key(1), n_replicates=200)
check.overall  # one p-value each for the correlations and the log odds ratios of all pairs
check.items  # proportion correct and the worst pair of every item
check.pairs  # correlation and log odds ratio of every pair
```

A posterior predictive p-value is near 0.5 under a well fitting model. For `overall` and the `max_z`
columns a value near 0 means misfit; for a proportion, a correlation or a log odds ratio, a value near
0 or 1. The data are used twice, so the p-values are conservative: an inconspicuous one is weak
evidence of fit. `label_switching()` does not question labels that all chains share, so also check that
the success probabilities rise with the attributes.

For a longitudinal model `label_switching()` matches the labels of all time points together. With
`invariant=False` the classes of every time point can exchange their roles separately, so `chains` has a
row per chain and time point. `posterior_predictive_check()` takes the items of all time points and all
their pairs. With invariant item parameters a proportion correct with a value near 0 or 1 points to an
item whose difficulty changes over time. When the pairs of items at different time points are more
associated than predicted (values near 0), the classes are more stable than in the model. The prior can
be the reason: with many classes and few persons per class the default uniform prior of the transitions
expects moves from every class to every other. A smaller concentration,
`GibbsPriors(transitions=DirichletPrior(0.1))`, or restricted transitions help.

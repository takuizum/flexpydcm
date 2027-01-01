# API reference

English | [日本語](https://takuizum.github.io/flexpydcm/ja/reference/)

The public API of flexpydcm: everything that `from flexpydcm import ...` offers, and the
[experimental](#experimental) estimators. The
[user guide](guide.md) shows how the pieces fit together. The docstrings add the formulas and the
sources (`help(flexpydcm.fit)` and so on).

Most arguments are keyword-only (after `*`). Wherever a function takes `data`, it is a DataFrame of
responses (persons x items, NaN for missing) or an array with the column names in `item_names`.

A polars DataFrame may be given wherever a DataFrame is expected (see the [user guide](guide.md#polars-dataframes)).

- Model: [`Model`](#model), [item models](#item-models), [attribute distributions](#attribute-distributions)
- Fitting: [`fit`](#fit), [`EM`](#em), [`VB`](#vb), [priors](#priors), [`fit_mc_sdt`](#fit_mc_sdt)
- Results: [`FitResult`](#fitresult), [`VBFitResult`](#vbfitresult), [other results](#results-of-other-models), [`lr_test`](#lr_test), [`compare_fits`](#compare_fits)
- Q-matrix: [`check_identifiability`](#check_identifiability), [`estimate_q_matrix`](#estimate_q_matrix), [`refine_q_matrix`](#refine_q_matrix), [number of attributes](#number-of-attributes)
- [Nonparametric classification](#nonparametric-classification), [simulation and data sets](#simulation-and-data-sets), [errors and warnings](#errors-and-warnings)
- [Experimental](#experimental): `fit_gibbs`, `fit_mc_sdt_gibbs`, `estimate_q_matrix_gibbs`, `estimate_general_q_matrix_gibbs`

## Model

### `Model`

Immutable specification of a model. Build it with one of the constructors below; the `with_...` methods, `fix` and the like return a new model.

#### `Model.uniform`

```text
Model.uniform(item_model, *, q_matrix, items=None, attribute_names=None,
    attribute_levels=None)
```

The same item model for every item.

| Argument | Description |
|---|---|
| `item_model` | For example `GDINA()`. |
| `q_matrix` | Q-matrix, items x attributes, 0/1. The index and columns of a DataFrame name the items and attributes. With polytomous attributes, the level each item requires. |
| `items` | Item names; default: the index of `q_matrix`, or `item1, item2, ...`. |
| `attribute_names` | Attribute names; default: the columns, or `A1, A2, ...`. |
| `attribute_levels` | Number of levels of the attributes, one for all or one per attribute. Default: 2. |

#### `Model.from_items`

```text
Model.from_items(items, *, q_matrix, attribute_names=None, attribute_levels=None)
```

One model per item.

| Argument | Description |
|---|---|
| `items` | Mapping of item names to item models. |
| `q_matrix` | Q-matrix, items x attributes, 0/1. The index and columns of a DataFrame name the items and attributes. With polytomous attributes, the level each item requires. |
| `attribute_names` | Attribute names; default: the columns, or `A1, A2, ...`. |
| `attribute_levels` | Number of levels of the attributes, one for all or one per attribute. Default: 2. |

#### `Model.sequential`

```text
Model.sequential(item_model, *, q_matrix, attribute_names=None)
```

Sequential model for responses `0, 1, ..., H` (Ma & de la Torre, 2016).

| Argument | Description |
|---|---|
| `item_model` | One item model, or a mapping of item names to models. |
| `q_matrix` | DataFrame with one row per step, indexed by (item, step). |
| `attribute_names` | Attribute names; default: the columns, or `A1, A2, ...`. |

#### `Model.mc_dina`

```text
Model.mc_dina(*, q_matrix, attribute_names=None)
```

MC-DINA model for multiple-choice responses (de la Torre, 2009).

| Argument | Description |
|---|---|
| `q_matrix` | DataFrame with one row per option, indexed by (item, option); the options are integer response codes. |
| `attribute_names` | Attribute names; default: the columns, or `A1, A2, ...`. |

#### `Model.mc_rdina`

```text
Model.mc_rdina(*, q_matrix, attribute_names=None, order="key_first",
    distractor_discrimination="free")
```

MC-rDINA model (DeCarlo, 2025), estimated by `VB` or, experimentally, by [`fit_gibbs`](#fit_gibbs). Only the key's row of the Q-matrix may be non-zero.

| Argument | Description |
|---|---|
| `q_matrix` | DataFrame with one row per option, indexed by (item, option); the options are integer response codes. |
| `attribute_names` | Attribute names; default: the columns, or `A1, A2, ...`. |
| `order` | Stick-breaking order: `"key_first"` or `"presentation"`. |
| `distractor_discrimination` | `"free"`: one effect per distractor; `"equal"`: one per item (key first only). A mapping sets it per item. |

#### `Model.with_latent`

```text
Model.with_latent(dist)
```

Set the [distribution of the attributes](#attribute-distributions).

| Argument | Description |
|---|---|
| `dist` | For example `HigherOrder()`. |

#### `Model.with_hierarchy`

```text
Model.with_hierarchy(prerequisites)
```

Attribute hierarchy: forbid the patterns that master an attribute without its prerequisite. For
polytomous attributes `"A1>=2"` names a level; a name alone means level 1 or higher.

| Argument | Description |
|---|---|
| `prerequisites` | Pairs (prerequisite, attribute). |

#### `Model.with_common_ability`

```text
Model.with_common_ability(*, reference=None)
```

Put the ability of all groups of a `HigherOrder` model on one scale: shared intercepts and slopes of the attributes, and a mean and standard deviation of the ability per group. Call it after `with_groups`.

| Argument | Description |
|---|---|
| `reference` | Group whose ability has the mean 0 and the standard deviation 1 (default: the first group). |

#### `Model.with_covariates`

```text
Model.with_covariates(names)
```

Regress the attribute patterns on person covariates; pass the table to `fit(..., covariates=...)`.

| Argument | Description |
|---|---|
| `names` | Names of the numeric columns. |

#### `Model.with_groups`

```text
Model.with_groups(**latents)
```

Multiple-group model with one attribute distribution per group.

| Argument | Description |
|---|---|
| `**latents` | Group name = distribution, for at least two groups. All must be the same distribution. |

#### `Model.with_mixture`

```text
Model.with_mixture(n_components, *, names=None)
```

Mixture model: every person belongs to an unobserved component.

| Argument | Description |
|---|---|
| `n_components` | Number of components, at least 2. |
| `names` | Component names; default `c1, c2, ...`. |

#### `Model.with_clusters`

```text
Model.with_clusters(n_classes, *, names=None)
```

Multilevel model: persons are nested in clusters, and every cluster belongs to a latent cluster class.

| Argument | Description |
|---|---|
| `n_classes` | Number of cluster classes, at least 2. |
| `names` | Names of the cluster classes; default `w1, w2, ...`. |

#### `Model.free_across_groups`

```text
Model.free_across_groups(*, items)
```

Estimate the parameters of some items separately in every group or mixture component.

| Argument | Description |
|---|---|
| `items` | Items to free. |

#### `Model.fix`

```text
Model.fix(*, item, **values)
```

Fix parameters of an item, by the names in `res.parameters`.

| Argument | Description |
|---|---|
| `item` | Item name. |
| `**values` | Parameter name = value, on the scale of the item's link. |

#### `Model.equal_across_items`

```text
Model.equal_across_items(*, items, params)
```

Make parameters equal across items.

| Argument | Description |
|---|---|
| `items` | Items, or `None` for all. |
| `params` | Parameter names. |

#### `Model.parameter_table`

```text
Model.parameter_table()
```

Table of all parameters, to edit with pandas and pass to `fit(..., table=...)`. The index names the rows as in [`FitResult.free_parameter_names`](#fitresultfree_parameter_names): `q3.A1:A2`, and `latent.101` for the latent distribution (`item == "__latent__"`). Rows can be reordered, but not added or removed.

| Column | Meaning |
|---|---|
| `item`, `param` (`step`, `group`, `component`) | Row identifiers. |
| `value` | Value of a fixed parameter, starting value of a free one, on the scale of the item's link; class proportions for `Saturated`. |
| `free` | `False` fixes the parameter at `value`. Always `True` for the latent distribution. |
| `lower`, `upper` | Range that valid probabilities allow, for information; changing it is an error. |
| `prior` | `BetaPrior` on every success probability of the item, or `None`. The same in all rows of an item. |
| `free_id` | Number of the free parameter, `-1` if fixed. Rows of different items with the same number are one common parameter. |

#### `Model.longitudinal`

```text
Model.longitudinal(*, times, invariant=True, no_forgetting=False,
    transitions="unrestricted", homogeneous=False)
```

Hidden Markov model of this model at several time points. The data have the columns `f"{item}_{time}"`.

| Argument | Description |
|---|---|
| `times` | Number of time points (named `t1, t2, ...`) or their names. |
| `invariant` | Same item parameters at every time point. |
| `no_forgetting` | Attributes that are never lost; `True` for all. |
| `transitions` | `"unrestricted"`, or `"independent"` for attributes that change independently. |
| `homogeneous` | Same transition matrix between all consecutive time points. |

## Item models

All item models take `monotone=False`. With `monotone=True` (`GDINA`, `SPCDM`, `DINA`, `DINO` and
your own models with their structures) the success probability never decreases when an attribute is
added or its level rises. `LLM(monotone=True)` works with `experimental.fit_gibbs()` only.

### `GDINA`

```text
GDINA(link="identity", *, monotone=False)
```

Saturated G-DINA model with all main effects and interactions (de la Torre, 2011). The links give the same fit and differ only in the scale of the parameters.

| Argument | Description |
|---|---|
| `link` | `"identity"`, `"logit"` or `"log"`. |

### `DINA`

```text
DINA(*, monotone=False)
```

Success requires all required attributes (Junker & Sijtsma, 2001).

### `DINO`

```text
DINO(*, monotone=False)
```

Any one required attribute suffices (Templin & Henson, 2006).

### `ACDM`

```text
ACDM(*, monotone=False)
```

Additive CDM: main effects on the probability scale (de la Torre, 2011).

### `LLM`

```text
LLM(*, monotone=False)
```

Linear logistic model: main effects on the logit scale (Maris, 1999). With `monotone=True` no main effect is negative; only `experimental.fit_gibbs()` estimates it.

### `RRUM`

```text
RRUM(*, monotone=False)
```

Reduced RUM: main effects on the log scale (Hartz, 2002).

### `SPCDM`

```text
SPCDM(link="identity", *, monotone=False)
```

Saturated model for polytomous attributes (sp-CDM; de la Torre, Qiu & Santos, 2025): an effect for every level and every combination of levels.

| Argument | Description |
|---|---|
| `link` | `"identity"`, `"logit"` or `"log"`. |

### `FAM`

```text
FAM(link="identity", required_level="ignore", *, monotone=False)
```

Main effects of the levels only (fA-M).

| Argument | Description |
|---|---|
| `link` | `"identity"`, `"logit"` or `"log"`. |
| `required_level` | `"ignore"`: every level has its effect; `"maximum"`: the levels from the required one up share an effect; `"minimum"`: the levels below the required one share the baseline. |

### `GDM`

```text
GDM(required_level="ignore", *, monotone=False)
```

General diagnostic model (von Davier, 2008): the levels themselves on the logit scale.

| Argument | Description |
|---|---|
| `required_level` | `"maximum"` caps the levels at the required one (GDM-PA). |

### `ItemModel`

Base class of the item models. A subclass that defines the class variables `structure`
(`"saturated"`, `"conjunctive"`, `"disjunctive"` or `"additive"`) and `link` (`"identity"`,
`"logit"` or `"log"`) is used like a built-in model; see [Your own item models](guide.md#your-own-item-models).

## Attribute distributions

Passed to `Model.with_latent` and `Model.with_groups`.

### `Saturated`

```text
Saturated()
```

One free proportion per attribute pattern (the default).

### `Independent`

```text
Independent()
```

Independent attributes.

### `LogLinear`

```text
LogLinear(max_order=2)
```

Log-linear model of the patterns (Xu & von Davier, 2008).

| Argument | Description |
|---|---|
| `max_order` | Highest order of interaction. |

### `HigherOrder`

```text
HigherOrder(slopes="free", n_points=41)
```

The attributes depend on one continuous ability (de la Torre & Douglas, 2004): $P(\alpha_k = 1 \mid \theta) = \operatorname{logit}^{-1}(a_k\theta + d_k)$. Polytomous attributes have adjacent-category logits.

| Argument | Description |
|---|---|
| `slopes` | `"free"` (at least three attributes), `"equal"` or `"fixed"` (all 1). |
| `n_points` | Number of quadrature points. |

### `Tetrachoric`

```text
Tetrachoric(structure="unstructured", loadings="free", n_points=None)
```

Attributes are dichotomised normal variables with thresholds and correlations (Hartz, 2002; Templin et al., 2008).

| Argument | Description |
|---|---|
| `structure` | `"unstructured"`: any correlation matrix, 2 to 5 attributes; `"one_factor"`. |
| `loadings` | For one factor: `"free"` (at least three attributes) or `"equal"`. |
| `n_points` | Quadrature points; default 24 (unstructured) or 41 (one factor). |

### `BayesNet`

```text
BayesNet(edges=())
```

Bayesian network of the attributes, a soft hierarchy: one probability of mastery per pattern of the parents.

| Argument | Description |
|---|---|
| `edges` | Arcs (parent, child) of a directed acyclic graph. |

### `LatentSpec`

Base class of the attribute distributions.

## Fitting

### `fit`

```text
fit(spec, data, *, group=None, covariates=None, cluster=None, weights=None, table=None,
    item_names=None, method=None, se="hessian", progress=False, verbose=False)
```

Estimate a model. Returns a [`FitResult`](#fitresult) for `EM` and a [`VBFitResult`](#vbfitresult) for `VB`, or the [result of another model](#results-of-other-models).

| Argument | Description |
|---|---|
| `spec` | The `Model`. |
| `data` | Responses; the columns must be exactly the items of the model. |
| `group` | Group of every person (`Model.with_groups`). |
| `covariates` | DataFrame of numeric covariates, one row per person in the order of `data` (`Model.with_covariates`). |
| `cluster` | Cluster of every person (`Model.with_clusters`). |
| `weights` | [Sampling weight](guide.md#sampling-weights) of every person, used as given. `EM` only; use it with `se="sandwich"`. |
| `table` | Edited [parameter table](#modelparameter_table), which replaces the fixed and equal parameters of `spec`. `EM` only; not with `EM(init=...)`, nor priors both here and in `EM(item_prior=...)`. |
| `item_names` | Column names when `data` is an array. |
| `method` | `EM()` (default) or `VB()`. |
| `se` | Standard errors for `EM`: `"hessian"` (observed information), `"opg"` (outer product of scores), `"sandwich"` (design-based with `weights`) or `None`. |
| `progress` | Show a status line on `stderr`. The environment variable `FLEXPYDCM_PROGRESS=0` turns it off. |
| `verbose` | `1` logs every stage and `2` every iteration, through the `flexpydcm` logger. |

When `data` is a pandas DataFrame, a pandas `group`, `covariates`, `cluster` or `weights` must have the same index in the same order; otherwise an error is raised. Arrays and lists are matched by position. The same holds wherever a method takes `group`.

### `EM`

```text
EM(tol=1e-05, max_iter=2000, m_step_newton_steps=5, probability_bound=0.0001, n_starts=1,
    seed=0, screen_iter=100, n_refine=3, track=False, squarem=None, item_prior=None,
    class_prior=None, init=None, fixed_mastery=None)
```

Settings of marginal maximum likelihood estimation.

| Argument | Description |
|---|---|
| `tol`, `max_iter` | Convergence criterion on the largest change of the probabilities, and iteration limit. |
| `m_step_newton_steps` | Newton steps per M-step of the additive item models. |
| `probability_bound` | Item probabilities stay in `[bound, 1 - bound]` (`lower.p` and `upper.p` of R GDINA). |
| `n_starts`, `seed` | Number of starting points (the first is the default start) and the seed of the random ones. |
| `screen_iter`, `n_refine` | Iterations of every start before the selection, and number of starts that continue. |
| `track` | Record every iteration in `res.history`. |
| `squarem` | Accelerate EM by SQUAREM. `None`: wherever it is supported (not for monotone items, mixture, multilevel and longitudinal models, or covariates). `True`: an error for those models. `False`: plain EM. `max_iter` and `n_iter` count EM steps in all cases. |
| `item_prior` | `BetaPrior` on the success probabilities of the items (one for all, or a mapping from item names), for the posterior mode. Shapes of at least 1. |
| `class_prior` | `DirichletPrior` on the class proportions of the saturated distribution, for the posterior mode. Concentration of at least 1. |
| `init` | `FitResult` of an earlier EM fit of the same model, whose estimates are the starting values. |
| `fixed_mastery` | Mapping of one attribute to its fixed mastery proportion, e.g. `{"A1": 0.4}`. Needs `se=None`. |

### `VB`

```text
VB(tol=1e-05, max_iter=2000, item_prior=BetaPrior(a=1.0, b=1.0),
    class_prior=DirichletPrior(concentration=1.0),
    option_prior=DirichletPrior(concentration=1.0),
    transition_prior=DirichletPrior(concentration=1.0), track=False,
    intercept_prior=NormalPrior(mean=0.0, sd=2.0),
    discrimination_prior=NormalPrior(mean=0.0, sd=2.0),
    effect_prior=NormalPrior(mean=0.0, sd=2.0), *, logit_prior="beta")
```

Settings of mean-field variational Bayes by coordinate ascent.

| Argument | Description |
|---|---|
| `tol`, `max_iter` | Convergence criterion on the largest change of the probabilities, and iteration limit. |
| `item_prior` | Prior on the success probabilities. |
| `class_prior` | Prior on the class proportions. |
| `option_prior` | Prior on the option probabilities (MC-DINA). |
| `transition_prior` | Prior on the rows of the transition matrices (longitudinal). |
| `track` | Record every iteration in `res.history`. |
| `intercept_prior`, `discrimination_prior` | Priors on `b` and `d` (MC-rDINA, MC-SDT); `intercept_prior` also on the intercepts of items with normal priors on the logit scale. |
| `effect_prior` | Prior on the main effects and interactions of items with normal priors on the logit scale. |
| `logit_prior` | Priors of the saturated items with the logit link, `GDINA(link="logit")`: `"beta"` (default), `item_prior` on the success probabilities; `"normal"`, `intercept_prior` and `effect_prior` on the parameters on the logit scale. An `LLM` with an item that requires several attributes always has the normal priors; without one it is the saturated model. |

### `enable_compilation_cache`

```text
enable_compilation_cache(path=None, *, min_compile_time=0.0)
```

Write JAX's compiled programs to `path` and read them back in later processes; returns the directory in use. It changes JAX's global configuration, and nothing is changed on import.

| Argument | Description |
|---|---|
| `path` | Cache directory, created if needed; default `flexpydcm/jax` under the user's cache directory. Do not share it with users you do not trust: whoever can write to it can run code in your process. |
| `min_compile_time` | Only programs that took at least this many seconds to compile are written. |

### `fit_mc_sdt`

```text
fit_mc_sdt(data, *, keys, options=None, method=None, ability_prior=None,
    inference="collapsed", progress=False)
```

Fit the multiple-choice signal detection model (DeCarlo, 2021) by variational Bayes. Returns an [`MCSDTResult`](#mcsdtresult). The estimates of `d` are biased upwards with few items (see [features](features.md#mc-sdt-model)); [`fit_mc_sdt_gibbs`](#fit_mc_sdt_gibbs) draws from the exact posterior.

| Argument | Description |
|---|---|
| `data` | DataFrame of option codes. |
| `keys` | Code of the key of every item. |
| `options` | Option codes of the items; needed when some are never chosen. |
| `method` | `VB` settings with the priors on `b` and `d`. |
| `ability_prior` | `BetaPrior` on `lambda`; default `BetaPrior(1, 1)`. |
| `inference` | `"collapsed"` integrates `lambda` out; `"mean_field"` gives it a Beta factor. |
| `progress` | Show a status line. |

## Priors

### `BetaPrior`

```text
BetaPrior(a=1.0, b=1.0)
```

Beta prior on a probability; the default is uniform.

### `DirichletPrior`

```text
DirichletPrior(concentration=1.0)
```

Symmetric Dirichlet prior on a vector of probabilities; the default is uniform.

### `NormalPrior`

```text
NormalPrior(mean=0.0, sd=2.0)
```

Normal prior on a parameter on the logit scale.

## Results

### `FitResult`

Result of `fit` with `EM`.

| Attribute or method | Description |
|---|---|
| `parameters` | DataFrame: `item`, `param`, `estimate`, `se`. |
| `item_probabilities` | Success probability per item and reduced attribute pattern. |
| `category_probs` | Probability of every response of every item in every latent class. |
| `classes` | Class proportions: `pattern`, `proportion`. |
| `attributes` | Attribute prevalences: `attribute`, `prevalence`. |
| `latent` | Parameters of the attribute distribution. |
| `ability` | Mean and standard deviation of the ability per group: `group`, `mean`, `mean_se`, `sd`, `sd_se` (only with `Model.with_common_ability`). |
| `loglik`, `deviance`, `aic`, `bic`, `n_params` | Log-likelihood, information criteria and number of parameters. |
| `vcov`, `free_parameters` | Covariance matrix of the free parameters, and their table in the same order. |
| `converged`, `n_iter` | Whether the EM converged, and the number of iterations. |
| `starts`, `history` | Log-likelihood of every start; the [`History`](#history) of a tracked fit. |
| `groups`, `mixture_probs` | Group names; mixing proportions. |
| `is_weighted` | Whether the model was fitted with sampling weights. |
| `summary()` | Short text summary. |

#### `FitResult.to_json`

```text
FitResult.to_json(path=None, *, indent=2)
```

Save the result as strict, versioned JSON; returns the text and also writes it to `path`. See [saving and loading](guide.md#saving-and-loading).

#### `FitResult.from_json`

```text
FitResult.from_json(source)
```

Load a result from a file written by `to_json`, or from the JSON text itself, without fitting again.

`VBFitResult`, `UtilityVBFitResult`, `LogitVBFitResult`, `LongitudinalFitResult`, `LongitudinalVBFitResult`, `MultilevelFitResult` and `MCSDTResult` have `to_json` and `from_json` with the same arguments.

#### `FitResult.score`

```text
FitResult.score(data, *, group=None, covariates=None, item_names=None, method="EAP", n_draws=5,
    key=None)
```

Attribute profile of every person, for the fitted or for new persons.

| Argument | Description |
|---|---|
| `group`, `covariates` | As in `fit`, for models that need them. |
| `method` | `"EAP"`: posterior mastery probabilities (of every level for polytomous attributes); `"MAP"` / `"MLE"`: the pattern with the highest posterior / likelihood; `"PV"`: [plausible values](guide.md#plausible-values), columns (`draw`, `attribute`). |
| `n_draws` | Number of plausible values per person (`"PV"`). |
| `key` | JAX PRNG key; required for, and only used by, `"PV"`. |

#### `FitResult.m2`

```text
FitResult.m2(data, *, item_names=None, ci=0.9)
```

Limited-information fit. Returns one row: `m2`, `df`, `p`, `rmsea`, its interval, `srmsr`, `tli` and `cfi`. TLI and CFI compare M2 with that of the model of mutually independent items; they are NaN for polytomous responses, and when the independence model fits no worse than the fitted model or than a true model would.

| Argument | Description |
|---|---|
| `ci` | Level of the RMSEA2 interval. |

#### `FitResult.item_fit`

```text
FitResult.item_fit(data, *, item_names=None, p_adjust="holm")
```

Per item: residual of the proportion correct, and the largest standardised residual of the correlation and the log odds ratio with another item (Chen, de la Torre & Zhang, 2013).

For a sequential model there is one row per item and `step`: the proportion is that of a score of at least `step`, and the values of the pairs (see [`item_pair_fit`](#fitresultitem_pair_fit)) are repeated on the steps of an item.

| Argument | Description |
|---|---|
| `p_adjust` | `"holm"`, `"BH"` or `"none"`. |

#### `FitResult.discrimination`

```text
FitResult.discrimination()
```

Discrimination of every item, with a last row `"(test)"`: `item`, `gdi` (variance of the success probabilities over the classes), `probability_difference` (all required attributes mastered against none; 1 - s - g for DINA), `cdi` (Kullback-Leibler information, averaged over pairs of classes) and `cdi_<attribute>` for every attribute. The row of the test has the sums of the CDI.

#### `FitResult.item_pair_fit`

```text
FitResult.item_pair_fit(data, *, item_names=None, p_adjust="holm")
```

The same residuals for every pair of items.

For a sequential model the correlation is that of the scores. The log odds ratio is that of a score of at least `step_1` on the first item and at least `step_2` on the second, for the steps with the largest |z|; its p-value is multiplied by the number of pairs of steps (Bonferroni). This extension is flexpydcm's own.

| Argument | Description |
|---|---|
| `p_adjust` | `"holm"`, `"BH"` or `"none"`. |

#### `FitResult.person_fit`

```text
FitResult.person_fit(data, *, item_names=None, method="MAP", likelihood="marginal")
```

Per person: likelihood ratio tests of spuriously high and low responding (Liu, Douglas & Henson, 2009) and `lz`. For a sequential model only `lz` and `p_lz`. The tests reject too often for persons who master all attributes (`p_high`) or none (`p_low`); see [Accuracy](accuracy.md#model-item-and-person-fit).

| Argument | Description |
|---|---|
| `method` | Classification that `lz` and `likelihood="conditional"` use. |
| `likelihood` | `"marginal"` sums the likelihood of the tests over the classes (Liu, Douglas & Henson, 2009). `"conditional"` uses the class the person is classified into: fewer false alarms, but it misses strongly aberrant persons. Not for sequential models. |

#### `FitResult.classification_accuracy`

```text
FitResult.classification_accuracy(data, *, item_names=None, method="MAP")
```

Accuracy and consistency of the classification, as a [`ClassificationAccuracy`](#classificationaccuracy); also a method of `VBFitResult` and `UtilityVBFitResult`.

| Argument | Description |
|---|---|
| `data` | 0/1 responses, the scores of a sequential model, or the option codes of a multiple-choice model. |
| `method` | How persons are classified. |

#### `FitResult.reliability`

```text
FitResult.reliability(data, *, item_names=None, method="EAP")
```

Reliability of every attribute, with the same `data`; also a method of `VBFitResult` and `UtilityVBFitResult`. Returns `attribute`, `retest_reliability` (tetrachoric correlation of the mastery status at two occasions; Templin & Bradshaw, 2013) and the measures of Johnson & Sinharay (2018): for the estimated against the true status `accuracy`, `accuracy_kappa`, `accuracy_lambda`, `accuracy_youden`, `accuracy_tetrachoric` (not squared), `sensitivity` and `specificity`; for two administrations of the test `consistency`, `consistency_kappa`, `consistency_lambda` and `consistency_tetrachoric`.

| Argument | Description |
|---|---|
| `method` | How an attribute is classified: `"EAP"` (posterior probability of at least 0.5), or as in the `"MAP"` or `"MLE"` pattern, for which `accuracy` and `consistency` are those of `classification_accuracy()`. |

#### `FitResult.bootstrap`

```text
FitResult.bootstrap(data, *, n_replicates=200, method="nonparametric", key, group=None,
    item_names=None, level=0.95, batch_size=None, progress=False, verbose=False)
```

Bootstrap standard errors and percentile intervals, as a [`BootstrapResult`](#bootstrapresult). Every replicate is estimated from the estimates of the fit, with its settings.

| Argument | Description |
|---|---|
| `data`, `group` | The data (and groups) of the fit. |
| `n_replicates` | Number of replicates; intervals need 1000 or more. |
| `method` | `"nonparametric"` draws persons with replacement (within groups), `"parametric"` simulates from the fitted model. Both keep the missing responses. |
| `key` | JAX PRNG key, such as `jax.random.key(0)`; the same key gives the same replicates. |
| `level` | Level of the intervals. |
| `batch_size` | Replicates estimated together (default: up to 16); affects speed and memory only. |

#### `FitResult.item_model_tests`

```text
FitResult.item_model_tests(data=None, *, group=None, test="wald", items=None,
    models=None, p_adjust="holm", item_names=None)
```

Test item by item (step by step in a sequential model) whether a reduced model can replace G-DINA. Returns `item`, `model`, `x2`, `df`, `p`, `adj_p`.

In a multiple-group fit an item is tested once, whether it is shared or free across groups. For an item free across groups the reduced model holds in every group, against G-DINA in every group, with as many times the degrees of freedom as there are groups.

| Argument | Description |
|---|---|
| `data` | Needed for `test="lr"` only. |
| `group` | Group of every person; needed for `test="lr"` of a multiple-group fit only. |
| `test` | `"wald"`, or `"lr"`, which refits the model for every test. |
| `items` | Items to test (default: every item with a reduced model). |
| `models` | Reduced models (default: `DINA`, `DINO`, `ACDM`, `LLM` and `RRUM` for `GDINA` items; `GDINA` and `FAM` with the three links for `SPCDM` items with a polytomous attribute). A model is tested for the items of which it is a special case. With `monotone=True` an error: use the model without it. |
| `p_adjust` | `"holm"`, `"BH"` or `"none"`. |

#### `FitResult.parameter_table`

```text
FitResult.parameter_table()
```

The [parameter table](#modelparameter_table) of the fitted model with the estimates as `value`.

#### `FitResult.free_parameter_names`

```text
FitResult.free_parameter_names()
```

Names of the free parameters, in the order of `vcov` and `free_parameters`. A fixed parameter is left out, and equal parameters have the name of the first item. The names follow a fixed convention:

| Name | Parameter |
|---|---|
| `item.param` | Item parameter, with `param` as in `parameters`: `q3.A1:A2`. |
| `item.step2.param` | Step 2 of an item of a sequential or MC-DINA model. For MC-DINA, step `h` is the probability of not choosing the option in position `h`, given that no earlier one was chosen, and `param` lists the options coded for the group: `q1.step1.2`. |
| `group.item.param` | Item freed across groups or mixture components. |
| `latent.param` | Attribute distribution: `latent.slope[A1]`. For `Saturated`, log-odds against the largest estimated class: `latent.log(101/000)`. |
| `group.latent.param` | Attribute distribution of a group. |

#### `FitResult.wald`

```text
FitResult.wald(hypothesis, *, rhs=None)
```

Wald test of a hypothesis about the free parameters, with the covariance `vcov`. Returns one row: `x2`, `df`, `p`.

| Argument | Description |
|---|---|
| `hypothesis` | A matrix with one column per free parameter; a mapping from names to coefficients, or a list of mappings tested jointly; or a function of the parameters (a mapping from names to values), written with `jax.numpy`. |
| `rhs` | Value of the hypothesis; default 0. |

#### `FitResult.lagrange`

```text
FitResult.lagrange(data, *, release, items=None, group=None, item_names=None,
    information="opg", p_adjust="holm")
```

Score (Lagrange multiplier) tests of releasing constraints, without fitting again. Returns `released`, `x2`, `df`, `p`, `adj_p` and `expected_change`, a dictionary with the expected change of every released parameter.

| Argument | Description |
|---|---|
| `data`, `group` | The responses and groups the model was fitted to. |
| `release` | `"fixed"`, `"equal"`, `"group"` (items shared across groups) or `"item_model"` (reduced item models): one test per constraint of this kind. Or a list of names of fixed or equal parameters; a list inside the list is one joint test. |
| `items` | Items whose constraints are tested; default: all. |
| `information` | `"opg"`: outer product of the scores; `"hessian"`: observed information, which can inflate the statistic when a constraint is clearly wrong. |
| `p_adjust` | `"holm"`, `"BH"` or `"none"`. |

#### `FitResult.profile_ci`

```text
FitResult.profile_ci(data, *, parameters=None, level=0.95, group=None, item_names=None)
```

Profile-likelihood confidence intervals, by refitting the model with the parameter fixed. Returns `parameter`, `estimate`, `lower`, `upper`, `lower_at_bound` and `upper_at_bound`; an end point is at the bound when no value on that side is rejected. An interval is NaN, with a warning, when a refit does not converge or finds a larger likelihood than the estimates.

| Argument | Description |
|---|---|
| `data`, `group` | The responses and groups the model was fitted to. |
| `parameters` | Names of item parameters as in `free_parameter_names()`, and `"mastery.<attribute>"` for mastery proportions; default: all of them that are available. |
| `level` | Confidence level. |

#### `FitResult.dif`

```text
FitResult.dif(data, *, group, items=None, anchors=None, test="wald", p_adjust="holm",
    item_names=None)
```

DIF test of every item of a multiple-group fit, with the other items as anchors. Returns `item`, `converged`, `x2`, `df`, `p`, `adj_p`.

| Argument | Description |
|---|---|
| `group` | Group of every person, as in `fit`. |
| `items` | Items to test; default: all shared items, or with `anchors` those that are not anchors. |
| `anchors` | Items shared across groups; all others are free. Default: all but the tested item. The list may be empty. |
| `test` | `"wald"` or `"lr"`. |
| `p_adjust` | `"holm"`, `"BH"` or `"none"`. |

#### `FitResult.validate_q_matrix`

```text
FitResult.validate_q_matrix(data, *, method="pvaf", pvaf_cutoff=0.95, alpha=0.05,
    hull_index="pvaf", item_names=None)
```

Suggest a Q-matrix from a G-DINA fit, as a [`QMatrixValidation`](#qmatrixvalidation).

| Argument | Description |
|---|---|
| `method` | `"pvaf"` (de la Torre & Chiu, 2016), `"stepwise_wald"` (Ma & de la Torre, 2020) or `"hull"` (Nájera et al., 2021). |
| `pvaf_cutoff` | Cutoff of the PVAF. |
| `alpha` | Level of the stepwise Wald tests. |
| `hull_index` | Fit index of the Hull method: `"pvaf"` or `"r2"`. |

#### `FitResult.component_membership`

```text
FitResult.component_membership(data, *, item_names=None)
```

Posterior probabilities of the mixture components, per person.

#### `FitResult.prior_class_probs`

```text
FitResult.prior_class_probs(covariates)
```

Class proportions of persons with given covariates.

| Argument | Description |
|---|---|
| `covariates` | As in `fit`. |

### `VBFitResult`

Result of `fit` with `VB`. It has `item_probabilities`, `classes`, `attributes`, `category_probs`, `history`, `score()`, `person_fit()`, `classification_accuracy()`, `reliability()`, `discrimination()`, `to_json()` and `summary()` as [`FitResult`](#fitresult), with posterior means and standard deviations.

| Attribute or method | Description |
|---|---|
| `elbo` | Evidence lower bound. |
| `dirichlet` | Parameters of the Dirichlet posterior of the class proportions; one row per group for a multiple-group model. |
| `parameters` | `item`, `param`, `mean`, `sd` (`group` and `option` for MC-DINA). |

### `pool_plausible_values`

```text
pool_plausible_values(estimates, variances, *, df_complete=None, names=None)
```

Pool the estimates of an analysis repeated on every set of plausible values by Rubin's rules, as a [`PooledEstimate`](#pooledestimate).

| Argument | Description |
|---|---|
| `estimates` | One row per set: (M,) or (M, K). |
| `variances` | Their sampling variances, (M,) or (M, K), or covariance matrices, (M, K, K). |
| `df_complete` | Complete-data degrees of freedom (Barnard & Rubin, 1999); `None`: infinitely many. |
| `names` | Names of the quantities. |

### `PooledEstimate`

Result of `pool_plausible_values`.

| Attribute or method | Description |
|---|---|
| `estimate`, `se` | Pooled estimates and standard errors. |
| `within`, `between`, `total` | Covariance matrices within and between the sets, and their total. |
| `df`, `relative_increase`, `fraction_missing` | Degrees of freedom, relative increase in variance, fraction of missing information. |
| `summary(level=0.95)` | One row per quantity with the t test and the interval. |

### `lr_test`

```text
lr_test(restricted, full)
```

Likelihood ratio test of two nested models fitted to the same data. Whether they are nested is not checked. Not for fits with sampling weights. Returns `loglik`, `n_params`, `aic`, `bic`, `x2`, `df`, `p`.

| Argument | Description |
|---|---|
| `restricted`, `full` | The `FitResult` with fewer and with more parameters. |

### `compare_fits`

```text
compare_fits(*results, names=None)
```

Compare two or more models fitted to the same data. Returns one row per model: `n_params`, `loglik`, `deviance`, `aic`, `bic`, `caic`, `sabic`, and `x2`, `df`, `p` of the likelihood ratio test against the previous row (NaN unless the model has more parameters than that one, and with sampling weights). Whether the models are nested is not checked otherwise.

| Argument | Description |
|---|---|
| `results` | The `FitResult` objects, nested models from the most restricted to the least restricted. |
| `names` | Distinct labels of the rows. Default `model1`, `model2`, ... |

### `ClassificationAccuracy`

Result of `classification_accuracy()`.

| Attribute or method | Description |
|---|---|
| `patterns` | Accuracy and consistency of whole patterns. |
| `attributes` | The same per attribute. |
| `classes` | Accuracy per latent class. |
| `confusion` | Probability of every classification (columns) given the true pattern (rows). |

### `BootstrapResult`

Result of `FitResult.bootstrap()`. The tables have the columns `estimate`, `boot_mean`, `boot_se`, `bias`, `lower` and `upper`.

| Attribute or method | Description |
|---|---|
| `parameters` | Item parameters, with the standard error `se` of the fit. |
| `classes`, `attributes` | Class proportions and attribute prevalences. |
| `replicates` | Estimates of every replicate, one row each (NaN if it was left out). |
| `n_replicates`, `n_converged`, `converged` | Replicates drawn, the number that converged, and which ones. |
| `method`, `level` | How the replicates were drawn, and the level of the intervals. |
| `interval(level=0.95)` | Percentile intervals at another level. |
| `summary()` | Readable text. |

### `QMatrixValidation`

Result of `validate_q_matrix()`.

| Attribute or method | Description |
|---|---|
| `q_matrix` | Suggested Q-matrix. |
| `changed` | Entries that differ: `item`, `attribute`, `original`, `suggested`. |
| `pvaf` | Variance and PVAF of every item and candidate q-vector. |
| `hull` | Table of the Hull method, or `None`. |

### `History`

Iterations of a fit with `track=True`. Every table starts with the column `iter`; row 0 is the starting value. EM with SQUAREM has no rows for the extrapolated points, so `iter` skips numbers; `EM(squarem=False, track=True)` records every iteration of plain EM.

| Attribute or method | Description |
|---|---|
| `trace` | Log-likelihood (or ELBO) and largest change. |
| `items`, `classes`, `parameters`, `latent`, `transitions` | The estimates after every iteration in `trace`. |

## Results of other models

### `LongitudinalFitResult`

Longitudinal model by `EM`. Also has `parameters`, `loglik`, `aic`, `bic`, `vcov`, `starts`, `history` and `summary()`.

| Attribute or method | Description |
|---|---|
| `transitions` | `from_time`, `to_time`, `from`, `to`, `probability`. |
| `attribute_transitions` | Transitions of every attribute. |
| `attribute_transition_params` | Learning and forgetting probabilities with `se` (`transitions="independent"`). |
| `classes`, `attributes` | Class proportions and prevalences per time point. |
| `score(data)` | Mastery probabilities; columns (time, attribute). With `method="PV"`, `n_draws` and `key`, plausible values of whole paths; columns (draw, time, attribute). |

### `LongitudinalVBFitResult`

The same by `VB`, with `elbo` and posterior standard deviations.

### `MultilevelFitResult`

Multilevel model. Also has `parameters`, `latent`, `loglik`, `aic`, `bic`, `vcov`, `starts` and `summary()`.

| Attribute or method | Description |
|---|---|
| `cluster_classes` | `cluster_class`, `proportion`. |
| `cluster_membership` | Posterior probability of the cluster classes, per cluster. |
| `classes`, `attributes` | Class proportions and prevalences per cluster class. |
| `scores` | Mastery probabilities of the fitted persons. |

### `UtilityVBFitResult`

MC-rDINA model. As [`VBFitResult`](#vbfitresult), with:

| Attribute or method | Description |
|---|---|
| `parameters` | `item`, `param` (`intercept`, `discrimination`), `option`, `mean`, `sd`. |
| `monotonicity` | Whether masters of the key's attributes choose the key more often. |

### `LogitVBFitResult`

`LLM` items fitted with `VB`, and `GDINA(link="logit")` with `VB(logit_prior="normal")`. As [`VBFitResult`](#vbfitresult), with normal posteriors of the item parameters instead of Beta posteriors:

| Attribute or method | Description |
|---|---|
| `parameters` | `item`, `param`, `mean`, `sd` on the logit scale. |
| `mean`, `cov` | Posterior mean and covariance matrix of the parameters of every item. |

### `MCSDTResult`

Result of `fit_mc_sdt`. Also has `elbo`, `converged` and `n_iter`.

| Attribute or method | Description |
|---|---|
| `parameters` | `item`, `param` (`intercept`, `discrimination`), `option`, `mean`, `sd`. |
| `abilities` | Posterior of `lambda` per person: `mean`, `sd`, `a`, `b`. |
| `knowledge` | Probability that a person knows the answer; persons x items. |
| `option_probs` | Option probabilities with and without knowing the answer. |
| `options` | Option codes in stick-breaking order. |

## Differential item functioning

[`FitResult.dif`](#fitresultdif) tests the items with given anchors.

### `dif_screen`

```text
dif_screen(spec, data, *, group, items=None, anchors=None, scheme="drop", test="wald",
    p_adjust="BH", alpha=0.05, max_iter=10, method=None, se="hessian", weights=None,
    item_names=None)
```

Test the items of a multiple-group model for DIF and purify the anchors. Returns a [`DIFScreenResult`](#difscreenresult).

| Argument | Description |
|---|---|
| `spec` | Multiple-group model (`Model.with_groups`). Items it frees across groups stay free. |
| `items` | Items to test; default: all shared items that are not in `anchors`. The others are always shared. |
| `anchors` | Items that are never tested and always shared across groups. |
| `scheme` | `"drop"`: one round, as `FitResult.dif`. `"drop_sequential"`: frees the flagged items and tests the others again, until the flags repeat; a flag is never removed. `"add_sequential"`: starts with all tested items free, then tests the flagged ones again, until the flags repeat. |
| `test` | `"wald"` or `"lr"`. |
| `p_adjust` | `"BH"`, `"holm"` or `"none"`, over the tested items. |
| `alpha` | Level of the flags. |
| `max_iter` | Largest number of rounds. |
| `se` | Standard errors of the final fit and of the Wald tests. |
| `weights` | [Sampling weights](guide.md#sampling-weights) of every fit; use them with `se="sandwich"`. Not with `test="lr"`. |

### `DIFScreenResult`

Result of `dif_screen`.

| Attribute or method | Description |
|---|---|
| `table` | Tests given the final flags: `item`, `converged`, `x2`, `df`, `p`, `adj_p`, `flagged`. |
| `flagged_items`, `anchor_items` | Items with DIF, and items shared across groups in the final model. |
| `history` | One row per round and item: the columns of `table`, `round` and `retested`. |
| `fit` | `FitResult` of the final model, with the flagged items free. |
| `scheme`, `test` | As given. |
| `n_rounds`, `converged` | Number of rounds, and whether the flags repeated. |

### `dif_effect_sizes`

```text
dif_effect_sizes(result, *, focal=None, items=None, weights="focal")
```

Sizes of the differences between groups, in score points: focal minus reference (the first group). Returns `group` (the focal group), `level` (`"item"` or `"test"`), `item`, `signed_difference`, `unsigned_difference`, `maximum_difference`. The rows with `level="test"` compare the expected scores summed over the items. Items shared across groups have differences of 0.

| Argument | Description |
|---|---|
| `result` | EM fit of a multiple-group model with the items of interest free across groups, or a `DIFScreenResult`. |
| `focal` | Focal group or groups; default: all but the first. |
| `items` | Items to compare and to sum over; default: all. |
| `weights` | Group whose class proportions weight the differences: `"focal"` or `"reference"`. |

## Common items

### `fix_common_items`

```text
fix_common_items(spec, bank, *, items=None)
```

A `Model` with the common items of `spec` fixed at the values of an item bank, after a check that they have the same item model and parameters. For binary items.

| Argument | Description |
|---|---|
| `spec` | Model of the new form. |
| `bank` | An earlier fit, its `parameter_table()` (e.g. read from a file), or a `LinkedFitResult`. |
| `items` | Common items, or a mapping from the names in `spec` to those in `bank`; default: the same names. |

### `propagate_bank_uncertainty`

```text
propagate_bank_uncertainty(result, bank, data, *, items=None, group=None, item_names=None)
```

Add the sampling error of the item bank to the standard errors of a fit of `fix_common_items(spec, bank)`. The estimates do not change. Returns a [`LinkedFitResult`](#linkedfitresult).

| Argument | Description |
|---|---|
| `result` | EM fit of the new form with standard errors. |
| `bank` | The fit the values were taken from, with standard errors, or the `LinkedFitResult` of the form before. Its persons must not be among those of `result`. |
| `data`, `group`, `item_names` | The responses `result` was fitted to. |
| `items` | As for `fix_common_items`; default: the fixed items of `result` with the same name in the bank. |

### `LinkedFitResult`

Result of `propagate_bank_uncertainty`, and the item bank for the next form.

| Attribute | Description |
|---|---|
| `fit` | The `FitResult` with the corrected `vcov` and standard errors. |
| `parameters` | One row per free parameter: `block`, `item`, `param`, `estimate`, `se_fixed` (the bank taken as known), `se` (corrected). |
| `bank` | Item parameters of the new form and of the items that only the bank has: `item`, `param`, `value`, `se`. |
| `bank_vcov` | Joint covariance matrix of the rows of `bank`. |

### `screen_common_items`

```text
screen_common_items(source, target, *, items=None, statistic="wald", alpha=0.05,
    p_adjust="BH", threshold=0.1, source_group=None, target_group=None,
    data=None, group=None, item_names=None)
```

Compare the common items of two separate EM fits to different persons (item parameter drift). Returns a [`CommonItemScreeningResult`](#commonitemscreeningresult).

| Argument | Description |
|---|---|
| `source`, `target` | Fits of the new form and of the item bank. |
| `items` | Common items, or a mapping from the names in `source` to those in `target`; default: the same names. |
| `statistic` | `"wald"` flags items with `adj_p < alpha`, `"rmsd"` those with an RMSD above `threshold`. |
| `source_group`, `target_group` | Group to compare, for a multiple-group fit. |
| `data`, `group`, `item_names` | Responses of the source; if given, the source is fitted again, with the same sampling weights, and the unflagged items fixed at the values of the target. |

### `CommonItemScreeningResult`

Result of `screen_common_items`.

| Attribute | Description |
|---|---|
| `table` | One row per common item: `item`, `target_item`, `x2`, `df`, `p`, `adj_p`, `rmsd`, `maximum_difference`, `flagged`. |
| `parameters` | One row per parameter: `item`, `target_item`, `step` (sequential models), `param`, `source`, `target`, `difference`, `se`. |
| `kept_items`, `flagged_items` | Names in the source. |
| `fit` | The new fit of the source, or `None` without `data`. |
| `statistic` | As given. |

### `link_abilities`

```text
link_abilities(source, target, *, attributes=None, method="minimum_distance",
    source_group=None, target_group=None)
```

Put the ability of a higher-order model (`HigherOrder`) on the scale of another fit, `theta* = A theta + B`. The attributes take the place of common items. Returns an [`AbilityLinkResult`](#abilitylinkresult).

| Argument | Description |
|---|---|
| `source`, `target` | EM fits with standard errors and the same `slopes` of `HigherOrder`, to different persons, or the same multiple-group fit twice. |
| `attributes` | Attributes to link by, or a mapping from the names in `source` to those in `target`; default: the same names. |
| `method` | `"minimum_distance"` (weighted by the covariance of the estimates, with a test of invariance), `"haebara"` or `"stocking_lord"` (curves of the attributes). |
| `source_group`, `target_group` | Group to link, for a multiple-group fit. |

### `AbilityLinkResult`

Result of `link_abilities`.

| Attribute | Description |
|---|---|
| `A`, `B` | Standard deviation and mean of the ability in the source population on the scale of the target. `A` is 1 for `HigherOrder(slopes="fixed")`. |
| `A_se`, `B_se`, `vcov` | Standard errors and covariance matrix of `(A, B)`. |
| `attributes` | One row per attribute and parameter: `attribute`, `target_attribute`, `param`, `level` (of the intercept, only with polytomous attributes), `source`, `linked` (on the scale of the target), `target`, `difference`, `se`. |
| `x2`, `df`, `p` | Test that the attributes have the same parameters in both populations (minimum distance only). |
| `criterion`, `method` | The minimum of the criterion, and the method. |

### `chain_ability_links`

```text
chain_ability_links(fits, *, attributes=None, method="minimum_distance", groups=None)
```

Link the ability of every form to the next one with [`link_abilities`](#link_abilities) and follow the links to the last form (Battauz, 2013). Returns an [`AbilityChainResult`](#abilitychainresult).

| Argument | Description |
|---|---|
| `fits` | The fits in the order of the chain, at least two; the last one gives the scale. A mapping names the forms. |
| `attributes` | One entry per link, as `attributes` of `link_abilities`; default: the same names in neighbouring forms. |
| `method` | As in `link_abilities`, for all links. |
| `groups` | One group per fit, `None` for a fit without groups. |

### `AbilityChainResult`

Result of `chain_ability_links`.

| Attribute | Description |
|---|---|
| `table` | One row per form: `form`, `A` and `B` (standard deviation and mean of the ability in its population on the scale of the last form), `A_se`, `B_se`. |
| `vcov` | Covariance matrix of `A` and `B` of the first form, `A` and `B` of the second, and so on. |
| `links` | The `AbilityLinkResult` of every link. |

## Total scores

### `score_distribution`

```text
score_distribution(result, *, items=None, group=None, by_class=False)
```

Distribution of the total score that a fitted model implies (Lord & Wingersky, 1984). Returns `score` and `probability`.

| Argument | Description |
|---|---|
| `result` | A `FitResult` or `VBFitResult`. |
| `items` | Items of the total score; default: all. |
| `group` | Group whose class proportions and items are used; required for a multiple-group model. |
| `by_class` | One distribution per latent class, with a leading `pattern` column. |

### `equate_observed_scores`

```text
equate_observed_scores(new, old, *, method="equipercentile", new_items=None, old_items=None,
    new_group=None, old_group=None, population="new", synthetic_weight=None)
```

Equate the total scores of a new form to those of an old form under fitted models with the same attributes. Returns an [`EquatingResult`](#equatingresult).

| Argument | Description |
|---|---|
| `new`, `old` | Fits that contain the forms; may be the same fit. |
| `method` | `"equipercentile"`: one transformation for a population. `"local"`: one per latent class. |
| `new_items`, `old_items` | Items of each form; default: all items of the fit. |
| `new_group`, `old_group` | Group whose items and class proportions are used, for a multiple-group fit. |
| `population` | Population of `"equipercentile"`: `"new"`, `"old"` or `"synthetic"`, a mixture of both. |
| `synthetic_weight` | Weight of the population of the new form in the mixture, from 0 to 1. |

### `EquatingResult`

Result of `equate_observed_scores`.

| Attribute | Description |
|---|---|
| `table` | `score` and `equated`; for `"local"` with a leading `pattern` column. |
| `new_distribution`, `old_distribution` | The distributions that were equated, as from `score_distribution`. |
| `method`, `new_items`, `old_items` | Method and items used. |
| `synthetic_weight` | Weight of the population of the new form (1 for `"new"`, 0 for `"old"`), or `None` for `"local"`. |

## Q-matrix

### `check_identifiability`

```text
check_identifiability(q_matrix, *, model="dina")
```

Conditions for the identifiability of a Q-matrix (Gu & Xu, 2021), as a [`QMatrixIdentifiability`](#qmatrixidentifiability).

| Argument | Description |
|---|---|
| `q_matrix` | Entries 0 or 1, one row per item. Rows per (item, option) or (item, step), as for `Model.mc_dina` and `Model.sequential`, raise a `SpecificationError`. |
| `model` | `"dina"` (DINA and DINO) or `"general"`. |

### `QMatrixIdentifiability`

Result of `check_identifiability`.

| Attribute or method | Description |
|---|---|
| `strict`, `generic` | `True`, `False`, or `None` where the theorems decide nothing. |
| `conditions` | Every condition and whether it holds. |

### `estimate_q_matrix`

```text
estimate_q_matrix(data, *, n_attributes, method, initial_q=None, item_names=None,
    attribute_names=None)
```

Estimate the Q-matrix from the responses. Returns the estimate class of the method.

| Argument | Description |
|---|---|
| `n_attributes` | Number of attributes. |
| `method` | `StochasticVB`, `PenalizedEM` or `FactorLoading`. |
| `initial_q` | Initial Q-matrix; default: random. Not used by `FactorLoading`. |
| `attribute_names` | Attribute names; default `A1, A2, ...`. |

### `FactorLoading`

```text
FactorLoading(criterion="row_mean", correlation="tetrachoric")
```

Dichotomised loadings of an exploratory factor analysis (Wang, Song & Ding, 2018). Deterministic.

| Argument | Description |
|---|---|
| `criterion` | Cut-off: `"row_mean"`, `"column_mean"` or a number in (0, 1). |
| `correlation` | `"tetrachoric"` or `"pearson"`. |

### `StochasticVB`

```text
StochasticVB(seed, n_runs=10, n_iter=550, n_discard=50, batch_size=300, tol=1e-05,
    max_iter=1000, item_prior=BetaPrior(a=1.0, b=1.0),
    class_prior=DirichletPrior(concentration=1.0))
```

Mini-batch variational Bayes for the DINA model (Oka & Okada, 2023).

| Argument | Description |
|---|---|
| `seed` | Seed; required. The same seed gives the same result. |
| `n_runs` | Runs, each from its own initial Q-matrix. |
| `n_iter`, `n_discard` | Iterations per run, and those left out of the average. |
| `batch_size` | Persons per mini-batch. |
| `tol`, `max_iter` | Convergence of variational Bayes on a mini-batch. |
| `item_prior`, `class_prior` | Priors. |

### `PenalizedEM`

```text
PenalizedEM(seed, penalty="scad",
    penalty_weights=(0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08),
    scad_shape=3.7, truncation=1.0, n_starts=5, tol=1e-06, max_iter=2000)
```

Penalised likelihood with the saturated logit model over all attributes (Chen et al., 2015); up to 8 attributes.

| Argument | Description |
|---|---|
| `seed` | Seed; required. The same seed gives the same result. |
| `penalty` | `"scad"`, `"lasso"` or `"truncated_lasso"`. |
| `penalty_weights` | Grid of penalty weights; BIC selects one. |
| `scad_shape`, `truncation` | Shape of SCAD and threshold of the truncated lasso. |
| `n_starts` | Number of starting values. |
| `tol`, `max_iter` | Convergence criterion and iteration limit. |

### `QMatrixEstimate`

Base class of the estimates below, with `q_matrix` (items x attributes, in an arbitrary order of the attributes).

### `FactorLoadingEstimate`

Also has:

| Attribute or method | Description |
|---|---|
| `loadings`, `communalities`, `factor_correlation` | Rotated loadings, communalities and correlations of the factors. |

### `StochasticVBEstimate`

Also has:

| Attribute or method | Description |
|---|---|
| `mean_q` | Average of the Q-matrices before rounding. |
| `elbo`, `run` | Average ELBO of every run, and the selected run. |

### `PenalizedEMEstimate`

Also has:

| Attribute or method | Description |
|---|---|
| `coefficients` | Coefficients of the refit without a penalty. |
| `path` | Per penalty weight: `n_nonzero`, `loglik`, `bic`, `converged`, `selected`. |
| `penalty_weight`, `loglik`, `bic`, `class_probs` | The selected weight and its refit. |

### `align_q_matrix`

```text
align_q_matrix(q_matrix, reference)
```

Reorder the attributes to agree with a reference as far as possible. Returns the Q-matrix and the order.

| Argument | Description |
|---|---|
| `q_matrix`, `reference` | Q-matrices with the same items in the same order. |

### `refine_q_matrix`

```text
refine_q_matrix(data, *, q_matrix, method=NPC(), max_iter=50, seed=0, item_names=None)
```

Correct a provisional Q-matrix by the refinement method of Chiu (2013). Returns a [`QRefinement`](#qrefinement).

| Argument | Description |
|---|---|
| `method` | `NPC` settings of the classification. |
| `max_iter` | Largest number of sweeps over the items. |
| `seed` | Seed of the draws among ties. |

### `QRefinement`

Result of `refine_q_matrix`.

| Attribute or method | Description |
|---|---|
| `q_matrix`, `initial_q_matrix` | Refined and provisional Q-matrix. |
| `modified` | Changed entries: `item`, `attribute`, `initial`, `refined`. |
| `classes`, `initial_classes` | Classification with either Q-matrix. |
| `rss`, `history` | Residual sum of squares per item; one row per step. |

## Number of attributes

### `parallel_analysis`

```text
parallel_analysis(data, *, seed, n_replications=100, correlation="pearson", quantile=None,
    item_names=None)
```

Compare the eigenvalues of the item correlations with those of permuted data (Horn, 1965). Returns a [`ParallelAnalysis`](#parallelanalysis).

| Argument | Description |
|---|---|
| `seed` | Seed; required. The same seed gives the same result. |
| `n_replications` | Number of permuted data sets. |
| `correlation` | `"pearson"` or `"tetrachoric"`. |
| `quantile` | Quantile of the permuted eigenvalues; default: their mean. |

### `ParallelAnalysis`

Result of `parallel_analysis`: `n_attributes` and `eigenvalues` (`component`, `data`, `reference`).

### `compare_n_attributes`

```text
compare_n_attributes(data, *, candidates=range(1, 8), criterion="aic", q_method=None,
    validation="pvaf", item_model=None, method=None, item_names=None)
```

Estimate a Q-matrix by factor loadings for every number of attributes and compare the fitted models. Returns an [`AttributeNumberComparison`](#attributenumbercomparison).

| Argument | Description |
|---|---|
| `candidates` | Numbers of attributes. |
| `criterion` | `"aic"` or `"bic"`. |
| `q_method` | `FactorLoading` settings. |
| `validation` | Method that validates every Q-matrix once, or `None`. |
| `item_model`, `method` | Item model (default `GDINA()`) and `EM` settings. |

### `AttributeNumberComparison`

Result of `compare_n_attributes`: `n_attributes`, `criterion`, `table` (one row per candidate) and `q_matrices`.

## Classical item analysis

Functions of [flexpyctt](https://pypi.org/project/flexpyctt/), re-exported as they are; they use no model. `data` is a pandas DataFrame or a NumPy array (persons x items). The formulas are in the docstrings.

### `item_analysis`

```text
item_analysis(data, *, correlation="pearson", missing="pairwise")
```

Difficulty and item-total and item-rest correlations of every item; a DataFrame.

### `coefficient_alpha`

```text
coefficient_alpha(data, *, missing="pairwise", confidence_level=0.95)
```

Coefficient alpha with Feldt's interval; an [`AlphaResult`](#alpharesult).

### `coefficient_omega`

```text
coefficient_omega(data, *, correlation="pearson")
```

McDonald's omega total from a one-factor model; an [`OmegaResult`](#omegaresult).

### `score_responses`

```text
score_responses(data, *, key, missing="incorrect")
```

0/1 scores of chosen options against the answer key `key`; a DataFrame.

### `distractor_analysis`

```text
distractor_analysis(data, *, key, n_groups=3)
```

How often every option is chosen, overall and by total-score group; a DataFrame.

### `mantel_haenszel`

```text
mantel_haenszel(data, *, group, focal, items=None, anchor_items=None, matching=None,
    purify=False, max_iter=10, p_adjust="none", alpha=0.05, continuity_correction=True,
    classification="ets")
```

Mantel-Haenszel DIF for 0/1 items and two groups; a [`DIFResult`](#difresult).

### `logistic_dif`

```text
logistic_dif(data, *, group, focal, items=None, anchor_items=None, matching=None,
    purify=False, max_iter=10, p_adjust="none", alpha=0.05, kind="both",
    test="likelihood_ratio")
```

Logistic-regression DIF for 0/1 items and two groups; a [`DIFResult`](#difresult).

### `AlphaResult`

Result of `coefficient_alpha`: `alpha`, `standardized_alpha`, `confidence_interval` and `if_deleted`.

### `OmegaResult`

Result of `coefficient_omega`: `omega`, `loadings` and `uniquenesses`.

### `DIFResult`

Result of `mantel_haenszel` and `logistic_dif`: `table` (one row per item), `anchor_items` and `converged`.

## Nonparametric classification

### `classify`

```text
classify(data, *, q_matrix, method=NPC(), seed=0, item_names=None)
```

Assign every person to the attribute pattern with the closest ideal responses.

| Argument | Description |
|---|---|
| `q_matrix` | Q-matrix; for `MCNPC` one row per (item, option). |
| `method` | `NPC()` (default), `GNPC()` or `MCNPC()`. |
| `seed` | Seed of the draws among tied patterns. |

### `NPC`

```text
NPC(gate="and", distance="hamming", guess_weight=1.0, slip_weight=1.0)
```

Distance to the ideal responses of the DINA or DINO model (Chiu & Douglas, 2013).

| Argument | Description |
|---|---|
| `gate` | `"and"` (DINA) or `"or"` (DINO). |
| `distance` | `"hamming"` or `"weighted_hamming"`. |
| `guess_weight`, `slip_weight` | Weights of the two kinds of disagreement (penalised distance). |

### `GNPC`

```text
GNPC(start=NPC(), tol=0.0, max_iter=1000)
```

Ideal responses of partial mastery estimated from the data (Chiu, Sun & Bian, 2018).

| Argument | Description |
|---|---|
| `start` | Starting classification: `NPC` settings or `"proportional"`. |
| `tol`, `max_iter` | Stop when at most this proportion of persons changes class; iteration limit. |

### `MCNPC`

```text
MCNPC(keys=None)
```

Multiple-choice items with coded distractors (Wang, Chiu & Köhn, 2023).

| Argument | Description |
|---|---|
| `keys` | Key of the items; needed where no option's q-vector contains all others. |

### `NPCResult`

Result of `classify` with `NPC`.

| Attribute or method | Description |
|---|---|
| `patterns`, `classes` | Pattern of every person, as a 0/1 table and as a label. |
| `distances` | Distance of every person to every pattern. |
| `n_tied` | Patterns at the smallest distance; above 1 the class was drawn. |
| `ideal_responses`, `item_weights` | Ideal responses (patterns x items) and weights of the items. |

### `GNPCResult`

As `NPCResult` without `item_weights`, with the estimated `ideal_responses`, `history`, `n_iter` and `converged`.

### `MCNPCResult`

As `NPCResult`, with `keys`. `ideal_responses` holds the ideal option (NaN: any non-coded option).

## Simulation and data sets

### `simulate`

```text
simulate(spec, n_persons, *, guessing=0.2, slip=0.2, class_probs=None,
    transition_probs=None, seed=None)
```

Simulate responses. Persons without the required attributes succeed with probability `guessing`, those with all of them with `1 - slip`, and partial mastery lies between.

| Argument | Description |
|---|---|
| `spec` | Model. Multiple-group, mixture, multilevel and MC-rDINA models are refused. |
| `n_persons` | Number of persons. |
| `guessing`, `slip` | One value, or one per row of the Q-matrix. |
| `class_probs` | Class proportions, or one row per person; default: uniform. The attribute distribution of `spec` is not used. |
| `transition_probs` | Transition matrices of a longitudinal model. |
| `seed` | Seed or NumPy generator. |

### `SimulatedData`

Result of `simulate`.

| Attribute or method | Description |
|---|---|
| `responses` | Responses, persons x items. |
| `attributes` | True attribute patterns. |
| `parameters`, `item_class_probs`, `class_probs`, `transition_probs` | Generating values. |

### `flexpydcm.datasets`

`load_ecpe()` and `load_fraction_subtraction()` return a `Dataset` with `responses` and `q_matrix`; see the [examples](examples.md).

## Plotting

`flexpydcm.plotting` (needs `pip install "flexpydcm[plot]"`). Every function takes a result (or a
table of one), accepts `ax=` and returns a matplotlib `Axes`; matplotlib is imported when a function
is called. The numbers are those of the result's tables. The docstrings give the other arguments.

| Function | Figure | Numbers from |
|---|---|---|
| `plot_item_probabilities(res, item)` | Success probability per reduced pattern; error bars (1 posterior sd) for VB only | `item_probabilities` |
| `plot_classes(res)`, `plot_attributes(res)` | Class proportions, attribute prevalences; groups and time points side by side | `classes`, `attributes` |
| `plot_profile(res, data, persons=...)` | Mastery probabilities of persons | `score()` or `scores` |
| `plot_item_pair_fit(res, data)` | Heat map of the pair residuals z | `item_pair_fit()` |
| `plot_dif(res, item)` | Probabilities per group, or their differences (`kind="difference"`); the item must be free across groups | `item_probabilities` |
| `plot_dif_effects(result, items=None)` | DIF effect sizes per item: signed (bars) and unsigned (diamonds) differences for each focal group; `level="test"` for the test score | `dif_effect_sizes()` |
| `plot_q_validation(validation, item)` | Mesa plot of the PVAF | `validate_q_matrix()` |
| `plot_transitions(res)` | Transition matrix of a longitudinal model | `transitions`, `attribute_transitions` |
| `plot_history(res)` | Log-likelihood or ELBO by iteration | `history` |
| `plot_parameter_ellipses(res, x, y)` | Joint sampling ellipses of two item parameters | `free_parameters`, `vcov` |

## Errors and warnings

In `flexpydcm.errors`.

### `FlexpydcmError`

Base class of the errors.

### `SpecificationError`

The model, the data or the settings are inconsistent (also a `ValueError`).

### `UnsupportedResultError`

A method or attribute of [`FitResult`](#fitresult) that the result of another method or model does not have, such as `m2()` on a [`VBFitResult`](#vbfitresult) (also a `SpecificationError` and an `AttributeError`, so `hasattr()` is `False`).

### `PrecisionError`

`jax_enable_x64` is off (also a `RuntimeError`).

### `MissingDependencyError`

An optional dependency is not installed: matplotlib for the figures, ArviZ for `to_inference_data()` (also an `ImportError`). [`flexpydcm.experimental`](#experimental) exports the same class.

### `FlexpydcmWarning`

Base class of the warnings.

### `ConvergenceWarning`

The estimation stopped at `max_iter`.

### `IdentificationWarning`

Some parameters seem not to be identified, or diverge. Parameters that are not identified have no standard errors (NaN), and their rows and columns of `vcov` are 0. Not checked with `se=None` or `VB`; see [`check_identifiability`](#check_identifiability).

## Experimental

In `flexpydcm.experimental`. The interface may change without a deprecation period, and every call
emits an `ExperimentalWarning`.

### `fit_gibbs`

Draw from the posterior of a DINA, DINO, G-DINA, LLM, MC-DINA or MC-rDINA model by Gibbs sampling (see the
[guide](guide.md#18-gibbs-sampling-experimental)). Returns a [`GibbsResult`](#gibbsresult).

```text
fit_gibbs(spec, data, *, key, n_chains=4, n_warmup=1000, n_draws=1000, thin=1,
    priors=None, item_names=None, store_classes=False, relabel=False,
    polya_gamma="approximate", progress=False)
```

| Argument | Description |
|---|---|
| `spec` | `Model` with `DINA`, `DINO` and `GDINA` (identity link) items, or with `LLM` and `GDINA` (logit link) items, or an MC-DINA or MC-rDINA model (`Model.mc_dina`, `Model.mc_rdina`), and the `Saturated` or `HigherOrder` distribution. Models with binary items may be longitudinal, also with restricted transitions. `GDINA(monotone=True)` and `LLM(monotone=True)` constrain the draws to be monotone. |
| `data` | 0/1 responses, or the option codes of a multiple-choice model. |
| `key` | JAX random key, for example `jax.random.key(0)`. |
| `n_chains` | Number of chains, run together from random starts. |
| `n_warmup` | Sweeps discarded at the start of every chain. |
| `n_draws` | Draws kept per chain. |
| `thin` | Sweeps per kept draw. |
| `priors` | [`GibbsPriors`](#gibbspriors); by default uniform, and `NormalPrior(0, 2)` on the logit scale. |
| `item_names` | Column names of an array. |
| `store_classes` | Keep the draws of the class of every person. |
| `relabel` | Redraw the labels of the classes in every sweep, so that the chains travel between modes with other labels. For MC-DINA models and for `GDINA` items with the identity link and `monotone=False`; at most 4 attributes; not for longitudinal and higher-order models. |
| `polya_gamma` | How the Pólya-Gamma variables of items on the logit scale and MC-rDINA models are drawn: `"approximate"` (default), their sum over the persons of a class at once, in a time that hardly depends on the number of persons, or `"exact"`, one per response without approximation. No effect on other models. |
| `progress` | Show a status line. |

### `GibbsPriors`

The priors of `fit_gibbs`: `guessing` and `slip` (`BetaPrior`, before the truncation to
`guessing < 1 - slip`), `success` (`BetaPrior` on every success probability of the G-DINA items
with the identity link), `intercept` and `effects` (`NormalPrior` on the coefficients of the items on
the logit scale, and on the utilities `b` and `d` of an MC-rDINA item), `options` (`DirichletPrior` on the option probabilities in every group of an
MC-DINA item), `class_probs` (`DirichletPrior`; of a longitudinal model, at the first time point),
`transitions` (`DirichletPrior` on every row of the transition matrices of a longitudinal model, over
the classes that can be reached), `learning` and `forgetting` (`BetaPrior` on the probabilities
that an attribute is learned and forgotten, with `transitions="independent"`), and
`attribute_intercepts` and `attribute_slopes` (`NormalPrior` on the parameters of a higher-order
model; the slopes are truncated to positive values).

### `GibbsResult`

| Attribute or method | Description |
|---|---|
| `summary()` | Mean, sd, 2.5%, 50% and 97.5% quantiles, Monte Carlo error, R-hat and effective sample sizes of every parameter. |
| `draws` | Draws (chains x draws x ...) of `guessing` and `slip` or, with G-DINA or LLM items, `success_probs`; `item_params`, the coefficients of the items on the logit scale; `option_probs` for an MC-DINA model, and with the utilities as `item_params` for an MC-rDINA model; `class_probs` and `attribute_probs`. A longitudinal model has `initial_probs` and `transition_probs` (time points - 1 x classes x classes) instead of `class_probs`, and `attribute_probs` per time point; with `transitions="independent"` also `learning_probs` and `forgetting_probs` (time points - 1 x attributes). A higher-order model also has `attribute_intercepts` and, unless they are fixed, `attribute_slopes`. |
| `group_labels` | For `success_probs`, the patterns of the required attributes of every item (`"0"` and `"1"`, the ideal response, for DINA and DINO items); for `option_probs`, the options coded for every group. |
| `option_codes` | For `option_probs`, the response codes of the options of every item. |
| `param_names` | For `item_params`, the names of the coefficients of every item. |
| `profiles(method="EAP")` | Mastery probabilities of the persons, or the most probable pattern (`"MAP"`). |
| `posterior` | Posterior class probabilities, persons x classes (longitudinal: persons x time points x classes). |
| `loglik` | Marginal log-likelihood of every draw. |
| `classes` | Class of every person in every draw, with `store_classes=True`. |
| `label_switching()` | Classes that change their meaning along a chain (`within`) or between chains (`between`); `chains` has a row per chain (longitudinal with `invariant=False`: per chain and time point), `permutations` the matching of every draw. Not for multiple-choice models. |
| `posterior_predictive_check(data, *, key, n_replicates=500, item_names=None)` | Observed fit statistics against data sets drawn from the posterior: the tables `items` and `pairs`, and the `overall` p-values. For a longitudinal model the items are the data columns of all time points. Not for multiple-choice models. |
| `to_inference_data()` | Convert to ArviZ (extra `flexpydcm[arviz]`). |

### `LabelSwitching`

Result of `GibbsResult.label_switching()`.

| Attribute | Description |
|---|---|
| `within` | Whether more than 5% of the draws of a chain have other labels than the rest. |
| `between` | Whether the most frequent labels differ between the chains. |
| `chains` | One row per chain (longitudinal with `invariant=False`: per chain and time point): `labels`, how its labels differ from the most frequent ones, `n_switches` and `share_switched`. |
| `permutations` | For every draw and class, the class that it corresponds to under the most frequent labels. |

### `PosteriorPredictiveCheck`

Result of `GibbsResult.posterior_predictive_check()`. A `ppp` is the share of the replicates in which the
statistic is at least the observed one; it is about 0.5 under a well fitting model.

| Attribute | Description |
|---|---|
| `items`, `pairs` | Statistics of the items and of the item pairs, observed and replicated, with their `ppp`. |
| `overall` | `ppp` of the statistics of the whole test. |
| `n_replicates` | Number of data sets drawn. |

### `fit_mc_sdt_gibbs`

Draw from the posterior of the MC-SDT model by Gibbs sampling, with the priors of
[`fit_mc_sdt`](#fit_mc_sdt) (see the [guide](guide.md#18-gibbs-sampling-experimental)). Returns an
[`MCSDTGibbsResult`](#mcsdtgibbsresult).

```text
fit_mc_sdt_gibbs(data, *, keys, key, options=None, n_chains=4, n_warmup=1000, n_draws=1000,
    thin=1, intercept_prior=None, discrimination_prior=None, ability_prior=None, monotone=True,
    store_abilities=False, polya_gamma="approximate", progress=False)
```

| Argument | Description |
|---|---|
| `data`, `keys`, `options` | As for [`fit_mc_sdt`](#fit_mc_sdt). |
| `key`, `n_chains`, `n_warmup`, `n_draws`, `thin`, `polya_gamma`, `progress` | As for [`fit_gibbs`](#fit_gibbs). |
| `intercept_prior`, `discrimination_prior` | `NormalPrior` on `b` and `d`; default `NormalPrior(0, 2)`. |
| `ability_prior` | `BetaPrior` on `lambda`; default `BetaPrior(1, 1)`. The estimates of `d` depend on it, whatever the number of persons. |
| `monotone` | Truncate the prior of every `d` to positive values. Without it, exchanging "knows" and "does not know" for all items fits equally well. |
| `store_abilities` | Keep the draws of `lambda` of every person. |

### `MCSDTGibbsResult`

| Attribute or method | Description |
|---|---|
| `summary()` | As for [`GibbsResult`](#gibbsresult), for `item_params` and `option_probs`. |
| `draws` | Draws (chains x draws x ...) of `item_params` (items x parameters) and `option_probs` (items x does not know, knows x options); with `store_abilities=True` also `abilities`. |
| `param_names` | Names of the parameters of every item: `intercept:h` for the distractor with code `h`, and `discrimination`. |
| `options` | Option codes in stick-breaking order. |
| `abilities` | Posterior `mean` and `sd` of `lambda` per person. |
| `knowledge` | Probability that a person knows the answer; persons x items. |
| `loglik` | Marginal log-likelihood of every draw. |
| `to_inference_data()` | Convert to ArviZ (extra `flexpydcm[arviz]`). |

### `estimate_q_matrix_gibbs`

Draw the Q-matrix of a DINA or DINO model from its posterior by Gibbs sampling, together with the other
parameters (see the [guide](guide.md#18-gibbs-sampling-experimental)). Returns a
[`QMatrixGibbsResult`](#qmatrixgibbsresult).

```text
estimate_q_matrix_gibbs(data, *, n_attributes, key, item_model=None, constraint="strict",
    initial_q=None, n_chains=4, n_warmup=1000, n_draws=1000, thin=1, guessing_prior=None,
    slip_prior=None, class_prior=None, item_names=None, attribute_names=None, progress=False)
```

| Argument | Description |
|---|---|
| `data`, `n_attributes`, `item_names`, `attribute_names` | As for [`estimate_q_matrix`](#estimate_q_matrix). |
| `key`, `n_chains`, `n_warmup`, `n_draws`, `thin`, `progress` | As for [`fit_gibbs`](#fit_gibbs). |
| `item_model` | `DINA()` (default) or `DINO()`, for all items. |
| `constraint` | The permitted Q-matrices: `"strict"` (default), all for which the model is strictly identifiable, or `"two_identities"`, the smaller set of Chen et al. (2018). |
| `initial_q` | Permitted Q-matrix at which all chains start. Default: random, different in every chain. |
| `guessing_prior`, `slip_prior` | `BetaPrior` on guessing and slip before the truncation to `guessing < 1 - slip`; default uniform. |
| `class_prior` | `DirichletPrior` on the class proportions; default `DirichletPrior(1)`. |

### `QMatrixGibbsResult`

The order of the attributes is arbitrary. All draws have the attributes in the order that agrees best with
`q_matrix`.

| Attribute or method | Description |
|---|---|
| `q_matrix` | Posterior mode: the Q-matrix drawn most often, whatever the order of its columns. |
| `q_matrix_prob` | Share of the draws with this Q-matrix. |
| `q_probs` | Probability that the item requires the attribute; items x attributes. |
| `attribute_probs` | Probability that the person has the attribute, averaged over the draws; persons x attributes. |
| `draws` | Draws (chains x draws x ...) of `q_matrix` (items x attributes), `guessing`, `slip` and `class_probs`. |
| `summary()` | As for [`GibbsResult`](#gibbsresult), for `guessing`, `slip`, `n_required` (number of attributes that the item requires), `loglik` and `class_probs`. |
| `loglik` | Marginal log-likelihood of every draw. |
| `to_inference_data()` | Convert to ArviZ (extra `flexpydcm[arviz]`). |

### `estimate_general_q_matrix_gibbs`

Draw the Q-matrix of a saturated probit model from its posterior by Gibbs sampling, together with the
other parameters (see the [guide](guide.md#18-gibbs-sampling-experimental)). Returns a
[`GeneralQMatrixGibbsResult`](#generalqmatrixgibbsresult).

```text
estimate_general_q_matrix_gibbs(data, *, n_attributes, key, n_chains=4, n_warmup=2000,
    n_draws=2000, thin=1, effect_prior=None, inclusion_prior=None, class_prior=None, item_names=None,
    attribute_names=None, progress=False)
```

| Argument | Description |
|---|---|
| `data`, `n_attributes`, `item_names`, `attribute_names` | As for [`estimate_q_matrix`](#estimate_q_matrix). |
| `key`, `n_chains`, `n_warmup`, `n_draws`, `thin`, `progress` | As for [`fit_gibbs`](#fit_gibbs). |
| `effect_prior` | `NormalPrior` with mean 0 on the intercepts and the active effects, on the probit scale; default `NormalPrior(0, 2)`. |
| `inclusion_prior` | `BetaPrior` on the probability that an effect is active; default uniform. |
| `class_prior` | `DirichletPrior` on the class proportions; default `DirichletPrior(1)`. |

### `GeneralQMatrixGibbsResult`

The order of the attributes is arbitrary, as in [`QMatrixGibbsResult`](#qmatrixgibbsresult), whose
`q_matrix_prob`, `q_probs`, `attribute_probs`, `loglik` and `to_inference_data()` this result has too.

| Attribute or method | Description |
|---|---|
| `q_matrix` | Posterior mode. An item requires the attributes in its active effects. |
| `effect_probs` | Probability that the effect is active; items x sets of attributes. |
| `threshold_q_matrix(cutoff=0.5)` | Q-matrix from the size of the effects: for every item the attributes whose effects, summed over the posterior means, exceed `cutoff` times the largest sum. |
| `draws` | Draws (chains x draws x ...) of `q_matrix`, `item_params` (intercept and effects), `inclusion_prob` and `class_probs`. |
| `summary()` | As for [`GibbsResult`](#gibbsresult), for `prob_none` and `prob_all` (success probability with no and with all attributes), `n_required`, `inclusion_prob`, `loglik`, `class_probs` and `item_params`. |

### `flexpydcm.experimental.diagnostics`

Convergence diagnostics of one quantity (Vehtari et al., 2021), also importable from
`flexpydcm.experimental`. Every function takes the draws as an array (chains x draws) and returns a
number; `summary()` of the results reports them for every parameter.

| Function | Description |
|---|---|
| `rhat(draws)` | Rank-normalised split R-hat, the larger of the values for the draws and the folded draws. Values above 1.01 suggest that the chains have not mixed. |
| `rhat_basic(draws)` | Split R-hat of the draws themselves. |
| `ess_bulk(draws)`, `ess_tail(draws)` | Effective sample sizes for the centre and for the 5% and 95% quantiles. |
| `ess_basic(draws)` | Effective sample size for the posterior mean. |
| `mcse_mean(draws)`, `mcse_sd(draws)` | Monte Carlo standard errors of the posterior mean and standard deviation. |

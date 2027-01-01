# Features

English | [日本語](https://takuizum.github.io/flexpydcm/ja/features/)

What flexpydcm can do, by topic, with the limits of each feature. The [user guide](guide.md) shows
how to use them, the [API reference](reference.md) lists the arguments, and
[accuracy and validation](accuracy.md) says how each was checked.

## Overview: models and estimation methods

✓: available; —: not yet. Combinations have further limits, given in the sections below. Gibbs sampling
is [experimental](reference.md#experimental).

| Model | EM | Variational Bayes | Gibbs sampling |
|---|:-:|:-:|:-:|
| G-DINA, DINA, DINO | ✓ | ✓ | ✓ |
| LLM | ✓ | ✓ | ✓ |
| ACDM, RRUM | ✓ | — | — |
| Your own item models | ✓ | ✓ (additive: logit link only) | — |
| Monotone items | ✓ (not LLM) | — | ✓ |
| Fixed and equal parameters | ✓ | — | — |
| Polytomous attributes | ✓ | — | — |
| Sequential model | ✓ | — | — |
| MC-DINA | ✓ | ✓ | ✓ |
| MC-rDINA, MC-SDT | — | ✓ | ✓ |
| Longitudinal model | ✓ | ✓ (G-DINA, DINA, DINO) | ✓ |
| Attribute hierarchy | ✓ | ✓ | ✓ |
| Higher-order distribution | ✓ | — | ✓ |
| Other structured attribute distributions | ✓ | — | — |
| Multiple groups | ✓ | ✓ (G-DINA, DINA, DINO) | — |
| Covariates, mixture and multilevel models | ✓ | — | — |
| Sampling weights | ✓ | — | — |

## Models

### Item models

`GDINA` (identity / logit / log link), `DINA`, `DINO`, `ACDM`, `LLM`, `RRUM`, `GDM`, `SPCDM` and
`FAM` (identity / logit / log link).

Your own item models: a subclass of `ItemModel` with one of the four structures (saturated,
conjunctive, disjunctive, additive) and one of the three links. It has no reference in R; tests
check that subclasses which repeat the definitions of DINA and G-DINA give the results of the
built-in models in estimation, standard errors, scoring, model fit, diagnostics, sampling weights,
DIF screening and linking by common items. A fit with them cannot be saved with `to_json()`. New
response functions cannot be added.

### Fixed and equal parameters

Fixed item parameters (`Model.fix`) and parameters equal across items (`Model.equal_across_items`),
EM only; the items connected by such constraints are estimated jointly.

Not yet available with VB, for the same item as `free_across_groups`, or for `item_model_tests`, `dif` and
`validate_q_matrix`.

### Parameter table

`Model.parameter_table()` lists the fixed values, equal parameters, item priors and starting values,
one row per parameter, to edit with pandas and pass to `fit(..., table=...)`.
`FitResult.parameter_table()` has the estimates as values, e.g. to fix the items of an item bank.

The table expresses what `Model.fix`, `Model.equal_across_items`, `EM(item_prior=...)` and
`EM(init=...)` do, with the same limits. EM only; not with covariates, multilevel or longitudinal
models. The latent distribution takes starting values only.

### Monotone items

Monotone items (`monotone=True` for `GDINA`, `SPCDM`, `DINA` and `DINO`), EM and Gibbs sampling (see
[estimation methods](#estimation-methods)) only: the M-step of EM is the isotonic regression of the
success proportions on the order of the attribute patterns, the exact maximum under the order.
G-DINA items with at most 4 required attributes. With polytomous attributes the order is that of the
indicators of the required levels (pG-DINA) or of the levels (`SPCDM`; for example two required
attributes with up to 5 levels, not three with 3 levels). The standard errors ignore the order restrictions
(as for unconstrained items). The constrained likelihood can have several local maxima.
`LLM(monotone=True)`, whose main effects are not negative, works with Gibbs sampling only.

### Polytomous attributes

Polytomous attributes (`attribute_levels`): pG-DINA for the G-DINA family (the indicators of the
required levels), `SPCDM`, the saturated polytomous-attribute CDM (sp-CDM; an effect for every level
and every combination of levels of the required attributes; on binary attributes the G-DINA model),
`FAM`, its main effects only (the fA-M with the identity link, the logit sp-CDM without interactions
with the logit link, the RUM-PA with the log link; on binary attributes the ACDM, LLM and RRUM),
optionally with the required level as a maximum (`required_level="maximum"`, max-fA-M) or a minimum
(`"minimum"`, min-fA-M), and `GDM`, the 2PL-type general diagnostic model with equally spaced
levels, optionally capped at the required level (`GDM(required_level="maximum")`, the GDM-PA: logit
P = delta_0 + sum_k delta_k min(q_jk, alpha_k)). On data that identify the classes poorly (few items
per attribute and level) the sp-CDM's likelihood can have several maxima; try several starts
(`EM(n_starts=...)`). EM with the saturated distribution or the higher-order model (`HigherOrder`,
with adjacent-category logits for every polytomous attribute; Zhan, Wang & Li, 2020).
Attribute hierarchies (`with_hierarchy`) relate levels: `("A1>=2", "A2")` permits level 1 of A2 only
from level 2 of A1, and a name alone means level 1 or higher. Multiple groups (`with_groups`,
`free_across_groups`) and monotone items work as for binary attributes, and so do item fit
(`item_fit()`, `item_pair_fit()`) and the DIF tests (`dif()`, `dif_screen()`).

`item_model_tests()` tests reduced models of pG-DINA items (DINA, DINO, ACDM, LLM and RRUM of the
indicators of the required levels) and of `SPCDM` items (by default the pG-DINA and the fA-M with the
three links; any other special case such as `GDM` on request), also with multiple groups and
hierarchies.

Not yet available with VB, other latent distributions, fixed or equal parameters, polytomous or
longitudinal responses, or with `m2`, `person_fit`, `classification_accuracy` and
`validate_q_matrix`.

### Polytomous responses

Polytomous responses with the sequential model (`Model.sequential`): every step is a binary item
model (G-DINA, DINA, ACDM, ...) answered by those who passed the previous step. EM only.
`item_model_tests()` tests every step that requires two or more attributes, `validate_q_matrix()`
validates the q-vector of every step (PVAF and stepwise Wald) and `m2()` reports the
limited-information fit of the item scores. In a multiple-group model an item can be freed across
groups with all its steps (`free_across_groups`), and `dif()` tests an item once over its steps.
`item_fit()`, `item_pair_fit()` and `person_fit()` work for a single population without covariates;
missing responses are allowed. `person_fit()` reports `lz` only, not the appropriateness tests.
Item fit does not take sampling weights.

Not yet available with fixed or equal parameters.

### MC-DINA model

Multiple-choice responses with the MC-DINA model (`Model.mc_dina`): every group of attribute
patterns (by the options whose q-vectors they match) has its own option probabilities. Estimated
through the sequential form of the option probabilities, by EM (standard errors of the option
probabilities by the delta method) or by VB with a Dirichlet prior on the option probabilities of
every group (`VB(option_prior=...)`; Yamaguchi, 2020).

`classification_accuracy()` and `reliability()` work for EM and VB fits, and `wald()`, `lr_test()` and
`compare_fits()` for EM fits. The diagnostics of binary responses are not available and raise an error:
`m2`, `item_fit`, `item_pair_fit`, `person_fit`, `discrimination`, `item_model_tests`, `dif`,
`validate_q_matrix`, `lagrange`, `bootstrap` and `profile_ci`. Nor are fixed or equal parameters and
items freed across groups yet.

### MC-rDINA model

The MC-rDINA model (`Model.mc_rdina`; DeCarlo, 2025) for items whose distractors are not coded to
attributes: the key is the reference option, and every distractor has an intercept `b` and an effect
`d` of the key's attributes (free per distractor, or equal for all, per item). The options are
chosen by stick-breaking (key first or in presentation order) on the differences of the utilities of
consecutive options, so that Pólya-Gamma augmentation gives closed-form updates and normal
posteriors of the parameters (VB, and experimentally Gibbs sampling). This gives the same option probabilities as DeCarlo's
softmax form in the allowed settings: free effects (any order; the likelihood of the MC-DINA model,
with `b` and `d` in other coordinates than DeCarlo's) and equal effects with the key first (the same
`d`). Coded distractors, groups of effects and equal effects with the key not first would make the
two forms different restrictions, so they are refused. Monotonicity is reported (`monotonicity`),
not enforced.

`classification_accuracy()` and `reliability()` are available; the diagnostics of binary responses are
not. Not yet available with EM, multiple groups or `simulate`. Of the
structured attribute distributions only `HigherOrder` is available, with Gibbs sampling.

### MC-SDT model

The multiple-choice signal detection model (`fit_mc_sdt`; DeCarlo, 2021): a person knows the answer
to an item with a probability `lambda` of their own (Beta prior), and knowing it raises the key's
utility by `d`. Estimated by stick-breaking with the key first and Pólya-Gamma augmentation
(Itamiya, 2026), with normal posteriors of `b` and `d`, either with `lambda` integrated out
(`inference="collapsed"`, the default; the leave-one-out Pólya urn of Teh et al., 2006, with the
zeroth-order approximation) or with a Beta factor for it (`"mean_field"`, whose bound never
decreases). The mean-field factorization of `lambda` and the knowledge states overstates `d`
markedly; the collapsed updates overstate it less, but still clearly, and the bias of both grows as
the test gets shorter, so `d` should be read with this bias in mind, above all with few items. Mean
bias of `d` on simulated data (1500 persons, items of 4 options, true `d` between 1.5 and 3, 5 data
sets each; `benchmarks/simulate_mc_sdt_bias.py`):

| Items | `"collapsed"` | `"mean_field"` |
|---:|---:|---:|
| 8 | 1.13 | 3.71 |
| 15 | 0.94 | 2.58 |
| 30 | 0.70 | 1.64 |
| 60 | 0.48 | 0.99 |

`flexpydcm.experimental.fit_mc_sdt_gibbs()` (experimental) draws from the exact posterior of the same
model by Gibbs sampling. The posterior itself depends on the prior of `lambda`: the size of `d` is
inferred from how strongly the answers to different items go together, and that also depends on how
much `lambda` varies between persons. The prior is the distribution of `lambda` in the population, so
its influence does not shrink with more persons, nor, up to 30 items, with more items. Mean bias of the
posterior means of `d` on the first three rows of the simulated data above, where `lambda` was drawn
from Beta(2, 2) (`--gibbs`):

| Items | Prior Beta(1, 1), the default | Prior Beta(2, 2), the true distribution |
|---:|---:|---:|
| 8 | -0.63 | -0.06 |
| 15 | -0.57 | 0.04 |
| 30 | -0.58 | 0.01 |

So compare several values of `ability_prior` before reading the size of `d`. The distribution of
`lambda` is not estimated.

### Longitudinal data

Longitudinal data with the hidden Markov DCM (`Model.longitudinal`): initial class proportions and a
transition matrix per pair of consecutive time points, estimated by EM with the forward-backward
algorithm (with standard errors of the item parameters) or by VB with Dirichlet priors on the
initial proportions and on every transition row (`VB(transition_prior=...)`; Yamaguchi & Martinez,
2024; `GDINA`, `DINA` and `DINO` items); item parameters invariant across time or per time point;
persons may miss time points. The transitions can be restricted (EM and Gibbs sampling): no forgetting of chosen
attributes (structural zeros), attributes that change independently (a learning and a forgetting
probability per attribute) and time-homogeneous transitions, in any combination, all with
closed-form M-steps and standard errors.

Not yet available with multiple groups, attribute hierarchies, fixed or equal parameters, or the
cross-sectional diagnostics.

## Attribute distribution and groups

### Structural models

`Saturated` (default), `Independent`, `LogLinear`, `HigherOrder` (slopes free / equal / fixed; also
for polytomous attributes), `Tetrachoric` (attributes as dichotomised normal variables, Hartz, 2002;
Templin et al., 2008: an unstructured correlation matrix for 2 to 5 attributes, computed by
Plackett's identity with Gauss-Legendre rules, or one factor; thresholds, correlations and loadings
with delta-method standard errors), `BayesNet` (a DAG of the attributes with unrestricted
conditional probability tables, a soft hierarchy; closed-form M-step; combined with a hierarchy,
every prerequisite must be a parent). Attribute hierarchies (restricting the permitted patterns) via
`Model.with_hierarchy` combine with any of them. Item parameters that only forbidden patterns use
are not identified and are left out (they are not counted in `n_params`).

- `VB` supports `Saturated` only (with or without a hierarchy)

### Covariates

Covariates in the structural model with `Model.with_covariates` and `fit(...,
covariates=DataFrame)`: every person's class proportions depend on numeric covariates (Dayton &
Macready, 1988; Bandeen-Roche et al., 1997). With `Saturated` a multinomial logit against the
pattern of no mastered attribute; with `Independent` / `LogLinear` the main effects are linear in
the covariates and the interactions are not; with `HigherOrder` a latent regression of the ability,
θ_i ~ N(x_i'γ, 1), without intercept, the quadrature grid moving to every person's mean (when the
covariates act on the attributes in opposite directions, the slopes go to 0 and γ diverges, and
`fit` warns). EM with standard errors (`hessian` / `opg` / `sandwich`); `score()` and
`prior_class_probs()` take the covariates.

Not yet available with groups, attribute hierarchies, polytomous attributes, longitudinal or
multilevel models or `VB`; the fit, classification accuracy, item-model, person-fit and Q-matrix
diagnostics, which assume proportions shared by all persons, raise an error. Covariates are not
standardised, and categorical ones must be coded as numbers.

### Multiple groups

A latent distribution per group with `Model.with_groups`, and group-specific item parameters with
`free_across_groups` (George & Robitzsch, 2014), by EM or by `VB` (`GDINA`, `DINA` and `DINO` items
with the saturated distribution; not compared with a reference implementation, see
[accuracy and validation](accuracy.md)). `item_model_tests()` (EM) tests a shared item with the
information of all groups, and a freed item once: the reduced model holds in every group. Fit and
classification accuracy are for a single group only.

### Common items

Forms with common items are estimated together with `Model.with_groups`, or one after the other with
`fix_common_items()`, which fixes the common items at the values of an item bank (binary items).
`propagate_bank_uncertainty()` adds the sampling error of the bank to the standard errors of the new
form, also along a chain of forms (not for monotone items).
`screen_common_items()` compares the common items of two separate fits (item parameter drift): Wald
tests, the RMSD of the expected item scores, and a new fit without the flagged items. Not available for
MC-DINA and mixture models, covariates and polytomous attributes.

`link_abilities()` puts the ability of a `HigherOrder` model on the scale of another fit through the
intercepts and slopes of the attributes: minimum distance with a test of their invariance, Haebara and
Stocking-Lord, with standard errors. For binary and polytomous attributes without a hierarchy or
covariates; not for `Tetrachoric(structure="one_factor")`. The levels of the `GDM` are fixed numbers, so
it has no scale to link. `chain_ability_links()` follows such links along three or more forms or occasions, with the
covariance between neighbouring links.

`Model.with_common_ability` estimates the groups of a `HigherOrder` model on one ability scale instead:
the intercepts and slopes of the attributes are shared, and every group but the reference has its own
mean and standard deviation, with standard errors. EM only, for binary and polytomous attributes; not
with an attribute hierarchy. All attributes are shared: single ones cannot be freed.

### Total scores

`score_distribution()`: the distribution of the total score that a model implies, in the population and
in every latent class, for all or some of the items. Binary and sequential items, one or several groups,
EM and VB. Not available for multiple-choice, mixture, multilevel and longitudinal models, nor for VB
with normal priors on the logit scale (`LLM`, `VB(logit_prior="normal")`).

`equate_observed_scores()`: equipercentile equating of the total scores of two forms in the new, the
old or a synthetic population, and local equating within every latent class. Same models as
`score_distribution()`. No standard errors, smoothing or other kernels than the uniform one.

### Mixture models

Mixture models (`Model.with_mixture`): unobserved components with their own attribute distribution
(`Saturated`, `Independent`, `LogLinear` or `HigherOrder`) and, for the items freed with
`free_across_groups`, their own item parameters (von Davier, 2007, 2010). A model of the classes
(component, pattern), so the closed-form M-steps and standard errors carry over. EM only; not with
observed groups, multilevel models, covariates, longitudinal data, polytomous attributes or
responses, nor the fit diagnostics yet.

### Multilevel models

Multilevel models (`Model.with_clusters`): persons nested in clusters, every cluster in one of W
latent cluster classes with its own attribute distribution (any structural model) and item
parameters shared (Vermunt, 2003). EM with a two-level E-step; standard errors treat the clusters as
the independent units. EM only; not with groups, longitudinal data, polytomous attributes or
responses, fixed or equal item parameters, nor the fit diagnostics yet. The saturated distribution
within the cluster classes is checked against R glca.

## Estimation and scoring

### Estimation methods

- `EM`: marginal maximum likelihood. The covariance matrix (`res.vcov`) is the observed
  information from automatic differentiation (`se="hessian"`), the outer product of scores
  (`"opg"`) or the sandwich estimator (`"sandwich"`). Multi-start (`EM(n_starts=...,
  seed=...)`): random starting points run a short EM, the best continue to convergence and
  the highest maximum is kept (`res.starts`); a longitudinal model also draws every row of
  its transition matrices
- Parameters that are not locally identified get no standard errors and an `IdentificationWarning`
  (with any `se` but `None`): those that take part in a direction in which the log-likelihood of no
  person changes and its curvature is 0. Classes with a proportion near 0 can be missed (they keep a
  very large standard error) unless `EM(tol=...)` is small. A model can still be unidentified in other
  ways, such as exchanged classes
- SQUAREM acceleration of `EM`, on by default (Varadhan & Roland, 2008, scheme S3). It extrapolates
  the success probabilities and the class proportions themselves, not their logits or logarithms,
  and returns to the plain EM step when the log-likelihood falls, so the log-likelihood never
  decreases. Same convergence criterion as plain EM, and `max_iter` and `n_iter` count EM steps in both. On ECPE with G-DINA, 169 EM steps instead
  of 1181. Where the likelihood has several local maxima it can stop at another one than plain EM.
  Monotone items, mixture, multilevel and longitudinal models, and covariates still use plain EM;
  `EM(squarem=False)` uses it for every model
- Posterior modes in `EM`: `EM(item_prior=BetaPrior(a, b))` (one prior, or a mapping from items
  to priors) and `EM(class_prior=DirichletPrior(alpha))` give the posterior mode (MAP) instead
  of the maximum likelihood, with closed-form M-steps (shapes of at least 1). `loglik` stays the
  log-likelihood; the standard errors use the Hessian of the log posterior, and SQUAREM and the
  choice between several starts use the log posterior. Item priors are for G-DINA, DINA and DINO
  items without fixed or equal parameters, the class prior for the saturated distribution
- Sampling weights: `fit(..., weights=...)` maximises the weighted log-likelihood, with design-based
  standard errors from `se="sandwich"` (Binder, 1983). `EM` only, for every item model and structural
  model, multiple groups, mixtures, priors, `fixed_mastery`, SQUAREM and several starts; not yet with
  covariates, multilevel or longitudinal models, nor clusters and strata of the sampling design. Fit
  statistics, likelihood ratio tests and the bootstrap are refused for a weighted fit (see the
  [user guide](guide.md#sampling-weights))
- Starting values: `EM(init=res)` starts from an earlier fit of the same model
- Fixed mastery proportion: `EM(fixed_mastery={"A1": 0.4})` fixes the mastery proportion of one
  attribute, so that fits over a grid give its profile likelihood. Single group, saturated
  distribution and binary attributes; no standard errors (`se=None`)
- `item_prior`, `class_prior`, `init` and `fixed_mastery` can be combined with each other and with
  SQUAREM; not yet with covariates, multilevel or longitudinal models, and `item_prior`
  not with the MC-DINA model
- `VB`: mean-field variational Bayes (conjugate Beta / Dirichlet priors), for `GDINA`, `DINA`
  and `DINO` (also with multiple groups), for the MC-DINA model and for longitudinal models (where
  the class memberships of a person stay dependent across the time points); for the MC-rDINA model
  normal priors on the utilities with stick-breaking and Pólya-Gamma augmentation. `LLM` items, and with
  `VB(logit_prior="normal")` also `GDINA(link="logit")`, get normal priors on the logit scale, also by
  Pólya-Gamma augmentation (every item of the model with the logit link, binary attributes, a single
  group); not with `monotone=True`, fixed or equal parameters, longitudinal models or `track=True`.
  `ACDM` and `RRUM` are not available with VB
- Gibbs sampling (experimental): `flexpydcm.experimental.fit_gibbs()` for `DINA`, `DINO` and `GDINA`
  (identity link) items, which may be mixed, and for `LLM` and `GDINA` (logit link) items, and for
  the MC-DINA model, with the saturated distribution, optionally with an attribute hierarchy
  (Culpepper, 2015; Yamaguchi & Templin, 2022; Balamuta & Culpepper, 2022, with a known Q-matrix;
  Yamaguchi, 2020, for the model and priors of MC-DINA; Beta and Dirichlet priors, on the logit
  scale normal priors with Pólya-Gamma augmentation, with an approximate draw whose time hardly depends
  on the number of persons (the default) or a slower exact one, `polya_gamma="exact"`; `guessing < 1 - slip`, and the monotonicity
  constraint of G-DINA and LLM items with `monotone=True`, for G-DINA at most 4 required attributes). Posterior
  means, standard deviations, intervals, R-hat and effective sample sizes, conversion to ArviZ;
  detection of label switching and posterior predictive checks of the proportions correct and the
  item pairs, for longitudinal models also across time points (neither works for multiple-choice
  models); moves between the modes that differ in the labels of the classes with `relabel=True`
  (MC-DINA, and `GDINA` with the identity link and without the constraint, at most 4 attributes; not
  for longitudinal models). Longitudinal models with binary items (forward filtering, backward
  sampling; Carter & Kohn, 1994), with unrestricted transitions or without forgetting, with
  attributes that change independently, and homogeneous over time. The higher-order distribution
  (`HigherOrder`; de la Torre & Douglas, 2004), with positive slopes drawn by slice sampling (Neal,
  2003), without an attribute hierarchy. The MC-rDINA model (`Model.mc_rdina`; DeCarlo, 2025), with
  normal priors on the utilities, drawn by stick-breaking (Linderman, Johnson & Adams, 2015) and
  Pólya-Gamma augmentation. The MC-SDT model has its own function, `fit_mc_sdt_gibbs()` (see
  [MC-SDT model](#mc-sdt-model)), and so has the DINA or DINO model with an unknown Q-matrix (see
  [below](#estimation-gibbs-sampling)). Not yet for other item models, other attribute distributions, groups,
  mixtures, covariates, fixed or equal parameters, polytomous attributes, or sequential models. The
  draws for the DINA model agree with those of R dina; the others are not compared with another
  implementation (see [accuracy and validation](accuracy.md))
- Monitoring a long fit: `fit(..., progress=True)` rewrites one status line on `stderr`
  (iteration, log-likelihood or ELBO, largest change; only the summary lines off a terminal,
  and `FLEXPYDCM_PROGRESS=0` silences it). `fit(..., verbose=1)` logs one record per stage
  and `verbose=2` one per iteration and per start, through the `flexpydcm` logger. Neither
  changes the estimates

### Bootstrap

`FitResult.bootstrap()` with standard errors and percentile intervals (Efron & Tibshirani, 1993) of
the item parameters, class proportions and attribute prevalences, by resampling persons
(nonparametric) or simulating from the fitted model (parametric). Multiple groups, sequential
models, polytomous attributes, the structural models without covariates, monotone, fixed or equal
parameters, and the priors and fixed mastery proportion of `EM` are supported. Not for
`VB`, covariates, mixtures, MC-DINA, longitudinal or multilevel models, nor when the labels of two
attributes are interchangeable (the same items require them). The parameters of a structural model are not in the result, and there are no
bootstrap p-values of fit statistics. At the boundary of the parameter space (a proportion of 0,
an active order constraint) the intervals are only a rough guide (Andrews, 2000).

### Missing data, scoring and simulation

Missing data (NaN), AIC / BIC, EAP / MAP / MLE scoring, plausible values (`score(method="PV")`,
[pooled by Rubin's rules](guide.md#plausible-values); not for multilevel models), data generation with `simulate` (also for
sequential, MC-DINA and longitudinal models; a longitudinal model takes the initial class
proportions and the transition matrices). `simulate` refuses multiple-group, mixture, multilevel and
MC-rDINA models.

### Saving results

`to_json()` and `from_json()` save and load the results of every model that `fit` and `fit_mc_sdt` estimate (EM, variational Bayes, longitudinal, multilevel and MC-SDT) as strict, versioned JSON without `pickle`. Labels of clusters or persons that are dates, categories or tuples cannot be saved, nor can the results of the experimental Gibbs sampler or of the nonparametric classifications.

### Figures

`flexpydcm.plotting` (the `plot` extra: matplotlib) draws item probabilities, class proportions and
attribute prevalences, person profiles, item pair residuals, DIF by group, DIF effect
sizes, the mesa plot of Q-matrix validation, transition matrices, the iteration history and parameter ellipses; see the
[API reference](reference.md#plotting). Maximum likelihood results have no error bars on the item
probabilities, and there are no observed proportions per latent group to overlay.

## Fit, tests and classification accuracy

### Model and item fit

M2, RMSEA2 and SRMSR with `FitResult.m2()` (Maydeu-Olivares & Joe, 2005; Hansen et al., 2016), for a
sequential model from the means and cross-products of the item scores (Maydeu-Olivares & Joe, 2014);
TLI and CFI against the model of mutually independent items, for binary responses only (NaN for a
sequential model with an item of more than two categories);
item fit with `item_fit()` / `item_pair_fit()` (Chen, de la Torre & Zhang, 2013), for a sequential
model with flexpydcm's own extension to polytomous scores, which is not defined in the literature.

### Model comparison

Wald and likelihood ratio tests of reduced models per item with `item_model_tests()` (de la Torre &
Lee, 2013; Ma, Iaconangelo & de la Torre, 2016; Sorrel et al., 2017), likelihood ratio tests of
nested models with `lr_test()`, and a table of AIC, BIC, CAIC, SABIC and the likelihood ratio tests of
adjacent models with `compare_fits()`.

`item_model_tests()` refuses reduced models with `monotone=True`: with order constraints the statistics do
not always have the chi-square distribution. For the same reason fit the tested items without
`monotone=True`; for items fitted with it the tests run with a warning, because their p-values can be too
large where the constraint is active, which includes the null hypothesis of the DINA and DINO models.
A likelihood ratio statistic is NaN when the reduced model reverses the order and fits better.

`FitResult.wald()` tests a linear or nonlinear hypothesis about the free parameters (Wald, 1943) with
the covariance chosen by `se=`. It returns NaN with a warning when the hypothesis involves an
estimate at the boundary, where the test is not valid.

`FitResult.lagrange()` gives score (Lagrange multiplier) tests (Rao, 1948) of releasing fixed item
parameters, parameters equal across items, items shared across groups (DIF) and reduced item models,
without fitting again, and the change of the parameters expected on release. In small samples it
rejects somewhat too often (see [accuracy](accuracy.md#item-level-model-tests-and-dif)). Not yet
available for MC-DINA models, mixture models, covariates, monotone items and `EM(fixed_mastery=...)`.
After a fit with priors it uses the log posterior; items with an `item_prior` cannot be tested for DIF
or another item model then.

`FitResult.profile_ci()` gives profile-likelihood confidence intervals (Venzon & Moolgavkar, 1988) of
item parameters and attribute mastery proportions, which stay in the range of the parameter and exist
for estimates at the boundary. Mastery proportions need a single group with the saturated distribution
and binary attributes. Not yet available for the other parameters of the latent distribution, monotone
items, sequential, MC-DINA and mixture models, covariates, and fits with `EM(item_prior=...)`,
`EM(class_prior=...)` or `EM(fixed_mastery=...)`.

### Differential item functioning (DIF)

Wald (Hou, de la Torre & Nandakumar, 2014) and likelihood ratio tests per item with
`FitResult.dif()`. All other items serve as anchors, or those given with `anchors=`. `dif_screen()`
purifies the anchors: it takes the flagged items out and tests again, by the schemes `"drop"` (a
single round), `"drop_sequential"` and `"add_sequential"` of R mirt's `DIF()`.

`dif_effect_sizes()` gives the signed, unsigned and maximum difference of the expected scores
between groups, per item (Meade, 2010) and for the test (DTF; Chalmers, Counsell & Flora, 2016). The
indices are defined for item response models; here the sum over the latent classes replaces the
average over the trait. They are checked by hand calculation only, not against R.

### Person fit

`person_fit()` with likelihood ratio tests of spuriously high and low responding (appropriateness;
Liu, Douglas & Henson, 2009) and the `lz` statistic (Drasgow, Levine & Williams, 1985; Cui & Li,
2015). `lz` has no reference in R GDINA or CDM and is checked only against its formula. For a
sequential model only `lz` is available, in its polytomous form. The likelihood ratio tests reject too
often under the true model, mostly for persons who master all attributes (`high`) or none (`low`).
`likelihood="conditional"` tests within the class of each person: fewer false alarms, but little power
against strongly aberrant persons. This variant has no reference implementation.

### Discrimination indices

`discrimination()` with the GDI (de la Torre & Chiu, 2016), P(1) - P(0) (1 - s - g for DINA) and the
Kullback-Leibler CDI of the items, attributes and test (Henson & Douglas, 2005; Henson et al.,
2008), for both EM and VB. Binary items and attributes and a single group only; not with covariates
or mixtures.

### Classification accuracy

`classification_accuracy()` (Cui, Gierl & Chang, 2012; Wang et al., 2015), for both EM and VB, with
binary, sequential, MC-DINA and MC-rDINA models. In small samples the estimates are too high, because
they take the estimated item parameters for the true ones; so are the accuracy and the consistency of
`reliability()` (see [accuracy](accuracy.md#classification-accuracy) for the size).

### Attribute reliability

`reliability()` with the test-retest reliability (Templin & Bradshaw, 2013) and the agreement measures
of Johnson & Sinharay (2018) for the accuracy and the consistency of the classification of every
attribute (agreement, kappa, lambda, Youden's index, tetrachoric correlation, sensitivity,
specificity), for both EM and VB. Not with polytomous attributes, multiple groups, mixtures or
covariates.

## Classical item analysis

Analyses that use no model, from [flexpyctt](https://pypi.org/project/flexpyctt/) and re-exported as they are: item difficulty and item-total and item-rest correlations (`item_analysis`), coefficient alpha and omega (`coefficient_alpha`, `coefficient_omega`), scoring with an answer key (`score_responses`), option analysis of multiple-choice items (`distractor_analysis`; useful before MC-DINA, MC-rDINA or MC-SDT), and DIF matched on the observed score for 0/1 items and two groups (`mantel_haenszel`, `logistic_dif`). flexpydcm's tests only check that they are passed through; their validation is documented by flexpyctt.

## Q-matrix

### Validation

PVAF (de la Torre & Chiu, 2016), stepwise Wald (Ma & de la Torre, 2020) and the Hull method with the
PVAF or McFadden's R2 (Nájera et al., 2021; one pass, not iterated) with `validate_q_matrix()`.
Single group only. For a sequential model the q-vectors of the steps are validated by PVAF and
stepwise Wald (not yet by the Hull method).

### Identifiability

Identifiability of a Q-matrix with `check_identifiability()` (Gu & Xu, 2021): the necessary and
sufficient conditions for the DINA and DINO models, and for general models the necessary conditions
and the sufficient conditions for generic identifiability. Returns `None` where the theorems decide
nothing.

The Q-matrix must have one row per item. The conditions do not cover multiple-choice and sequential
models: a Q-matrix with rows per (item, option) or (item, step) is refused.

### Estimation: variational Bayes

Q-matrix estimation for the DINA model with `estimate_q_matrix()`: variational Bayes on mini-batches
with a search over the q-vectors (`StochasticVB`; Oka & Okada, 2023). Random, reproducible for a
seed. Not compared with a reference implementation (see [accuracy and validation](accuracy.md)).

### Estimation: penalised likelihood

Q-matrix estimation by penalised likelihood with `estimate_q_matrix(method=PenalizedEM())`: the
saturated logit model over all attributes with a SCAD, lasso (Chen et al., 2015) or truncated lasso
(Xu & Shang, 2018) penalty, the penalty weight chosen by BIC after a refit without a penalty. Up to
8 attributes. Random starting values, reproducible for a seed. Not compared with a reference
implementation (see [accuracy and validation](accuracy.md)).

### Estimation: factor loadings

Q-matrix estimation from factor loadings with `estimate_q_matrix(method=FactorLoading())` (Wang,
Song & Ding, 2018): tetrachoric correlations, unweighted least squares factor analysis, oblique
quartimin rotation, loadings dichotomised at the item mean, the factor mean or a fixed value.
Checked against R cdmTools, psych and sirt.

### Estimation: Gibbs sampling

`flexpydcm.experimental.estimate_q_matrix_gibbs()` (experimental) draws the Q-matrix of a DINA or DINO
model from its posterior, together with guessing, slip and the class proportions, for a given number of
attributes. The model is that of Chen, Culpepper, Chen & Douglas (2018), with a uniform prior on a set
of permitted Q-matrices. The sampler differs from the paper: it draws the rows with the persons' classes
summed out, and exchanges rows. The paper treats the DINA model only; the DINO model is the same model
for the reversed responses. The set decides what can be found:

- `constraint="strict"` (default): all Q-matrices for which the model is strictly identifiable (Gu &
  Xu, 2021; see [identifiability](#identifiability)).
- `constraint="two_identities"`: the smaller set of the paper, with at least two items that require only
  the attribute, for every attribute, and at least three that require it.

A Q-matrix outside of the set, for example with an attribute that no item measures alone, has the
posterior probability 0 whatever the data. The result holds the posterior mode, the probability of every
entry, and R-hat of quantities that do not depend on the order of the attributes. The number of
attributes is not estimated. Not compared with another implementation, such as the R package edina (see
[accuracy and validation](accuracy.md)).

`flexpydcm.experimental.estimate_general_q_matrix_gibbs()` (experimental) does the same for a general
model, that of Chen, Culpepper & Liang (2020): the saturated model with a probit link, where every main
effect and interaction of an item is zero or not (spike and slab prior), and the required attributes are
those in its effects. The items are monotone, and the patterns of effects are restricted to those for
which the paper shows strict identifiability: for every attribute two items with only its main effect, and a
third item with its main effect. The generic identifiability conditions of the paper are not implemented.
The sampler differs from the printed one: the probability that an effect is active and the distribution of
the inclusion probability are derived again, as the printed formulas do not give the posterior of the model
(see [accuracy and validation](accuracy.md)), and Metropolis steps are added, as the chains would mix slowly
without them. Not compared with another implementation.

### Number of attributes

`parallel_analysis()` (Horn, 1965; eigenvalues of the Pearson or tetrachoric correlations against
column-permuted data, reproducible for a seed) and `compare_n_attributes()` (AIC or BIC of the
models fitted with the estimated Q-matrices, validated once by the PVAF, stepwise Wald or Hull
method). The selection rules are not compared with a reference implementation (see
[accuracy and validation](accuracy.md)).

## Nonparametric methods

### Classification and Q-matrix refinement

`classify()` with `NPC` (Chiu & Douglas, 2013; Hamming, weighted and penalised Hamming distances to
the DINA or DINO ideal responses) and `GNPC` (Chiu, Sun & Bian, 2018; ideal responses of partial
mastery estimated by least squares, alternately with the classification); `MCNPC` for
multiple-choice items with coded distractors (Wang, Chiu & Köhn, 2023); the Q-matrix refinement
method `refine_q_matrix()` (Chiu, 2013). Missing responses drop out of the distances. Checked
against R NPCDTools.

## Related packages

- [flexpyirt](https://github.com/takuizum/flexpyirt): item response theory in Python and JAX, with the
  same conventions
- [flexpyctt](https://pypi.org/project/flexpyctt/): classical test theory; flexpydcm re-exports its
  [item analysis](#classical-item-analysis)

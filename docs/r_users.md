# For users of R GDINA and CDM

English | [日本語](https://takuizum.github.io/flexpydcm/ja/r_users/)

If you know the R packages GDINA or CDM, this page tells you what the same analysis is called in
flexpydcm, and where the defaults differ. The R names and defaults are those of GDINA 2.13.2 and
CDM 8.3.14, the versions of our comparisons. How closely the results agree, and where the programs
differ on purpose, is on the page [accuracy and validation](accuracy.md).

## One analysis in both

A G-DINA fit with item parameters, classification, item-level Wald tests, model fit and Q-matrix
validation:

```r
library(GDINA)
fit <- GDINA(dat, Q, model = "GDINA")
coef(fit, what = "delta", withSE = TRUE)
personparm(fit, what = "mp")   # mastery probabilities
personparm(fit, what = "MAP")
modelcomp(fit)                 # Wald tests of the reduced models
modelfit(fit)                  # M2, RMSEA2, SRMSR
Qval(fit)                      # PVAF
```

```python
import jax

jax.config.update("jax_enable_x64", True)

from flexpydcm import GDINA, Model, fit
from flexpydcm.datasets import load_ecpe

ecpe = load_ecpe()
df, q_matrix = ecpe.responses, ecpe.q_matrix

res = fit(Model.uniform(GDINA(), q_matrix=q_matrix), df, se="opg")
res.parameters  # delta, with standard errors
res.score(df)  # mastery probabilities
res.score(df, method="MAP")
res.item_model_tests()  # Wald tests of the reduced models
res.m2(df)  # M2, RMSEA2, SRMSR, TLI, CFI
res.validate_q_matrix(df)  # PVAF
```

Three things to know before you start:

- **The model is an object of its own.** `Model` holds the item models, the Q-matrix, the groups and
  the attribute distribution; `fit()` takes the model and the data. The names of the items and
  attributes come from the index and columns of the Q-matrix.
- **Methods take the data again.** A result does not keep the responses, so `res.m2(df)` and
  `res.score(df)` need them.
- **64-bit floats are required.** `fit()` raises `PrecisionError` unless `jax_enable_x64` is on.

## Specifying and fitting models

| R | flexpydcm |
|---|---|
| `GDINA(dat, Q, model = "DINA")`, `gdina(data, q.matrix, rule = "DINA")` | `fit(Model.uniform(DINA(), q_matrix=Q), df)` |
| `model = c("GDINA", "DINA", ...)`, one model per item | `Model.from_items({"item1": GDINA(), "item2": DINA(), ...}, q_matrix=Q)` |
| `model = "logitGDINA"`, `"logGDINA"`; `linkfct =` (CDM) | `GDINA(link="logit")`, `GDINA(link="log")` |
| `mono.constraint = TRUE` | `GDINA(monotone=True)` |
| `sequential = TRUE` | `Model.sequential(GDINA(), q_matrix=Q)`, with the Q-matrix indexed by (item, step) |
| `mcdina()` (CDM) | `Model.mc_dina(q_matrix=Q)`, with the Q-matrix indexed by (item, option) |
| Q-matrix with levels above 1 | `Model.uniform(GDINA(), q_matrix=Q, attribute_levels=3)` |
| `gdm(irtmodel = "2PL", skillspace = "full")` (CDM) | `Model.uniform(GDM(), q_matrix=Q, attribute_levels=3)` |
| `att.dist = "higher.order"`, `"loglinear"`, `"independent"` | `.with_latent(HigherOrder())`, `LogLinear()`, `Independent()` |
| `att.str =` (attribute hierarchy) | `.with_hierarchy([("A1", "A2")])` |
| `group =` | `.with_groups(a=Saturated(), b=Saturated())` and `fit(..., group=group)` |
| `invariance =` (CDM), the items that differ between groups | `.free_across_groups(items=[...])` |
| `delta.fixed =` (CDM) | `.fix(item="item1", intercept=0.2)` |
| `weights =` (CDM) | `fit(..., weights=weights, se="sandwich")`; CDM rescales the weights to sum to the number of persons, flexpydcm does not |
| `control = list(conv.crit =, maxitr =, lower.p =, nstarts =)` | `EM(tol=, max_iter=, probability_bound=, n_starts=)` |

## Results, tests and fit

| R | flexpydcm |
|---|---|
| `coef(fit, what = "delta", withSE = TRUE)` | `res.parameters` |
| `coef(fit)`, `coef(fit, what = "catprob")` | `res.item_probabilities` |
| `extract(fit, "posterior.prob")`, the class proportions | `res.classes` |
| `vcov(fit, SE.type = 3)` | `res.vcov` of a fit with `se="opg"` (item parameters and class distribution) |
| `personparm(fit, what = "mp")`, `"MAP"`, `"MLE"` | `res.score(df)`, `method="MAP"`, `method="MLE"` |
| `CA(fit)`, `cdm.est.class.accuracy()` (CDM) | `res.classification_accuracy(df)` |
| `anova(fit1, fit2)`, `IRT.compareModels()` (CDM) | `compare_fits(fit1, fit2)`, `lr_test(restricted, full)` |
| `modelcomp(fit)`, `modelcomp(fit, method = "LR")` | `res.item_model_tests()`, `res.item_model_tests(df, test="lr")` |
| `modelfit(fit)` | `res.m2(df)` |
| `itemfit(fit)` | `res.item_fit(df)`, `res.item_pair_fit(df)` |
| `personfit.appropriateness()` (CDM) | `res.person_fit(df)` |
| `extract(fit, "discrim")`, `cdi.kli()` (CDM) | `res.discrimination()` |
| `dif(dat, Q, group)` | `res.dif(df, group=group)` of a multiple-group fit |
| `dif(..., FS.args = list(on = TRUE))` | `dif_screen(spec, df, group=group, scheme="add_sequential")` |
| `bootSE(fit)` | `res.bootstrap(df, key=jax.random.key(0))` |
| `Qval(fit)`, `Qval(fit, method = "wald")` | `res.validate_q_matrix(df)`, `method="stepwise_wald"` |
| `simGDINA(N, Q)` | `simulate(spec, n_persons)` |

## Different defaults

| Setting | R | flexpydcm |
|---|---|---|
| Standard errors | GDINA: outer product of the scores, `SE.type = 2` for the Wald tests and `dif()`, which leaves the class proportions out | `se="hessian"`, the observed information; `se="opg"` is `SE.type = 3` |
| Covariance between groups in the Wald test of `dif()` | GDINA: left out | included |
| Attribute distribution | CDM `gdina()`: a reduced (log-linear) skill space with more than four attributes, unless `reduced.skillspace = FALSE` | saturated |
| Estimation of the ACDM and LLM | CDM `gdina()`: weighted least squares in the M-step | maximum likelihood |
| Convergence | GDINA: largest change of the success probabilities and class proportions below `1e-4` | `tol=1e-5` |
| Starting values | GDINA: 3 sets | one; `EM(n_starts=...)` for more |
| Expected values of the item fit | GDINA: simulated | exact |

## Other R packages

| R | flexpydcm |
|---|---|
| `tdcm()` (TDCM) | `Model.longitudinal(times=2)`; `forget.att =` is `no_forgetting=` with the attributes that cannot be lost |
| `variationalDCM(model = "dina")`, `"satu_dcm"`, `"mc_dina"`, `"hm_dcm"` (variationalDCM) | `fit(..., method=VB())` with the DINA, G-DINA, MC-DINA and longitudinal models |
| `glca()` with `ncluster` (glca) | `Model.with_clusters(n_classes)` |
| `valQ()`, `is.Qid()`, `estQ()` (cdmTools) | `validate_q_matrix(method="hull")`, `check_identifiability()`, `estimate_q_matrix(method=FactorLoading())` |
| `NPC()`, `GNPC()`, `MCNPC()`, `QR()` (NPCDTools) | `classify()` with `NPC()`, `GNPC()`, `MCNPC()`; `refine_q_matrix()` |

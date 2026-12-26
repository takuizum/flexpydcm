# flexpydcm

English | [日本語](https://github.com/takuizum/flexpydcm/blob/main/README.ja.md)

[![PyPI](https://img.shields.io/pypi/v/flexpydcm)](https://pypi.org/project/flexpydcm/)
[![Python](https://img.shields.io/pypi/pyversions/flexpydcm)](https://pypi.org/project/flexpydcm/)
[![CI](https://github.com/takuizum/flexpydcm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/takuizum/flexpydcm/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/flexpydcm)](https://github.com/takuizum/flexpydcm/blob/main/LICENSE)

Diagnostic classification models (DCMs, also called cognitive diagnosis models, CDMs) in Python,
built on JAX. Item models of the G-DINA family are estimated by marginal maximum likelihood (EM)
or variational Bayes, with attribute mastery scoring, model fit, model comparison, Q-matrix
validation and DIF tests.

- **Checked numerically against R**: every feature that R offers is compared with the R
  packages GDINA, CDM and variationalDCM (see
  [comparison with R](https://github.com/takuizum/flexpydcm#comparison-with-r)). Features that
  R does not offer are implemented from the equations of their papers, and the section
  "Validation" says how each was checked.
- **Standard errors from automatic differentiation**: information matrices and scores are exact
  JAX derivatives. Estimation is compiled with JAX and also runs on GPUs.
- **DataFrames in and out**: responses and Q-matrices are pandas DataFrames, and so are the
  estimates.

> Under development (0.x). The public API may change before 1.0.0.

## Installation

Python 3.12 or later.

```bash
pip install flexpydcm  # or: uv add flexpydcm
```

To use a GPU, install the CUDA build of `jax` first (see the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html)).

## Basic usage

The data are a DataFrame with one row per person and one column per item (0/1, missing as NaN)
and a Q-matrix with items as rows and attributes as columns (0/1). The example uses the bundled
ECPE data (see below), so it runs as is.

```python
import jax

jax.config.update("jax_enable_x64", True)  # double precision is required

from flexpydcm import GDINA, Model, fit
from flexpydcm.datasets import load_ecpe

ecpe = load_ecpe()
df, q_matrix = ecpe.responses, ecpe.q_matrix  # 2922 persons x 28 items; 28 items x 3 attributes

spec = Model.uniform(GDINA(), q_matrix=q_matrix)  # the G-DINA model for every item
res = fit(spec, df)  # marginal maximum likelihood (EM)
res
```

```text
Diagnostic classification model, EM (GDINA)
  persons: 2922  items: 28  attributes: 3
  latent distribution: Saturated  permitted patterns: 8 of 8
  iterations: 1181  converged: True
  log-likelihood: -42738.5607  parameters: 81
  AIC: 85639.12  BIC: 86123.50
  attribute prevalence: morphosyntactic=0.380, cohesive=0.560, lexical=0.670
```

`jax_enable_x64` is a global setting, so the library leaves it to you. Enable it once before
`fit()`; otherwise `fit()` raises `PrecisionError`.

**Item parameters** (with standard errors) and the success probability of each attribute
pattern:

```python
res.parameters.head(4).round(3)  # item, param, estimate, se
res.item_probabilities.query("item == 'E1'").round(3)  # item, pattern, probability
```

```text
  item                     param  estimate     se
0   E1                 intercept     0.698  0.017
1   E1           morphosyntactic    -0.346  0.332
2   E1                  cohesive     0.104  0.037
3   E1  morphosyntactic:cohesive     0.484  0.337

  item pattern  probability
0   E1      00        0.698
1   E1      01        0.803
2   E1      10        0.352
3   E1      11        0.941
```

**Attribute mastery** is estimated with `res.score()`. `"EAP"` (the default) gives the mastery
probability of each attribute; `"MAP"` and `"MLE"` give a 0/1 attribute pattern:

```python
res.score(df).head(3).round(3)  # posterior mastery probability of each attribute
res.score(df, method="MAP").value_counts()  # number of persons per estimated pattern
```

```text
   morphosyntactic  cohesive  lexical
0            0.997     0.985    1.000
1            0.995     0.967    1.000
2            0.984     0.995    1.000

morphosyntactic  cohesive  lexical
1                1         1          1118
0                0         0           968
                 1         1           575
                 0         1           221
1                1         0            24
                 0         1            16
```

The other item models work the same way: replace `GDINA()` with `DINA()`, `DINO()`, `ACDM()`,
`LLM()` or `RRUM()`. To use different models for different items, use
`Model.from_items({"E1": DINA(), "E2": GDINA(), ...}, q_matrix=...)`.

## Examples

Bundled data sets (identical to the copies in R CDM and GDINA; the files come from the
MIT-licensed R package [edmdata](https://github.com/tmsalab/edmdata)):

| Function | Data | Size |
|---|---|---|
| `load_ecpe()` | Grammar section of the Examination for the Certificate of Proficiency in English (Templin & Hoffman, 2013). Attributes: morphosyntactic, cohesive and lexical rules | 2922 persons x 28 items, 3 attributes |
| `load_fraction_subtraction()` | Tatsuoka's fraction subtraction data, with the Q-matrix of de la Torre & Douglas (2004) | 536 persons x 20 items, 8 attributes |

### ECPE: model comparison and fit

Compare the G-DINA fit `res` above with the more restrictive DINA model:

```python
from flexpydcm import DINA, lr_test

dina = fit(Model.uniform(DINA(), q_matrix=q_matrix), df)
lr_test(dina, res).round(3)  # likelihood ratio test of nested models
```

```text
               loglik  n_params        aic        bic       x2    df    p
restricted -42841.496        63  85808.993  86185.734      NaN   NaN  NaN
full       -42738.561        81  85639.121  86123.503  205.871  18.0  0.0
```

AIC, BIC and the likelihood ratio test all prefer G-DINA. Its limited-information fit and
classification accuracy:

```python
res.m2(df).round(3)  # M2, RMSEA2 with its 90% interval, SRMSR
res.classification_accuracy(df)  # classification accuracy and consistency
```

```text
        m2   df    p  rmsea  rmsea_5  rmsea_95  srmsr
0  508.943  325  0.0  0.014    0.012     0.016  0.032

Classification accuracy and consistency
      attribute  accuracy  consistency
      (pattern)  0.755436     0.666876
morphosyntactic  0.898479     0.832105
       cohesive  0.856661     0.810734
        lexical  0.916607     0.854394
```

M2 is significant, but RMSEA2 = 0.014 and SRMSR = 0.032 indicate good approximate fit. The
attribute-level classification accuracy is 0.86 to 0.92.

Wald tests of whether G-DINA can be replaced by a reduced model (DINA, DINO, ACDM, LLM or RRUM)
item by item (with the outer-product-of-scores standard errors, the default of R GDINA):

```python
full = fit(spec, df, se="opg")
tests = full.item_model_tests()  # item, model, x2, df, p, adj_p
tests.head(5).round(3)
```

```text
  item model      x2  df      p  adj_p
0   E1  DINA   9.463   2  0.009  0.238
1   E1  DINO  19.051   2  0.000  0.002
2   E1  ACDM   2.047   1  0.152  1.000
3   E1   LLM   3.335   1  0.068  1.000
4   E1  RRUM   0.790   1  0.374  1.000
```

Items that measure a single attribute are not listed, because G-DINA and the reduced models
coincide for them. Q-matrix validation (PVAF; de la Torre & Chiu, 2016) suggests two additions
to the expert Q-matrix:

```python
check = res.validate_q_matrix(df)
check.changed  # entries that differ in the suggested Q-matrix
```

```text
  item        attribute  original  suggested
0   E9  morphosyntactic         0          1
1  E13          lexical         0          1
```

### Fraction subtraction: DINA and a higher-order model

The DINA model with 8 attributes (256 classes). A DINA item has two success probabilities, for
persons who lack some required attribute and for persons who master all of them, which give
the guessing and slip parameters:

```python
import pandas as pd
from flexpydcm import HigherOrder
from flexpydcm.datasets import load_fraction_subtraction

frac = load_fraction_subtraction()
spec = Model.uniform(DINA(), q_matrix=frac.q_matrix)
res = fit(spec, frac.responses)

probs = res.item_probabilities.groupby("item", sort=False)["probability"]
pd.DataFrame({"guessing": probs.first(), "slip": 1 - probs.last()}).head(4).round(3)
```

```text
      guessing   slip
item
F1       0.030  0.089
F2       0.016  0.041
F3       0.000  0.134
F4       0.224  0.110
```

Instead of the saturated model, which estimates the proportions of all 256 classes (255
parameters), use the higher-order model (de la Torre & Douglas, 2004), in which the attributes
depend on one continuous ability:

```python
ho = fit(spec.with_latent(HigherOrder(slopes="equal")), frac.responses)
ho.latent  # intercept of each attribute and the common slope
pd.DataFrame(
    {
        "loglik": [res.loglik, ho.loglik],
        "n_params": [res.n_params, ho.n_params],
        "BIC": [res.bic, ho.bic],
    },
    index=["Saturated", "HigherOrder"],
).round(1)
```

```text
             loglik  n_params      BIC
Saturated   -4402.3       295  10658.4
HigherOrder -4431.6        49   9171.0
```

BIC prefers the higher-order model, which has 246 fewer parameters.

## Comparison with R

Both bundled data sets were fitted with flexpydcm and with R GDINA 2.13.2 and CDM 8.3.14
(saturated attribute distribution, convergence criterion 1e-10), and the largest differences
were recorded (`benchmarks/compare_datasets.py`; the R results are saved in
`tests/reference/datasets.json`, which `tests/test_datasets.py` checks against without R).

| Data / model | Log-likelihood | Parameters | Log-likelihood difference (GDINA) | Item success probabilities | Class proportions | Person mastery probabilities |
|---|---:|---:|---:|---:|---:|---:|
| ECPE / DINA | -42841.4909 | 63 | 1.5e-11 | 8.9e-12 | 8.3e-11 | 5.6e-10 |
| ECPE / DINO | -42920.3727 | 63 | 5.3e-10 | 7.4e-12 | 1.2e-10 | 8.3e-10 |
| ECPE / ACDM | -42745.4880 | 72 | 1.5e-11 | 5.7e-09 | 3.9e-09 | 4.2e-08 |
| ECPE / LLM | -42744.7574 | 72 | 2.9e-11 | 1.0e-08 | 5.0e-09 | 4.7e-08 |
| ECPE / RRUM | -42745.6425 | 72 | 7.3e-12 | 6.8e-09 | 5.7e-09 | 7.5e-08 |
| ECPE / G-DINA | -42738.5605 | 81 | 7.3e-12 | 3.0e-11 | 1.9e-12 | 7.8e-11 |
| Fraction subtraction / DINA | -4402.2997 | 295 | 2.7e-12 | 4.5e-11 | 1.6e-12 | 2.5e-10 |

The last three columns are the largest absolute differences from GDINA (over items x attribute
patterns, classes, and persons x attributes). The numbers of parameters match GDINA and CDM.
CDM's log-likelihood agrees within 3e-7 for DINA and DINO on ECPE and differs by up to 0.022 for
the other models, because CDM computes a different quantity in two ways:

- CDM is higher for G-DINA and the fraction DINA (by 7e-4 and 0.012). flexpydcm and GDINA keep the
  item success probabilities in `[1e-4, 1 - 1e-4]` and CDM does not, and these fits have estimates
  on that bound. With `EM(probability_bound=1e-12)` flexpydcm agrees with CDM within 5e-11.
- CDM is lower for ACDM, LLM and RRUM (by 0.019, 0.022 and 0.0014). Its default M-step for the
  ACDM and the LLM is weighted least squares on the link scale (`method = "WLS"`), not maximum
  likelihood. The fixed point of EM with that M-step reproduces CDM's value within 4e-6 (ACDM)
  and 2e-9 (LLM). For the RRUM, CDM maximises a likelihood with pseudo-counts added to the
  expected counts; reproducing that M-step gave CDM's value within 2e-6 (a one-off check that is
  not part of the tests). This reading of CDM comes from its source and these reproductions;
  CDM with `method = "ML"` has not been run.

`tests/test_datasets.py` checks the first two reproductions without R.

The other features checked against R (standard errors, fit, tests, multiple groups, DIF,
Q-matrix validation, variational Bayes) are listed under [Validation](#validation).

## More usage

Here `spec`, `df` and `res` stand for your model, data and fit.

```python
res.vcov  # covariance matrix of the free parameters, in the order of res.free_parameters
res.item_fit(df)  # per item: proportion-correct residual, largest |z| with other items
res.item_pair_fit(df)  # residual correlations and log odds ratios of item pairs
fit(spec, df, se="opg")  # standard errors: "hessian" (default) / "opg" / "sandwich"
full.item_model_tests(df, test="lr")  # likelihood ratio tests, refitting each item
res.validate_q_matrix(df, method="stepwise_wald")  # Q-matrix validation by stepwise Wald
res.validate_q_matrix(df, method="hull")  # by the Hull method; .hull has the table
check_identifiability(q_matrix, model="dina")  # conditions for an identifiable Q-matrix
res.person_fit(df)  # per person: lz, and LR tests of spuriously high / low responding
```

Variational Bayes (deterministic coordinate ascent):

```python
from flexpydcm import VB, BetaPrior

res = fit(spec, df, method=VB(item_prior=BetaPrior(1, 1)))
res.elbo  # lower bound of the log marginal likelihood (for model comparison)
res.parameters  # DataFrame: item, param, mean, sd
res.item_probabilities  # DataFrame: item, pattern, probability, sd
```

Estimating the Q-matrix of the DINA model from the responses alone (Oka & Okada, 2023). The
mini-batches and the initial Q-matrices are random, so a seed is required; the same seed gives
the same result. The order of the attributes is arbitrary:

```python
from flexpydcm import StochasticVB, align_q_matrix, estimate_q_matrix

est = estimate_q_matrix(df, n_attributes=3, method=StochasticVB(seed=0))
est.q_matrix  # DataFrame: items x attributes
est.mean_q  # average over the iterations, before rounding
aligned, order = align_q_matrix(est.q_matrix, q_matrix)  # attributes in the order of a reference
```

Without assuming the DINA model, by penalised likelihood (Chen, Liu, Xu & Ying, 2015): every
item gets the saturated logit model over all attributes, and the Q-matrix is read from the
coefficients that a SCAD, lasso or truncated lasso penalty leaves non-zero. The penalty weight
is chosen by BIC. The starting values are random, so a seed is required:

```python
from flexpydcm import PenalizedEM

est = estimate_q_matrix(df, n_attributes=3, method=PenalizedEM(seed=0, penalty="scad"))
est.q_matrix  # DataFrame: items x attributes
est.coefficients  # intercept, A1, ..., A1:A2, ... of the refit without a penalty
est.path  # per penalty weight: non-zero coefficients, log-likelihood, BIC
```

A fast, deterministic first guess from an exploratory factor analysis (the discrete factor
loading method of Wang, Song & Ding, 2018), and suggestions for the number of attributes:

```python
from flexpydcm import FactorLoading, compare_n_attributes, parallel_analysis

est = estimate_q_matrix(df, n_attributes=3, method=FactorLoading())
est.q_matrix  # loadings at or above the mean loading of the item
est.loadings  # quartimin-rotated loadings (tetrachoric correlations, least squares)

parallel_analysis(df, seed=0).n_attributes  # eigenvalues against permuted data
comparison = compare_n_attributes(df, candidates=range(1, 6))  # AIC of the fitted models
comparison.table
```

Nonparametric classification, with no item parameters and no distribution of the attribute
patterns, for samples too small for EM: every person is assigned to the pattern whose ideal
responses are closest to the person's responses. NPC uses the ideal responses of the DINA
(`gate="and"`) or DINO (`gate="or"`) model and the Hamming distance (Chiu & Douglas, 2013);
GNPC estimates the ideal responses of partial mastery from the data, alternately with the
classification, and so suits any model of the G-DINA family (Chiu, Sun & Bian, 2018). Ties are
broken at random, reproducibly for a seed:

```python
from flexpydcm import GNPC, NPC, classify

npc = classify(df, q_matrix=q_matrix, method=NPC(distance="weighted_hamming"))
npc.patterns  # DataFrame: persons x attributes (0/1)
npc.distances  # distance of every person to every pattern
npc.n_tied  # patterns at the smallest distance (above 1: drawn at random)
gnpc = classify(df, q_matrix=q_matrix, method=GNPC(), seed=0)
gnpc.ideal_responses  # estimated ideal responses: patterns x items
gnpc.history  # per iteration: changed (proportion of persons), total_distance
```

MC-NPC classifies multiple-choice responses whose distractors are coded to attributes (Wang,
Chiu & Köhn, 2023), with an option-level Q-matrix indexed by (item, option) as in
`Model.mc_dina()`; the coded distractors need not be nested in the key. The Q-matrix refinement
method (QR; Chiu, 2013) corrects a provisional Q-matrix item by item, replacing the q-vector of
the item with the largest residual sum of squares under the NPC classification by the one that
minimises it:

```python
from flexpydcm import MCNPC, refine_q_matrix

mc = classify(choices, q_matrix=option_q, method=MCNPC(keys={"item5": 3}))
mc.ideal_responses  # ideal option: patterns x items (NaN: any non-coded option)
refined = refine_q_matrix(df, q_matrix=q_matrix)
refined.q_matrix  # refined Q-matrix
refined.modified  # changed entries: item, attribute, initial, refined
```

Structural models (the distribution of attribute patterns) and attribute hierarchies:

```python
from flexpydcm import BayesNet, HigherOrder, Independent, LogLinear, Tetrachoric

res = fit(spec.with_latent(HigherOrder(slopes="equal")), df)  # higher-order model
res.latent  # DataFrame: param, estimate, se (intercepts and slopes)
fit(spec.with_latent(Independent()), df)  # independent attributes
fit(spec.with_latent(LogLinear(max_order=2)), df)  # log-linear, up to two-way interactions
# Bayesian network (soft hierarchy): P(mastery | parents), rows A2|A1=0, A2|A1=1, ...
fit(spec.with_latent(BayesNet(edges=[("A1", "A2"), ("A2", "A3")])), df)
# dichotomised multivariate normal: thresholds and correlations (corr[A1,A2], ...)
fit(spec.with_latent(Tetrachoric()), df)
fit(spec.with_latent(Tetrachoric(structure="one_factor")), df)  # thresholds and loadings

# attribute hierarchy: A2 cannot be mastered without A1, ...
fit(spec.with_hierarchy([("A1", "A2"), ("A2", "A3")]), df)
```

Fixed and equal item parameters (names as in `res.parameters`, on the scale of the item's
link):

```python
fit(spec.fix(item="q3", intercept=0.1), df)  # fix the intercept of q3 at 0.1
fit(spec.fix(item="q3", **{"A1:A2": 0.0}), df)  # drop an interaction
fit(spec.equal_across_items(items=None, params=["intercept"]), df)  # one guessing for all
```

Monotone items: the success probability never decreases when an attribute is added (for DINA,
guessing below one minus slip):

```python
fit(Model.uniform(GDINA(monotone=True), q_matrix=q_matrix), df)
```

Polytomous responses `0, 1, ..., H` with the sequential model (Ma & de la Torre, 2016): one
Q-matrix row per step, indexed by (item, step):

```python
import pandas as pd

q_seq = pd.DataFrame(
    [[1, 0], [0, 1], [1, 1]],
    index=pd.MultiIndex.from_tuples([("q1", 1), ("q1", 2), ("q2", 1)], names=["item", "step"]),
    columns=["A1", "A2"],
)
spec_seq = Model.sequential(GDINA(), q_matrix=q_seq)
res = fit(spec_seq, df_poly)  # q1 in {0, 1, 2}, q2 in {0, 1}
res.parameters  # item, step, param, estimate, se
res.category_probs  # P(X_j = h | class), index (item, category)
fit(spec_seq, df_poly, se="opg").item_model_tests()  # per step: item, step, model, x2, df, ...
res.validate_q_matrix(df_poly, method="stepwise_wald").q_matrix  # one row per (item, step)
```

Multiple-choice responses with the MC-DINA model (de la Torre, 2009): one Q-matrix row per
option, indexed by (item, option); uncoded distractors have a row of zeros, and the key's
q-vector contains those of the other options:

```python
q_mc = pd.DataFrame(
    [[0, 0], [1, 0], [1, 1], [0, 0], [0, 1]],
    index=pd.MultiIndex.from_tuples(
        [("q1", 1), ("q1", 2), ("q1", 3), ("q2", 1), ("q2", 2)], names=["item", "option"]
    ),
    columns=["A1", "A2"],
)
res = fit(Model.mc_dina(q_matrix=q_mc), df_mc)  # responses are the option codes
res.parameters  # item, group (options coded for the group), option, estimate, se
res.category_probs  # P(X_j = option | class)
vb = fit(Model.mc_dina(q_matrix=q_mc), df_mc, method=VB())  # Dirichlet priors on the options
vb.parameters  # item, group, option, mean, sd
```

The MC-rDINA model (DeCarlo, 2025) puts the item parameters on the logit scale: every
distractor has a utility relative to the key, `b + d * (masters of the key's attributes)`.
flexpydcm writes it by stick-breaking (key first by default) on the differences of the
utilities of consecutive options, which gives normal posteriors under Pólya-Gamma
augmentation (VB only). This is DeCarlo's softmax model in other coordinates only when the
distractors are not coded to attributes, so only such items are allowed:

```python
from flexpydcm import NormalPrior

q_r = pd.DataFrame(
    [[0, 0], [0, 0], [1, 1], [0, 0], [0, 1]], index=q_mc.index, columns=["A1", "A2"]
)  # only the keys are coded
spec_r = Model.mc_rdina(q_matrix=q_r)  # distractor_discrimination="free", order="key_first"
vb_r = fit(spec_r, df_mc, method=VB(discrimination_prior=NormalPrior(0, 2)))
vb_r.parameters  # item, param (intercept, discrimination), option, mean, sd
vb_r.monotonicity  # do masters choose the key more often? (not enforced)
Model.mc_rdina(
    q_matrix=q_r, distractor_discrimination="equal"
)  # the attributes change only the key's choice; per item: {"q1": "equal"}
```

The multiple-choice signal detection (MC-SDT) model (DeCarlo, 2021) has no attributes: a
person knows the answer to an item or not, with a probability `lambda` of their own, and
knowing it raises the key's utility by `d`. `fit_mc_sdt` estimates it by the same
stick-breaking Pólya-Gamma VB, with the key first (DeCarlo's softmax model in other
coordinates, with the same `d`):

```python
from flexpydcm import fit_mc_sdt

sdt = fit_mc_sdt(df_mc, keys={"q1": 3, "q2": 2})  # inference="collapsed" (default) or "mean_field"
sdt.parameters  # item, param (intercept, discrimination), option, mean, sd
sdt.abilities  # posterior of lambda per person: mean, sd, a, b
sdt.knowledge  # q(knows the answer) per person and item
sdt.option_probs  # P(option | does not know, knows)
```

Longitudinal data with the hidden Markov DCM: the attribute patterns follow a first-order
Markov chain over the time points (with two time points, the transition DCM). The data have
one column per item and time point, `f"{item}_{time}"`:

```python
long = spec.longitudinal(times=["pre", "post"])  # invariant=False: item parameters per time
res = fit(long, df_long)  # columns q1_pre, ..., q1_post, ...
res.transitions  # from_time, to_time, from, to, probability
res.attribute_transitions  # P(attribute at t + 1 | attribute at t)
res.attributes  # time, attribute, prevalence
res.score(df_long)  # mastery per person; columns (time, attribute)
vb = fit(long, df_long, method=VB())  # Dirichlet priors on the transition rows
vb.transitions  # ..., probability (posterior mean), sd

# restricted transitions (EM)
spec.longitudinal(times=3, no_forgetting=["A1"])  # A1 is never lost once mastered
spec.longitudinal(times=3, transitions="independent")  # learn / forget per attribute
spec.longitudinal(times=3, homogeneous=True)  # the same transitions between all time points
res.attribute_transition_params  # with "independent": learn and forget probabilities, se
```

Polytomous attributes (levels `0, ..., M_k - 1`): a Q-matrix entry is the level the item
requires. The G-DINA family uses the indicators "level >= required level" (pG-DINA; Chen & de
la Torre, 2013); `SPCDM`, the saturated polytomous-attribute CDM (de la Torre, Qiu & Santos,
2025), gives every level of the required attributes its own effect; `GDM` (von Davier, 2008)
uses the levels themselves on the logit scale:

```python
import numpy as np
from flexpydcm import EM, FAM, GDM, SPCDM

q_levels = np.array([[1, 0], [2, 0], [0, 1], [2, 1], [1, 2]])
res = fit(Model.uniform(GDINA(), q_matrix=q_levels, attribute_levels=3), df)
res.attributes  # attribute, level, proportion
res.score(df)  # P(level) per person; columns (attribute, level)
res.score(df, method="MAP")  # levels
sp = fit(Model.uniform(SPCDM(), q_matrix=q_levels, attribute_levels=3), df)  # prod M_k per item
fam = Model.uniform(FAM(required_level="maximum"), q_matrix=q_levels, attribute_levels=3)
gdm = Model.uniform(GDM(), q_matrix=(q_levels > 0).astype(int), attribute_levels=3)
res = fit(gdm, df, method=EM(n_starts=20, seed=1))  # several local maxima: try 20 starts
res.starts  # log-likelihood of every start
res = fit(gdm, df, method=EM(track=True))  # record every iteration (also VB(track=True))
res.history.trace  # iter, loglik, max_change
res.history.parameters  # iter, item, param, estimate
```

Multiple groups (an attribute distribution per group; item parameters are shared across groups
by default):

```python
from flexpydcm import Saturated

grouped = spec.with_groups(grade4=Saturated(), grade5=Saturated())
res = fit(grouped, df, group=df_group)  # df_group: group label of each person
res.classes  # DataFrame: group, pattern, proportion
fit(grouped.free_across_groups(items=["q3", "q7"]), df, group=df_group)  # q3, q7 per group
res.score(df, group=df_group)
res.dif(df, group=df_group)  # DIF test per item: item, converged, x2, df, p, adj_p
```

Mixture models (unobserved groups; several starts because the components can swap labels):

```python
mix = spec.with_mixture(2).free_across_groups(items=["q3", "q7"])  # q3, q7 per component
res = fit(mix, df, method=EM(n_starts=20, seed=1))
res.mixture_probs  # DataFrame: component, proportion (decreasing)
res.component_membership(df)  # posterior probability of each component, per person
res.classes  # DataFrame: component, pattern, proportion
```

Person covariates in the structural model (latent class regression; `df_person` has one row
per person, in the order of `df`, with numeric columns):

```python
regressed = spec.with_latent(Independent()).with_covariates(["grade", "female"])
res = fit(regressed, df, covariates=df_person)
res.latent  # DataFrame: param, covariate, estimate, se (a logistic regression per attribute)
res.prior_class_probs(df_person)  # class proportions of every person
res.score(df, covariates=df_person)  # the persons' own priors
# HigherOrder: the ability is regressed on the covariates, theta ~ N(x'gamma, 1)
fit(spec.with_latent(HigherOrder()).with_covariates(["grade"]), df, covariates=df_person)
```

Multilevel models (persons nested in clusters such as schools; every cluster belongs to a latent
cluster class with its own attribute distribution):

```python
ml = spec.with_clusters(2)
res = fit(ml, df, cluster=df_school, method=EM(n_starts=10, seed=1))
res.cluster_classes  # DataFrame: cluster_class, proportion (decreasing)
res.cluster_membership  # posterior probability of each cluster class, per cluster
res.classes  # DataFrame: cluster_class, pattern, proportion
```

## Features

- Item models: `GDINA` (identity / logit / log link), `DINA`, `DINO`, `ACDM`, `LLM`, `RRUM`,
  `GDM`, `SPCDM` and `FAM` (identity / logit / log link)
- Polytomous attributes (`attribute_levels`): pG-DINA for the G-DINA family (the indicators of
  the required levels), `SPCDM`, the saturated polytomous-attribute CDM (sp-CDM; an effect for
  every level and every combination of levels of the required attributes; on binary
  attributes the G-DINA model), `FAM`, its main effects only (the fA-M with the identity
  link, the logit sp-CDM without interactions with the logit link, the RUM-PA with the log
  link; on binary attributes the ACDM, LLM and RRUM), optionally with the required level as a
  maximum (`required_level="maximum"`, max-fA-M) or a minimum (`"minimum"`, min-fA-M), and
  `GDM`, the 2PL-type general diagnostic model with equally spaced levels, optionally capped
  at the required level (`GDM(required_level="maximum")`, the GDM-PA: logit P = delta_0 +
  sum_k delta_k min(q_jk, alpha_k)). On data that identify the classes poorly (few items per attribute and level)
  the sp-CDM's likelihood can have several maxima; try several starts (`EM(n_starts=...)`). EM with the saturated distribution or the higher-order model (`HigherOrder`, with
  adjacent-category logits for every polytomous attribute; Zhan, Wang & Li, 2020); not yet with VB, other latent
  distributions, attribute hierarchies, multiple groups, fixed or equal parameters, monotone
  items, polytomous or longitudinal responses, or the diagnostics (`item_fit`, `m2`,
  `person_fit`, `classification_accuracy`, `item_model_tests`, `dif`, `validate_q_matrix`)
- Fixed item parameters (`Model.fix`) and parameters equal across items
  (`Model.equal_across_items`), EM only; the items connected by such constraints are estimated
  jointly. Not yet with VB, with items freed across groups, or for `item_model_tests`, `dif`
  and `validate_q_matrix`
- Polytomous responses with the sequential model (`Model.sequential`): every step is a
  binary item model (G-DINA, DINA, ACDM, ...) answered by those who passed the previous step.
  EM only. `item_model_tests()` tests every step that requires two or more attributes,
  `validate_q_matrix()` validates the q-vector of every step (PVAF and stepwise Wald) and
  `m2()` reports the limited-information fit of the item scores. In a multiple-group model
  an item can be freed across groups with all its steps (`free_across_groups`), and `dif()`
  tests an item once over its steps. Not yet with fixed or equal parameters, or the other
  binary-response diagnostics (`item_fit`, `person_fit`)
- Multiple-choice responses with the MC-DINA model (`Model.mc_dina`): every group of
  attribute patterns (by the options whose q-vectors they match) has its own option
  probabilities. Estimated through the sequential form of the option probabilities, by EM
  (standard errors of the option probabilities by the delta method) or by VB with a
  Dirichlet prior on the option probabilities of every group (`VB(option_prior=...)`;
  Yamaguchi, 2020). Not yet with fixed or equal parameters, items freed across groups, or the binary-response
  diagnostics
- The MC-rDINA model (`Model.mc_rdina`; DeCarlo, 2025) for items whose distractors are not
  coded to attributes: the key is the reference option, and every distractor has an
  intercept `b` and an effect `d` of the key's attributes (free per distractor, or equal for
  all, per item). The options are chosen by stick-breaking (key first or in presentation
  order) on the differences of the utilities of consecutive options, so that Pólya-Gamma
  augmentation gives closed-form updates and normal posteriors of the parameters (VB only).
  This gives the same option probabilities as DeCarlo's softmax form in the allowed settings:
  free effects (any order; the likelihood of the MC-DINA model, with `b` and `d` in other
  coordinates than DeCarlo's) and equal effects with the key first (the same `d`). Coded
  distractors, groups of effects and equal effects with the key not first would make the two
  forms different restrictions, so they are refused. Monotonicity is reported
  (`monotonicity`), not enforced. Not yet with multiple groups, structured attribute
  distributions, `simulate` or the binary-response diagnostics
- The multiple-choice signal detection model (`fit_mc_sdt`; DeCarlo, 2021): a person knows
  the answer to an item with a probability `lambda` of their own (Beta prior), and knowing
  it raises the key's utility by `d`. Estimated by stick-breaking with the key first and
  Pólya-Gamma augmentation (Itamiya, 2026), with normal posteriors of `b` and `d`, either
  with `lambda` integrated out (`inference="collapsed"`, the default; the leave-one-out
  Pólya urn of Teh et al., 2006, with the zeroth-order approximation) or with a Beta factor
  for it (`"mean_field"`, whose bound never decreases). The mean-field factorization of
  `lambda` and the knowledge states overstates `d` markedly; the collapsed updates overstate
  it less, but still clearly, and the bias of both grows as the test gets shorter, so `d`
  should be read with this bias in mind, above all with few items. Mean bias of `d` on
  simulated data (1500 persons, items of 4 options, true `d` between 1.5 and 3, 5 data sets
  each; `benchmarks/simulate_mc_sdt_bias.py`):

  | Items | `"collapsed"` | `"mean_field"` |
  |---:|---:|---:|
  | 8 | 1.13 | 3.71 |
  | 15 | 0.94 | 2.58 |
  | 30 | 0.70 | 1.64 |
  | 60 | 0.48 | 0.99 |

- Longitudinal data with the hidden Markov DCM (`Model.longitudinal`): initial class
  proportions and a transition matrix per pair of consecutive time points, estimated by EM
  with the forward-backward algorithm (with standard errors of the item parameters) or by VB
  with Dirichlet priors on the initial proportions and on every transition row
  (`VB(transition_prior=...)`; Yamaguchi & Martinez, 2024; `GDINA`, `DINA` and `DINO` items);
  item parameters invariant across time or per time point; persons may miss time points.
  The transitions can be restricted (EM only): no forgetting of chosen attributes (structural
  zeros), attributes that change independently (a learning and a forgetting probability per
  attribute) and time-homogeneous transitions, in any combination, all with closed-form
  M-steps and standard errors. Not yet with multiple groups, attribute hierarchies, fixed or equal parameters, or the
  cross-sectional diagnostics
- Monotone items (`monotone=True` for `GDINA`, `DINA` and `DINO`), EM only: the M-step is the
  isotonic regression of the success proportions on the order of the attribute patterns, the
  exact maximum under the order. G-DINA items with at most 4 required attributes. The
  standard errors ignore the order restrictions (as for unconstrained items). The constrained
  likelihood can have several local maxima
- Estimation
  - `EM`: marginal maximum likelihood. The covariance matrix (`res.vcov`) is the observed
    information from automatic differentiation (`se="hessian"`), the outer product of scores
    (`"opg"`) or the sandwich estimator (`"sandwich"`). Multi-start (`EM(n_starts=...,
    seed=...)`): random starting points run a short EM, the best continue to convergence and
    the highest maximum is kept (`res.starts`); a longitudinal model also draws every row of
    its transition matrices
  - Posterior modes, starting values and a fixed mastery proportion in `EM`:
    `EM(item_prior=BetaPrior(a, b))` (one prior, or a mapping from items to priors) and
    `EM(class_prior=DirichletPrior(alpha))` give the posterior mode (MAP) instead of the maximum
    likelihood, with closed-form M-steps (shapes of at least 1; item priors for G-DINA, DINA and
    DINO items, the class prior for the saturated distribution). The standard errors use the
    Hessian of the log posterior. `EM(init=res)` starts from an earlier fit of the same model.
    `EM(fixed_mastery={"A4": 0.4})` fixes one attribute's mastery proportion (single group,
    saturated distribution, `se=None`), so that fits over a grid give its profile likelihood.
    No R package fits these posterior modes; they are checked against an EM written in NumPy
    from the M-step formulas (a fixed point to 1e-8, the same log-likelihood)
  - `VB`: mean-field variational Bayes (conjugate Beta / Dirichlet priors), for `GDINA`, `DINA`
    and `DINO`, for the MC-DINA model and for longitudinal models (where the class
    memberships of a person stay dependent across the time points); for the MC-rDINA model
    normal priors on the utilities with stick-breaking and Pólya-Gamma augmentation
  - Monitoring a long fit: `fit(..., progress=True)` rewrites one status line on `stderr`
    (iteration, log-likelihood or ELBO, largest change; only the summary lines off a terminal,
    and `FLEXPYDCM_PROGRESS=0` silences it). `fit(..., verbose=1)` logs one record per stage
    and `verbose=2` one per iteration and per start, through the `flexpydcm` logger. Neither
    changes the estimates
- Structural models: `Saturated` (default), `Independent`, `LogLinear`, `HigherOrder` (slopes
  free / equal / fixed; also for polytomous attributes), `Tetrachoric` (attributes as dichotomised normal variables, Hartz,
  2002; Templin et al., 2008: an unstructured correlation matrix for 2 to 5 attributes,
  computed by Plackett's identity with Gauss-Legendre rules, or one factor; thresholds,
  correlations and loadings with delta-method standard errors), `BayesNet` (a DAG of the
  attributes with unrestricted conditional probability tables, a soft hierarchy; closed-form
  M-step; combined with a hierarchy, every prerequisite must be a parent). Attribute hierarchies (restricting the permitted patterns) via
  `Model.with_hierarchy` combine with any of them. Item parameters that only forbidden
  patterns use are not identified and are left out (they are not counted in `n_params`)
  - `VB` supports `Saturated` only (with or without a hierarchy)
- Covariates in the structural model with `Model.with_covariates` and
  `fit(..., covariates=DataFrame)`: every person's class proportions depend on numeric
  covariates (Dayton & Macready, 1988; Bandeen-Roche et al., 1997). With `Saturated` a
  multinomial logit against the pattern of no mastered attribute; with `Independent` /
  `LogLinear` the main effects are linear in the covariates and the interactions are not; with
  `HigherOrder` a latent regression of the ability, θ_i ~ N(x_i'γ, 1), without intercept, the
  quadrature grid moving to every person's mean (when the covariates act on the attributes
  in opposite directions, the slopes go to 0 and γ diverges, and `fit` warns). EM
  with standard errors (`hessian` / `opg` / `sandwich`); `score()` and `prior_class_probs()`
  take the covariates. Not yet with groups, attribute
  hierarchies, polytomous attributes, longitudinal or multilevel models or `VB`; the fit, classification
  accuracy, item-model, person-fit and Q-matrix diagnostics, which assume proportions shared
  by all persons, raise an error. Covariates are not standardised, and categorical ones must be
  coded as numbers
- Multiple groups: a latent distribution per group with `Model.with_groups`, and group-specific
  item parameters with `free_across_groups` (George & Robitzsch, 2014). EM only. Fit,
  classification accuracy and `item_model_tests` are for a single group only
- Mixture models (`Model.with_mixture`): unobserved components with their own attribute
  distribution (`Saturated`, `Independent`, `LogLinear` or
  `HigherOrder`) and, for the items freed with `free_across_groups`,
  their own item parameters (von Davier, 2007, 2010). A model of the classes (component,
  pattern), so the closed-form M-steps and standard errors carry over. EM only; not with
  observed groups, multilevel models, covariates, longitudinal data, polytomous attributes or responses, nor the fit
  diagnostics yet
- Multilevel models (`Model.with_clusters`): persons nested in clusters, every cluster in one
  of W latent cluster classes with its own attribute distribution (any structural model) and
  item parameters shared (Vermunt, 2003). EM with a two-level E-step; standard errors treat the
  clusters as the independent units. EM only; not with groups, longitudinal data, polytomous
  attributes or responses, fixed or equal item parameters, nor the fit diagnostics yet.
  The saturated distribution within the cluster classes is checked against R glca
- Q-matrix validation: PVAF (de la Torre & Chiu, 2016), stepwise Wald (Ma & de la Torre,
  2020) and the Hull method with the PVAF or McFadden's R2 (Nájera et al., 2021; one pass, not
  iterated) with `validate_q_matrix()`. Single group only. For a sequential model the
  q-vectors of the steps are validated by PVAF and stepwise Wald (not yet by the Hull method)
- Identifiability of a Q-matrix with `check_identifiability()` (Gu & Xu, 2021): the necessary
  and sufficient conditions for the DINA and DINO models, and for general models the necessary
  conditions and the sufficient conditions for generic identifiability. Returns `None` where
  the theorems decide nothing
- Q-matrix estimation for the DINA model with `estimate_q_matrix()`: variational Bayes on
  mini-batches with a search over the q-vectors (`StochasticVB`; Oka & Okada, 2023). Random,
  reproducible for a seed. Not compared with a reference implementation (see
  [Validation](#validation))
- Q-matrix estimation by penalised likelihood with `estimate_q_matrix(method=PenalizedEM())`:
  the saturated logit model over all attributes with a SCAD, lasso (Chen et al., 2015) or
  truncated lasso (Xu & Shang, 2018) penalty, the penalty weight chosen by BIC after a refit
  without a penalty. Up to 8 attributes. Random starting values, reproducible for a seed. Not
  compared with a reference implementation (see [Validation](#validation))
- Q-matrix estimation from factor loadings with `estimate_q_matrix(method=FactorLoading())`
  (Wang, Song & Ding, 2018): tetrachoric correlations, unweighted least squares factor
  analysis, oblique quartimin rotation, loadings dichotomised at the item mean, the factor mean
  or a fixed value. Checked against R cdmTools, psych and sirt
- Number of attributes: `parallel_analysis()` (Horn, 1965; eigenvalues of the Pearson or
  tetrachoric correlations against column-permuted data, reproducible for a seed) and
  `compare_n_attributes()` (AIC or BIC of the models fitted with the estimated Q-matrices,
  validated once by the PVAF, stepwise Wald or Hull method). The selection rules are not compared with a reference
  implementation (see [Validation](#validation))
- DIF: Wald (Hou, de la Torre & Nandakumar, 2014) and likelihood ratio tests per item with
  `FitResult.dif()`. All other items serve as anchors
- Person fit: `person_fit()` with likelihood ratio tests of spuriously high and low
  responding (appropriateness; Liu, Douglas & Henson, 2009) and the `lz` statistic (Drasgow,
  Levine & Williams, 1985; Cui & Li, 2015). `lz` has no reference in R GDINA or CDM and is
  checked only against its formula
- Missing data (NaN), AIC / BIC, EAP / MAP / MLE scoring, data generation with `simulate`
  (also for sequential, MC-DINA and longitudinal models; a longitudinal model takes the initial
  class proportions and the transition matrices)
- Model fit: M2, RMSEA2 and SRMSR with `FitResult.m2()` (Maydeu-Olivares & Joe, 2005; Hansen et
  al., 2016), for a sequential model from the means and cross-products of the item scores
  (Maydeu-Olivares & Joe, 2014); item fit with `item_fit()` / `item_pair_fit()` (Chen, de la Torre & Zhang, 2013)
- Nonparametric classification: `classify()` with `NPC` (Chiu & Douglas, 2013; Hamming,
  weighted and penalised Hamming distances to the DINA or DINO ideal responses) and `GNPC`
  (Chiu, Sun & Bian, 2018; ideal responses of partial mastery estimated by least squares,
  alternately with the classification); `MCNPC` for multiple-choice items with coded
  distractors (Wang, Chiu & Köhn, 2023); the Q-matrix refinement method `refine_q_matrix()`
  (Chiu, 2013). Missing responses drop out of the distances. Checked against R NPCDTools
- Classification accuracy and consistency: `classification_accuracy()` (Cui, Gierl & Chang,
  2012; Wang et al., 2015), for both EM and VB
- Model comparison: Wald and likelihood ratio tests of reduced models per item with
  `item_model_tests()` (de la Torre & Lee, 2013; Ma, Iaconangelo & de la Torre, 2016; Sorrel et
  al., 2017), and likelihood ratio tests of nested models with `lr_test()`

## Validation

- `benchmarks/compare_r.py`: EM log-likelihoods against R CDM (and GDINA)
- `benchmarks/compare_m2.py`: M2, RMSEA2 and SRMSR against R GDINA `modelfit()`. For DINA, DINO,
  LLM and RRUM (including missing data) the values evaluated at GDINA's estimates agree
  (`tests/test_m2.py`). When the marginal probabilities do not locally identify the model (ACDM
  with the saturated distribution, G-DINA items requiring all three attributes, ...), flexpydcm
  counts the degrees of freedom from the rank of the Jacobian while GDINA counts parameters, so
  M2 differs. With structural models GDINA uses the mean of the posterior probabilities for the
  marginal probabilities, so the values differ as well
- `benchmarks/compare_sequential_m2.py`: `m2()` of the sequential DINA, G-DINA and A-CDM (DINA
  and G-DINA also with 5% missing responses) on `sim21seqDINA` against R GDINA `modelfit()`.
  SRMSR agrees to a relative 1e-8. GDINA's M2 and RMSEA2 do not: the means and cross-products
  of the scores leave directions of every item with several steps unidentified, so the rank of
  their Jacobian (the same in GDINA and flexpydcm) is 16 below the number of parameters, and
  GDINA still takes df = s - q with part of the orthogonal complement (e.g. G-DINA: GDINA
  M2 = 89.21 with df = 86, flexpydcm 96.66 with df = 102). M2 is therefore compared with the
  quadratic form computed in R from the matrices `modelfit()` builds (Jacobian, covariance of
  the margins, residuals) with the whole orthogonal complement, which agrees to a relative
  1.5e-11 (`tests/test_sequential_m2.py`)
- `benchmarks/compare_item_fit.py`: item fit against R GDINA `itemfit()`. GDINA approximates the
  expected values by simulating responses and flexpydcm computes them exactly, so the expected
  values and z agree within simulation error, while the observed values and the multiple
  comparison adjustment agree (`tests/test_item_fit.py`). With missing data flexpydcm uses the
  number of respondents for the standard errors and GDINA the total number of persons
- `benchmarks/compare_classification.py`: agrees with R CDM `cdm.est.class.accuracy()`
  (`Pa_est`, `Pc_est`; MAP and MLE; patterns and attributes) and GDINA `CA()` (`tau`, `tau_k`,
  `tau_l`), evaluated at each package's estimates and including missing data
  (`tests/test_classification.py`)
- `benchmarks/compare_sequential_classification.py`: `classification_accuracy()` of the
  sequential DINA and G-DINA (and G-DINA with 5% missing responses) on `sim21seqDINA` against
  R GDINA `CA()`: the accuracies `tau`, `tau_k`, `tau_l` and the classification matrix agree to
  3e-10 at GDINA's estimates and to 4e-9 from flexpydcm's own fit. The consistency is not
  compared: GDINA's `gamma` is another estimator (the agreement of two draws from a person's
  posterior; 0.59 against flexpydcm's 0.52 for the G-DINA), and CDM, whose `Pc_est` flexpydcm
  matches for binary items, has no sequential model
  (`tests/test_sequential_classification.py`)
- `benchmarks/compare_se.py`: the covariance of the item parameters with `se="opg"` agrees with
  R GDINA `vcov(fit, SE.type = 3)` (`tests/test_se.py`). Parameters on the probability boundary
  are differentiated as interior points, as in GDINA
- `benchmarks/compare_item_model_tests.py`: the Wald tests per item agree with R GDINA
  `modelcomp(method = "Wald", Wald.args = list(SE.type = 3))` evaluated at GDINA's estimates,
  and the likelihood ratio tests agree with the deviance differences of the reduced models
  refitted in GDINA (`tests/test_item_model_tests.py`)
- `benchmarks/compare_multigroup.py`: for two-group DINA and G-DINA, with all items shared, two
  items group-specific and all items group-specific, the log-likelihood, number of parameters,
  item probabilities and class proportions per group agree with R CDM
  `gdina(group =, invariance =)` (and, for all items shared, GDINA `GDINA(group =)`)
  (`tests/test_multigroup.py`)
- `benchmarks/compare_covariates.py`: covariates in the structural model. No R package
  estimates a DCM with covariates by a deterministic method (CDM `gdm()` / `gdina()` and GDINA
  handle groups only), so the structural part is compared with R on its own: with the posterior
  class probabilities held fixed, the M-step is a multinomial logit with fractional responses,
  and its estimates and standard errors agree with `nnet::multinom` (`Saturated`; 1.3e-7, the
  tolerance of its optimiser) and with a Poisson `glm` with one intercept per person
  (`Independent`, `LogLinear(2)`; 1e-9) (`tests/test_covariates.py`).
  `benchmarks/compare_covariates_polca.py` compares a whole model in the one case that another
  implementation covers: G-DINA items (identity link) that require every attribute make the
  unrestricted latent class model, and with `Saturated` and covariates it agrees with R poLCA
  1.6.0.2 `poLCA(cbind(...) ~ x1 + x2, nclass = 4)` started from flexpydcm's estimates
  (log-likelihood within 1e-8, item probabilities 2.3e-7, coefficients 6.9e-7, `se="opg"`
  standard errors a relative 1.3e-7). Models with restricted items (DINA, ...) and the
  log-linear forms with covariates are not compared with another implementation as a whole;
  they are checked by reductions: with the constant only it gives
  the model without covariates (log-likelihood, item parameters and their standard errors),
  with a group indicator the two-group model of `with_groups` (`Saturated` and `Independent`:
  log-likelihood, posteriors, class proportions per group, and for `Independent` the
  coefficients and their standard errors from the multiple-group covariance by the delta
  method); the score of the marginal likelihood is 0 at the estimates, and simulated logistic
  regressions are recovered
- `benchmarks/compare_covariates.py` also checks the structural M-step of the higher-order
  latent regression (`HigherOrder` with covariates, slopes free and fixed) against R `optim`
  (BFGS) and `optimHess` on the same objective, with the integral over the ability computed
  independently by a trapezoid rule of 801 points (flexpydcm: 41 points): estimates agree to
  5e-8 and standard errors to 7e-7. The whole higher-order model with covariates is not
  compared with another implementation; it is checked by reductions (with the constant only
  it is `HigherOrder`; a shift of the ability is a shift of the intercepts, the reduction of a
  group indicator), by the score being 0 at the estimates and by the recovery of a simulated
  latent regression
- `benchmarks/compare_dif.py`: the DIF Wald test agrees with R GDINA `dif(SE.type = 3)` (when the
  covariance between groups is left out as in GDINA; flexpydcm includes it by default, which
  gives larger values), and the likelihood ratio test agrees with the log-likelihood difference
  from refitting in CDM with the item group-specific (`tests/test_dif.py`)
- `benchmarks/compare_sequential_dif.py`: group-specific items and DIF tests of the sequential
  DINA and G-DINA on `sim21seqDINA` in two random groups (item 14 lowered in the second), every
  item freed in turn with all its steps, against R GDINA. The likelihood ratio agrees to 2e-10
  with the log-likelihood difference of `GDINA(group =, sequential = TRUE)` fits in which the
  item of the second group is a virtual item of its own. GDINA's `dif(sequential = TRUE,
  SE.type = 3)` tests every step by itself without the covariance between groups; flexpydcm's
  statistic of a step computed that way agrees to a relative 2.4e-7. `dif()` tests an item
  once over its steps with the whole covariance, which `dif()` of GDINA does not report; it
  agrees to a relative 2.5e-7 with the same quadratic form computed in R from the estimates
  and the covariance of the model that GDINA's `dif()` fits. The likelihood ratio test
  flags item 14 (with the DINA also item 16) (`tests/test_sequential_dif.py`)
- `benchmarks/compare_q_validation.py`: the PVAF table and the suggested Q-matrix agree with R
  GDINA `Qval(method = "PVAF")`, and the p-values of the stepwise Wald tests (first step) and the
  suggested Q-matrix agree with `Qval(method = "wald")` (`tests/test_q_validation.py`). Three
  misspecified items return to their true q-vectors with both methods
- `benchmarks/compare_q_hull.py`: the Hull method against R cdmTools 1.0.6
  `valQ(iterative = "none")` on the data of `compare_q_validation.py`. At GDINA's estimates
  McFadden's R2 agrees to a relative 7e-7 and the ratios of slopes to 6e-9; with the PVAF the
  ratios agree to 3e-5 (cdmTools takes the PVAF from GDINA rounded to 8 digits). The hull
  vertices and the suggested Q-matrices are the same, also from flexpydcm's own fit
  (`tests/test_q_hull.py`). The strict identifiability conditions for the DINA model agree with
  `is.Qid(model = "DINA")` on 251 random Q-matrices, and the generic ones on the 237 that
  flexpydcm decides; the other cases of Gu & Xu (2021) are checked by the examples of the
  paper. `is.Qid()` for other models is not used as a reference (it does not test the
  diagonals of the two blocks of the sufficient condition). cdmTools was not installed but
  sourced from its CRAN package (see the benchmark)
- `benchmarks/compare_datasets.py`: on the bundled ECPE and fraction subtraction data, the
  log-likelihood, number of parameters, item probabilities, class proportions and person
  mastery probabilities agree with R GDINA `GDINA()` (`tests/test_datasets.py`; see
  [Comparison with R](#comparison-with-r))
- `benchmarks/compare_constraints.py`: fixed parameters agree with R CDM `gdina(delta.fixed =)`
  (a whole item fixed) and GDINA `GDINA(model = "UDF")` (interactions fixed at 0) in the
  log-likelihood (3e-10), the number of parameters and the item and class probabilities
  (`tests/test_constraints.py`). For parameters equal across items CDM's `delta.designmatrix`
  counts the same parameters but stops far below the maximum likelihood, so those fits are
  checked by the gradient of the marginal log-likelihood at the estimate and by a duplicated
  item, whose equal parameters reproduce the unconstrained fit
- `benchmarks/compare_sequential.py`: the sequential DINA, G-DINA and A-CDM (and G-DINA with
  5% missing responses) on GDINA's `sim21seqDINA` data against R GDINA `GDINA(sequential =
  TRUE)`: the log-likelihood agrees to 6e-11, the category probabilities to 3e-8, the class
  proportions to 7e-9, the mastery probabilities to 1.4e-7 and the OPG standard errors to a
  relative 5e-10 (`tests/test_sequential.py`)
- `benchmarks/compare_sequential_item_model_tests.py`: the tests of reduced models per step of
  the sequential G-DINA model on `sim21seqDINA` (13 steps requiring two or three attributes,
  also with 5% missing responses) against R GDINA `modelcomp()`. The Wald statistics agree
  with `modelcomp(method = "Wald", Wald.args = list(SE.type = 3))` to a relative 1e-10 at
  GDINA's estimates and to 7e-9 from flexpydcm's own fit, with the same degrees of freedom
  and Holm-adjusted p-values; the likelihood ratio statistics agree to 1.5e-10 with the
  deviance differences of the steps refitted in GDINA
  (`tests/test_sequential_item_model_tests.py`)
- `benchmarks/compare_sequential_q_validation.py`: Q-matrix validation of the sequential
  G-DINA on `sim21seqDINA` (the Q-matrix the data were simulated with, the same with 5% missing
  responses, and a Q-matrix with three wrong steps) against R GDINA `Qval()`. At GDINA's
  estimates the variances agree to a relative 1.3e-7, the PVAF to 3.1e-8 and the logarithms of
  the p-values of the stepwise Wald tests (first step) to 1e-8; from flexpydcm's own fit the
  PVAF agrees to 2.5e-10. The suggested Q-matrices are the same as `Qval(method = "PVAF")` and
  `Qval(method = "wald")` in every case. Stepwise Wald returns the simulated Q-matrix in all
  three cases; PVAF with the cutoff 0.95 differs from it in 7 to 9 of the 40 steps, as GDINA
  does (`tests/test_sequential_q_validation.py`)
- `benchmarks/compare_mcdina.py`: MC-DINA against R CDM `mcdina` (saturated attribute
  distribution) on CDM's `data.cdm01`, the same data with 5% missing responses, and simulated
  data with options sharing a q-vector: the log-likelihood agrees to 8e-8, the option
  probabilities to 4e-10, the class proportions to 2e-10 and the mastery probabilities to
  6e-9. With items that have no uncoded option, CDM's EM stops at a maximum 2300 below
  flexpydcm's; both form the same groups, and flexpydcm's likelihood at CDM's estimates is
  CDM's to 5e-11 (`tests/test_mcdina.py`). The delta-method standard errors are checked by
  two-option items, which reproduce the DINA fit and its standard errors
- `benchmarks/compare_longitudinal.py`: two time points against R CDM `gdina` called as R
  TDCM `tdcm()` does (the transition DCM), with tighter convergence. Without measurement
  invariance (simulated data) the log-likelihood agrees to 3e-6, the item probabilities to
  1.2e-5, the joint class proportions to 9e-7 and the mastery probabilities to 4e-5 (CDM
  stops a little early). On TDCM's `data.tdcm01` CDM stops at a local maximum 0.88 below
  flexpydcm's (the same likelihood; CDM's estimates are an EM fixed point). With invariance
  CDM's `delta.designmatrix` fit stops below the maximum and reports a log-likelihood that
  does not match its estimates; there flexpydcm's maximum is higher and its gradient vanishes.
  Three time points are checked by the likelihood of all paths of patterns and by the
  gradient at the estimate; two time points without invariance reproduce the G-DINA model
  over 2K attributes, standard errors included, and with monotone items the monotone G-DINA
  model over 2K attributes (`tests/test_longitudinal.py`)
- `benchmarks/compare_transitions.py`: restricted transitions. No forgetting (two time points,
  G-DINA per time point; A1 or both attributes) against R CDM `gdina` with TDCM's skill space
  without the forgotten patterns (as `tdcm(..., forget.att =)` builds it): started from
  flexpydcm's estimates CDM stays there (log-likelihood 2e-11, joint class proportions 2e-11,
  item probabilities 2e-5 as EM stops early along flat directions; same number of parameters);
  from its own start it stops 6e-6 below. Independent and homogeneous transitions (three time
  points, DINA; five combinations with and without forgetting) against the likelihood written
  out in R (forward algorithm) and maximised by `optim` from flexpydcm's estimates and from a
  fixed start: log-likelihood within 1e-10, item, initial, transition, learning and forgetting
  probabilities within 6e-8, and their standard errors (delta method from `optimHess`) within
  2e-8. With one attribute independent transitions reproduce the unrestricted fit, and with two
  time points homogeneous transitions do (`tests/test_transitions.py`)
- `tests/test_spcdm.py`: the sp-CDM, which R does not offer, checked without a reference
  implementation (the data of the paper's example are not public). On binary attributes it
  reproduces the G-DINA model (log-likelihood to 1e-8, estimates and standard errors to 1e-6).
  On simulated data (2 attributes with 3 levels, 18 items, 3000 persons) the three links and
  the G-DINA model over the dummy attributes `1{A >= m}` with a linear
  hierarchy (the same model, through the code of attribute hierarchies) reach the same
  maximum to 1e-6 with the same number of parameters; the log-likelihood recomputed from the
  reported parameters by the paper's Eq. 1 over all classes agrees to 1e-6, the gradient at
  the estimate is below 1e-4, and the pG-DINA (a special case) stays below. With 20000
  persons the item probabilities come back within 0.05 and the class proportions within 0.02
- `tests/test_fam.py`: the main-effects special cases of the sp-CDM (`FAM`), which R does not
  offer, checked without a reference implementation. On binary attributes every variant
  reproduces the ACDM, LLM and RRUM (log-likelihood to 1e-8). On simulated data (2 attributes
  with 3 levels, 18 items, 3000 persons, data from each variant) the identity and logit
  variants reach the maximum of the additive model over the dummy attributes `1{A >= m}` they
  use with a linear hierarchy to 1e-6, with the same number of parameters; the log-likelihoods
  are ordered pA-CDM (the ACDM on polytomous attributes) <= max- / min-fA-M <= fA-M <= sp-CDM;
  and the log-likelihood recomputed from the reported parameters over all classes agrees to
  1e-6. Where an estimate is at a probability bound, the dummy route can stop lower, since it
  also keeps the probabilities of the forbidden dummy patterns within the bounds. The
  min-fA-M has `sum(M - q) + 1` parameters, one fewer per attribute than the paper's count;
  the docstring of `FAM` gives the reading
- `tests/test_gdm_pa.py`: the GDM-PA (`GDM(required_level="maximum")`), checked without a
  reference implementation (R CDM's `gdm` multiplies the levels by the Q-matrix entries
  instead of capping them). With every required level at the highest level it reproduces the
  GDM (log-likelihood to 1e-8), and with every required level 1 the LLM of the indicators
  `1{A >= 1}` and the max-fA-M with the logit link (1e-6). On simulated data (2 attributes
  with 4 levels, 18 items, 4000 persons) it stays below the max-fA-M with the logit link, the
  log-likelihood recomputed from the reported parameters over all classes agrees to 1e-6,
  and the gradient at the estimate is below 1e-4
- `benchmarks/compare_polytomous.py`: polytomous attributes on simulated data. pG-DINA (the
  G-DINA and DINA models; 2 attributes with 3 levels, and 3 attributes with 3, 2 and 4 levels
  and 5% missing responses) against R GDINA `GDINA`: the log-likelihood agrees to 5e-11, the
  item probabilities to 7e-9, the class proportions to 2e-9 and the posterior level
  probabilities to 2e-8. The GDM (2 and 3 attributes with 3 levels, data from the GDM)
  against R CDM `gdm(irtmodel = "2PL", skillspace = "full")`: the likelihood has several
  local maxima, and CDM's EM (without starting values) stops 5.6 and 0.4 below flexpydcm's
  maximum, where the gradient is below 1e-6; flexpydcm's likelihood at CDM's estimates is
  CDM's to 3e-11, and CDM with the slopes fixed at flexpydcm's estimates reaches its
  log-likelihood, intercepts and class proportions to 3e-7 (`tests/test_polytomous.py`). On
  data from pG-DINA the default start stops 11 below CDM; with 20 starts (`EM(n_starts=20)`)
  flexpydcm reaches a maximum 6.4 above CDM, the one that EM started at CDM's estimates also
  reaches. With 50 starts (`--multi-start`) the 2-attribute case keeps the default start's
  maximum, and the 3-attribute case reaches one 0.10 higher (several maxima within 0.2, with
  near-empty classes). GDM on binary attributes reproduces the LLM
- `benchmarks/compare_tetrachoric.py`: tetrachoric structural models against R mvtnorm. No DCM
  package fits them by maximum likelihood (CDM's `gdina(HOGDINA = 1)` estimates the one-factor
  model from pairwise tetrachoric correlations and a least-squares factor analysis). The class
  proportions for 2 to 5 attributes (correlations up to 0.99) agree with `pmvnorm(algorithm =
  Miwa())` to 3e-10, except one 5-attribute case where Miwa's grid differs by 9e-6 from
  Genz-Bretz with `abseps = 1e-12`, which flexpydcm matches to 9e-9. Given class counts, the
  structural estimates agree with `optim` on Miwa's probabilities to 1e-7 (unstructured with 3
  and 4 attributes, one factor with free and equal loadings, and the posterior counts of a
  whole EM fit) (`tests/test_tetrachoric.py`)
- `benchmarks/compare_polytomous_higher_order.py`: the higher-order model of polytomous
  attributes. No DCM package is a reference: R GDINA's `att.dist = "higher.order"` treats the
  levels as binary (its pattern probabilities do not sum to one above level 1) and CDM has no
  polytomous higher-order model. Given class counts, the structural M-step is the generalised
  partial credit model (the 2PL for binary attributes) of the attribute patterns weighted by
  the counts, which R mirt fits on the same quadrature grid (`survey.weights`,
  `theta_lim = c(-6, 6)`). With free, equal and fixed slopes on 3 attributes with 3, 2 and 4
  levels, and with the posterior class counts of a whole EM fit to 6000 simulated persons,
  the structural log-likelihood agrees to 1e-10 and the intercepts and slopes to 3e-6
  (`tests/test_polytomous_higher_order.py`, which also checks the class proportions against a
  direct computation to 1e-13 and the recovery of simulated parameters)
- `benchmarks/compare_multilevel.py`: multilevel models against R glca 1.4.2's nonparametric
  multilevel latent class model (`glca(..., group =, nclass =, ncluster =)`, Vermunt, 2003). A
  G-DINA model whose items all require all K attributes is the unrestricted latent class model
  with 2^K classes, so the two agree up to labels: one attribute with 2 cluster classes and two
  attributes with 3 (unequal cluster sizes). From glca's default starts and from flexpydcm's
  estimates: log-likelihood, BIC, cluster class proportions, class proportions and item
  probabilities within 1e-10, same number of parameters. `tests/test_multilevel.py` also checks
  restricted items and `HigherOrder` within the classes, which glca cannot fit, by a
  brute-force log-likelihood, the stationarity of the EM estimate, the single-level fit with one
  person per cluster, and simulation. Standard errors are not compared
- `benchmarks/compare_bayes_net.py`: `BayesNet` against a direct maximum of the marginal
  likelihood in R. No R package fits it by maximum likelihood (CDM's `reduced.skillspace` fits
  log-linear coefficients by weighted least squares), so R writes the likelihood of a DINA model
  with the network from the edges and maximises it with `optim` (BFGS, analytic gradient). On a
  chain, a v-structure, a network with a hard hierarchy and a 4-attribute tree, the
  log-likelihood agrees to 1e-10, the item and conditional probabilities to 1e-7 and the
  standard errors (inverse numerical Hessian, delta method) to 4e-9. The model with no edges
  reproduces `Independent` and a complete DAG `Saturated` (with or without a hierarchy)
  (`tests/test_bayes_net.py`)
- `benchmarks/compare_mixture.py`: two-component mixtures against R CDM's `gdina` on the DCM
  with the component as one more attribute (saturated distribution; a G-DINA item freed across
  the components requires that attribute too, a freed DINA item has the design `1, Z, eta,
  eta*Z` through `Mj`, `method = "ML"`). Started from flexpydcm's estimates, CDM stays at them:
  log-likelihood within 1e-11, class and mixing proportions 1e-10, item probabilities 2e-5
  (EM stops early along flat directions), same number of parameters. From its default start
  CDM reaches the same maximum for the DINA mixture and a lower one (by 4.9) for the G-DINA
  mixture. The all-free G-DINA mixture also reproduces flexpydcm's own fit with the extra
  attribute (`tests/test_mixture.py`). Mixtures with other structural models are checked by
  the stationarity of their M-step and simulation only
- `benchmarks/compare_monotone.py`: monotone items against R GDINA `mono.constraint = TRUE`
  (ECPE with G-DINA; simulated data with G-DINA items of up to 4 attributes, some left free;
  DINA with two reversed items). The log-likelihood agrees to 5e-11 and 5e-8, and the item and
  class probabilities to 3e-7 (`tests/test_monotone.py`). With the reversed items GDINA's
  optimizer leaves masters 5e-7 below non-masters and stops at its iteration limit, 5e-4 above
  flexpydcm's log-likelihood, which keeps the order exactly. The constrained likelihood can
  have several local maxima; on noisy data the two programs, starting from different values,
  can stop at different ones
- `benchmarks/compare_person_fit.py`: the appropriateness tests against R CDM
  `personfit.appropriateness()` given flexpydcm's estimates (ECPE with G-DINA, also with
  missing responses, and fraction subtraction with DINA). The person log-likelihood agrees to
  5e-12, and where both reach the same maximum rho to 2e-6 and the statistic to 1e-4 (CDM uses
  finite differences). For 1.5% to 6.5% of persons CDM stops at a lower stationary point
  of the person likelihood, which can have several local maxima; flexpydcm searches a grid
  first and is never below CDM (`tests/test_person_fit.py`)
- Q-matrix estimation (`StochasticVB`): no numerical comparison. The authors' code is in Julia
  and the method is random, so `tests/test_q_estimation.py` checks instead that the evidence
  lower bound of a full batch equals that of `fit(..., method=VB())`, that the same seed gives
  the same result, that the true Q-matrix is kept when the search starts from it, and that the
  Q-matrix is recovered in simulated data under a small-scale condition of Oka & Okada (2023)
  (DINA, 3 attributes, 20 items, 1000 persons, guessing = slip = 0.2; at least 93% of the
  entries after aligning the attributes, as in the paper)
- Q-matrix estimation (`PenalizedEM`): no R package implements it, so there is no numerical
  comparison. `tests/test_q_penalized.py` checks the kernel against other computations: with
  no penalty and the coefficients outside the true q-vectors fixed at zero, the log-likelihood
  equals that of `fit()` with the G-DINA model (to 1e-6); the M-step of an item equals the
  solution of a general-purpose optimiser (scipy L-BFGS-B); at convergence the stationarity
  conditions of the penalised likelihood hold (lasso, SCAD and truncated lasso). In the design
  of Chen et al. (2015) (DINA, 18 items, 3 attributes, guessing = slip = 0.2) with 2000
  persons, SCAD and the truncated lasso return the true Q-matrix and the lasso at least 95%
  of its entries. The rule for the penalty weight (BIC after a refit) is flexpydcm's; the
  paper gives no formula
- `benchmarks/compare_q_factor.py`: the factor loading method against R cdmTools 1.0.6
  `estQ()`, psych `fa(fm = "uls", rotate = "oblimin")` and sirt `tetrachoric2()` on simulated
  data (DINA, 3 attributes, 20 items, 2000 persons): tetrachoric correlations to 3e-5 (sirt
  stops its iterations early), rotated loadings, communalities and factor correlations to
  4e-5 with 2, 3 and 4 factors, and the same Q-matrix with the item-mean and the factor-mean
  cut-off. The reference values are used by `tests/test_q_factor.py`. cdmTools' bootstrap of
  the Q-matrix and its `criterion = "loaddiff"` are not implemented
- Number of attributes: the eigenvalues of `parallel_analysis()` equal R's `eigen(cor(X))`;
  the permuted reference eigenvalues and the suggestion are not compared with cdmTools'
  `paK()` (different random numbers). `compare_n_attributes()` is not compared with cdmTools'
  `modelcompK()`, which validates the Q-matrices with the Hull method; its criteria are those
  of `fit()` with the same Q-matrix. On the simulated DINA data above (3 attributes)
  it suggests 4 attributes with the default G-DINA fit, whichever validation method is used:
  an item that requires two attributes together is described almost as well by one more
  attribute with fewer parameters. With `item_model=DINA()` and the PVAF or stepwise Wald
  validation it suggests 3. Treat its suggestion with care
- `benchmarks/compare_nonparametric.py`: `classify()` against R NPCDTools 1.3.0 `NPC()` and
  `GNPC()` on the ECPE and fraction subtraction data and on responses simulated from the A-CDM
  (4 attributes, 24 items, 400 persons). For NPC (Hamming and weighted Hamming with the AND
  gate, Hamming with the OR gate, and the penalised distance), the distances agree to 6e-13,
  the numbers of tied patterns are the same and so are the classes of every person without a
  tie. NPCDTools breaks ties at random, so GNPC is compared iteration by iteration: from
  NPCDTools' classes of the previous iteration, flexpydcm's ideal responses agree to 5e-16 and
  its classes of the persons without a tie are the same, in every iteration of all six runs
  (both starting classifications). Where NPCDTools gives the same result for every seed and no
  tie occurs (ECPE from NPC, the simulated data from the proportional start), the final
  classes, ideal responses and number of iterations are the same. Elsewhere the result depends
  on how the ties are broken: GNPC stops at a fixed point, and different draws reach different
  ones (on the fraction subtraction data from NPC, flexpydcm's total distance is 722.4 and
  NPCDTools' 751.2). flexpydcm keeps the current class of a person whose class is among the
  tied ones; NPCDTools redraws it, and on the fraction subtraction data from the proportional
  start it cycles until `max.iter`, while flexpydcm converges in 5 iterations at the same total
  distance (`tests/test_nonparametric.py`). Missing responses and the empty-group value have
  no reference in NPCDTools (which accepts no missing responses) and are checked by direct
  computation
- `benchmarks/simulate_nonparametric.py`: proportion of persons whose whole pattern is
  recovered (PAR), averaged over 50 replications (3 attributes, 20 items, uniform class
  proportions; DINA and A-CDM with guessing = slip = 0.2, G-DINA with random item
  probabilities). EM uses the saturated distribution and the MAP pattern.

  | model | N | NPC | GNPC | EM (true model) | EM (G-DINA) |
  |---|---:|---:|---:|---:|---:|
  | DINA | 30 | 0.827 | 0.820 | 0.788 | 0.741 |
  | DINA | 100 | 0.824 | 0.811 | 0.817 | 0.778 |
  | DINA | 500 | 0.828 | 0.815 | 0.828 | 0.822 |
  | A-CDM | 30 | 0.641 | 0.760 | 0.719 | 0.719 |
  | A-CDM | 100 | 0.631 | 0.764 | 0.723 | 0.702 |
  | A-CDM | 500 | 0.628 | 0.774 | 0.781 | 0.775 |
  | G-DINA | 30 | 0.641 | 0.774 | 0.725 | 0.725 |
  | G-DINA | 100 | 0.632 | 0.780 | 0.740 | 0.740 |
  | G-DINA | 500 | 0.641 | 0.785 | 0.803 | 0.803 |

  NPC suits DINA data only; GNPC classifies better than EM in small samples and nearly as well
  at N = 500, as reported by Chiu, Sun & Bian (2018)
- `benchmarks/compare_mcnpc_qr.py`: `MCNPC` and `refine_q_matrix()` against NPCDTools 1.3.0
  `MCNPC()` and `QR()`. MC-NPC on responses and option-level Q-matrices generated by NPCDTools
  (3 attributes with 4 options, 4 attributes with 5 options, 300 persons each, some
  distractors not nested in the key): the distances agree to 1e-14, and the ties and the
  classes of the persons without a tie are the same (ties counted up to rounding; NPCDTools
  compares the sums of its fractional weights exactly). QR is traced step by step on DINA data
  with 4 misspecified entries (3 attributes, 20 items, 500 persons) and on ECPE: from
  NPCDTools' Q-matrix and classes of every step, the RSS of the items and of every candidate
  q-vector agree exactly, and so do the updates. On the simulated data NPCDTools gives the
  same final Q-matrix with every seed, and so does flexpydcm: the true one. NPCDTools' `QR()`
  ignores its `gate` (always conjunctive) and stops when the summed RSS is unchanged over a
  sweep, which random ties can prevent; flexpydcm uses the gate of its `NPC` settings and stops
  after a sweep that changes no q-vector (`tests/test_mcnpc_qr.py`). The ordering of the coded
  options and the weights of MC-NPC follow NPCDTools; the article was not available to check
  them against
- `benchmarks/simulate_q_refinement.py`: recovery of a Q-matrix with 4 of its 60 entries
  flipped at random (DINA data, 3 attributes, 20 items, 50 replications). At N = 100, 99.5% of
  the flipped entries are corrected, 99.96% of the others kept and the true Q-matrix returned
  in 96% of the replications; at N = 500 in all of them
- `benchmarks/compare_variationaldcm.py`: variational Bayes against R variationalDCM. The
  reference values saved with `--write-reference` are used by `tests/test_variationaldcm.py`
  (the tests do not need R)
- `benchmarks/compare_vb_mcdina.py`: VB for the MC-DINA model against R variationalDCM
  `mc_dina` (simulated data, 500 persons, 12 items with 2 to 4 options). variationalDCM
  re-estimates its priors in every iteration, starts at random and reports a bound with the
  sign of two prior terms reversed, so two converged fits cannot be compared; single
  iterations are, exactly. From variationalDCM's state after 2 and after 40 iterations, one
  flexpydcm update gives the expected counts of its next iteration (6e-13), and flexpydcm's
  bound equals the one it reports once the sign is corrected (6e-12)
  (`tests/test_variationaldcm_mcdina.py`). The items are such that both packages form the
  same groups: variationalDCM puts every pattern that equals no coded q-vector in the group
  of the uncoded option, and does not model items without an uncoded option, or options
  sharing a q-vector, as one multinomial distribution per group. Without R,
  `tests/test_vb_mcdina.py` checks that every iteration and the bound equal a direct NumPy
  implementation with Dirichlet posteriors on the option probabilities (1e-8, also with
  missing responses and other priors), that items with two options give the DINA model's VB
  fit, that the bound increases monotonically, and that simulated option probabilities are
  recovered
- `tests/test_mc_rdina.py`: VB for the MC-rDINA model. No other package fits this model, so it
  is checked without a reference implementation: every iteration and the bound equal a direct
  NumPy implementation written per latent class from the model's definition (1e-9, with free
  and mixed free and "equal" items, also with missing responses and other priors); the bound
  never decreases, and at the fixed point its gradient with respect to the variational
  parameters vanishes (automatic differentiation, below 1e-6); with free effects and weak
  priors (sd 30) the option probabilities and class proportions are within 0.0065 of the
  MC-DINA EM estimates (simulated data, 6000 persons, 10 items), and the key-first and
  presentation orders give option probabilities within 0.002 of each other; with "equal"
  effects the ratios of the distractor probabilities do not depend on the class (1e-12), and
  the masters' option probabilities are the softmax of DeCarlo's utilities with the
  estimated `d` and the intercepts taken from the non-masters (1e-10); simulated parameters
  are recovered (20000 persons, correlation above 0.99), and the attribute patterns are
  classified about as well as with the true parameters
- `tests/test_mc_sdt.py`: VB for the MC-SDT model. The converged fits of both variants equal
  the author's Julia implementation (`StickBreakingVB` and `CollapsedStickBreakingVB` with
  exact updates; simulated data, 400 persons, 10 items of 3 to 5 options): `d` within 2e-4
  and the bound within 4e-8 for the mean field (the Julia fit stops on the relative change
  of the bound), and `b`, `d` and `lambda` within 1e-6 for the collapsed variant
  (`benchmarks/compare_mc_sdt_julia.py` writes the reference, so the test runs without
  Julia). Every update and the bound equal a direct NumPy implementation written per person
  and item (1e-9, also with missing responses and other priors); the mean-field bound never
  decreases and its gradient vanishes at the fixed point, and the collapsed fixed point
  solves its update equations (1e-10); the option probabilities are DeCarlo's softmax with
  the estimated `d` (1e-10); and simulated `d` and `lambda` are recovered up to the bias of
  the variational approximation (correlation above 0.6 and 0.75, the collapsed variant less
  biased than the mean field one)
- `benchmarks/compare_vb_hmdcm.py`: VB for longitudinal models against R variationalDCM
  `hm_dcm` (simulated data, 400 persons, 8 items per time point, item parameters per time
  point, variationalDCM's default priors given to flexpydcm's kernel). variationalDCM has one
  transition matrix for all time points, so the models are the same for two time points
  only. Two time points (saturated and DINA items): at variationalDCM's solution,
  flexpydcm's forward-backward pass gives its class memberships (6e-15) and expected
  transitions (2e-13), the bound equals the one it reports (5e-12), and one flexpydcm update
  moves the parameters by at most 1e-5 (variationalDCM's convergence); flexpydcm reaches the
  same bound. Three time points: the class memberships, expected transitions and the bound
  agree in the same way at its solution; the update of the transition parameters differs by
  design (flexpydcm's expected transitions summed over the pairs of time points are
  variationalDCM's). Reference values for `tests/test_variationaldcm_hmdcm.py`.
  Measurement invariance and missing time points have no R reference; without R,
  `tests/test_vb_longitudinal.py` checks that every iteration and the bound equal a direct
  NumPy implementation of the forward and backward recursions on the probability scale
  (1e-8; three time points with missing responses, with and without measurement
  invariance), that the bound is below the exact log evidence of a tiny problem (all paths
  enumerated), that it increases monotonically, that the fit tends to the cross-sectional
  VB fit when the second time point is unobserved and the transition prior is made strong,
  and that simulated parameters are recovered

## Development

See [CONTRIBUTING.md](https://github.com/takuizum/flexpydcm/blob/main/CONTRIBUTING.md) for the
development workflow (branches, CI, releases).

# flexpydcm

English | [日本語](https://takuizum.github.io/flexpydcm/ja/)

Diagnostic classification models (DCMs, also called cognitive diagnosis models, CDMs) in Python,
built on JAX. Item models of the G-DINA family are estimated by marginal maximum likelihood (EM)
or variational Bayes, with attribute mastery scoring, model fit, model comparison, Q-matrix
validation and estimation, DIF tests and linking of test forms.

- **Checked numerically**: features that R offers are compared with the R packages GDINA,
  CDM, variationalDCM and others. Features that R does not offer are implemented from the equations
  of their papers, and [accuracy and validation](accuracy.md)
  says how each was checked.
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

Optional extras: `pip install "flexpydcm[plot]"` adds matplotlib for the
[figures](guide.md#17-figures), `flexpydcm[polars]` polars input, and `flexpydcm[arviz]` the
conversion of Gibbs draws to ArviZ.

To use a GPU, install the CUDA build of `jax` first (see the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html)).

## Basic usage

The data are a DataFrame with one row per person and one column per item (0/1, missing as NaN)
and a Q-matrix with items as rows and attributes as columns (0/1). The example uses the bundled
ECPE data, so it runs as is.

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
  iterations: 169  converged: True
  log-likelihood: -42738.5606  parameters: 81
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
3   E1  morphosyntactic:cohesive     0.485  0.336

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
`LLM()` or `RRUM()`. The [user guide](guide.md) continues from
here with multiple groups, polytomous responses, longitudinal data and more, and the
[examples](examples.md) analyse real data, including model
comparison and fit.

## What you can do

| Area | What is available | Guide |
|---|---|---|
| **Item models** | G-DINA, log-linear CDM, DINA, DINO, ACDM, LLM, RRUM and your own; mixed in one test; monotone items, fixed and equal parameters | [item models](guide.md#2-specifying-a-model) |
| **Responses** | binary, polytomous (sequential model), multiple-choice (MC-DINA, MC-rDINA, MC-SDT), longitudinal (hidden Markov DCM); missing responses, sampling weights | [polytomous](guide.md#11-polytomous-responses), [multiple-choice](guide.md#12-multiple-choice-responses), [longitudinal](guide.md#13-longitudinal-data), [weights](guide.md#sampling-weights) |
| **Polytomous attributes** | pG-DINA, sp-CDM, fA-M, GDM | [polytomous attributes](guide.md#14-polytomous-attributes) |
| **Attribute distribution** | saturated, independent, log-linear, higher-order, tetrachoric, Bayesian network; attribute hierarchies, covariates | [attribute distribution](guide.md#8-the-distribution-of-the-attributes) |
| **Populations** | multiple groups, mixture models, multilevel models | [groups, mixtures, clusters](guide.md#10-groups-mixtures-and-clusters) |
| **Estimation** | marginal maximum likelihood by EM (standard errors, several starts, posterior modes), variational Bayes; experimental: Gibbs sampling | [EM](guide.md#3-fitting), [variational Bayes](guide.md#5-variational-bayes), [Gibbs sampling](guide.md#18-gibbs-sampling-experimental) |
| **Scoring and classification** | EAP, MAP, MLE, plausible values; classification accuracy and consistency, attribute reliability; nonparametric classification (NPC, GNPC, MC-NPC) | [scoring](guide.md#4-reading-the-results), [accuracy](guide.md#6-fit-and-classification-accuracy), [nonparametric](guide.md#15-nonparametric-classification) |
| **Fit and tests** | M2, RMSEA2 and SRMSR, item fit, person fit; model comparison, for the whole test and item by item; Wald, score and profile-likelihood inference, bootstrap | [fit](guide.md#6-fit-and-classification-accuracy), [comparing models](guide.md#7-comparing-models), [bootstrap](guide.md#bootstrap) |
| **DIF** | Wald and likelihood ratio tests, purification of the anchors, effect sizes | [DIF](guide.md#multiple-groups-and-dif) |
| **Linking and equating** | common items (fixed at bank values, screened for drift), linking of the ability of higher-order models, equating of total scores | [common items](guide.md#forms-with-common-items), [ability](guide.md#linking-the-ability-of-higher-order-models), [equating](guide.md#equating-total-scores) |
| **Q-matrix** | validation (PVAF, stepwise Wald, Hull method), refinement, identifiability, estimation from the responses, number of attributes | [Q-matrix](guide.md#9-the-q-matrix) |
| **Additional workflows** | classical item analysis, simulation, saving results as JSON, figures | [item analysis](guide.md#item-analysis-before-fitting), [saving](guide.md#saving-and-loading), [figures](guide.md#17-figures) |

Not every feature combines with every other yet: the [features](features.md) page lists
every feature with its limits, and which estimation methods each model has. If you come from R,
[for users of R GDINA and CDM](r_users.md) gives the
corresponding functions.

## Where to go next

- [User guide](guide.md): specifying and fitting models, reading
  the results, and how to use each feature
- [Tutorials and case studies](https://github.com/takuizum/flexpydcm-tutorials): notebooks by kind of
  analysis, with every result explained, ready to run on Google Colab
- [Examples](examples.md): analyses of the bundled data sets
- [Features](features.md): what flexpydcm can do, with the limits of
  each feature
- [API reference](reference.md): public classes and functions and
  their arguments
- [Accuracy and validation](accuracy.md): numerical comparisons with
  R, and how features without a reference implementation are checked
- [For users of R GDINA and CDM](r_users.md): R functions and
  arguments and their flexpydcm counterparts
- Source code, issues and releases: [GitHub](https://github.com/takuizum/flexpydcm)

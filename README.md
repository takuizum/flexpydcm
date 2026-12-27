# flexpydcm

English | [日本語](https://github.com/takuizum/flexpydcm/blob/main/README.ja.md)

[![PyPI](https://img.shields.io/pypi/v/flexpydcm)](https://pypi.org/project/flexpydcm/)
[![Python](https://img.shields.io/pypi/pyversions/flexpydcm)](https://pypi.org/project/flexpydcm/)
[![CI](https://github.com/takuizum/flexpydcm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/takuizum/flexpydcm/actions/workflows/ci.yml)
[![Docs](https://github.com/takuizum/flexpydcm/actions/workflows/docs.yml/badge.svg?branch=main)](https://takuizum.github.io/flexpydcm/)
[![License](https://img.shields.io/pypi/l/flexpydcm)](https://github.com/takuizum/flexpydcm/blob/main/LICENSE)

Diagnostic classification models (DCMs, also called cognitive diagnosis models, CDMs) in Python,
built on JAX. Item models of the G-DINA family are estimated by marginal maximum likelihood (EM)
or variational Bayes, with attribute mastery scoring, model fit, model comparison, Q-matrix
validation and DIF tests.

- **Checked numerically against R**: features that R offers are compared with the R packages GDINA,
  CDM, variationalDCM and others. Features that R does not offer are implemented from the equations
  of their papers, and [accuracy and validation](https://takuizum.github.io/flexpydcm/accuracy/)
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
`LLM()` or `RRUM()`. The [user guide](https://takuizum.github.io/flexpydcm/guide/) continues from
here with multiple groups, polytomous responses, longitudinal data and more, and the
[examples](https://takuizum.github.io/flexpydcm/examples/) analyse real data, including model
comparison and fit.

## Features

| Area | What is available |
|---|---|
| Item models | G-DINA, DINA, DINO, ACDM, LLM, RRUM; monotone items, fixed and equal parameters |
| Responses | binary, polytomous (sequential model), multiple-choice (MC-DINA, MC-rDINA, MC-SDT), longitudinal (hidden Markov DCM); missing responses |
| Polytomous attributes | pG-DINA, sp-CDM, fA-M, GDM |
| Attribute distribution | saturated, independent, log-linear, higher-order, tetrachoric, Bayesian network; attribute hierarchies, covariates |
| Populations | multiple groups, mixture models, multilevel models |
| Estimation | marginal maximum likelihood by EM (standard errors, several starts), variational Bayes |
| Scoring and classification | EAP, MAP, MLE, classification accuracy and consistency; nonparametric classification (NPC, GNPC, MC-NPC) |
| Fit and tests | M2, RMSEA2 and SRMSR, item fit, person fit, item-level model comparison, DIF |
| Q-matrix | validation (PVAF, stepwise Wald, Hull method), identifiability, estimation from the responses, number of attributes |

Not every feature combines with every other yet; [features](https://takuizum.github.io/flexpydcm/features/)
has the details and limits.

## Documentation

**<https://takuizum.github.io/flexpydcm/>**

- [User guide](https://takuizum.github.io/flexpydcm/guide/): specifying and fitting models, reading
  the results, and how to use each feature
- [Tutorials and case studies](https://github.com/takuizum/flexpydcm-tutorials): notebooks by kind of
  analysis, with every result explained, ready to run on Google Colab
- [Examples](https://takuizum.github.io/flexpydcm/examples/): analyses of the bundled data sets
- [Features](https://takuizum.github.io/flexpydcm/features/): what flexpydcm can do, with the limits
- [API reference](https://takuizum.github.io/flexpydcm/reference/): public classes and functions and
  their arguments
- [Accuracy and validation](https://takuizum.github.io/flexpydcm/accuracy/): numerical comparisons with
  R, and how features without a reference implementation are checked

## Feedback

Bug reports and questions are welcome on
[GitHub Issues](https://github.com/takuizum/flexpydcm/issues).

## License

[MIT](https://github.com/takuizum/flexpydcm/blob/main/LICENSE)

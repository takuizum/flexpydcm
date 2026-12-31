# Examples

English | [日本語](https://takuizum.github.io/flexpydcm/ja/examples/)

Two analyses of real data with the bundled data sets. The code on this page runs top to bottom as one
script. For the other features see the [user guide](guide.md). The
[tutorials](https://github.com/takuizum/flexpydcm-tutorials) analyse the same data in more
detail, in notebooks that run on Google Colab.

Bundled data sets (identical to the copies in R CDM and GDINA; the files come from the
MIT-licensed R package [edmdata](https://github.com/tmsalab/edmdata)):

| Function | Data | Size |
|---|---|---|
| `load_ecpe()` | Grammar section of the Examination for the Certificate of Proficiency in English (Templin & Hoffman, 2013). Attributes: morphosyntactic, cohesive and lexical rules | 2922 persons x 28 items, 3 attributes |
| `load_fraction_subtraction()` | Tatsuoka's fraction subtraction data, with the Q-matrix of de la Torre & Douglas (2004) | 536 persons x 20 items, 8 attributes |

## ECPE: model comparison and fit

Fit the G-DINA model and the more restrictive DINA model, and compare them:

```python
import jax

jax.config.update("jax_enable_x64", True)

from flexpydcm import DINA, GDINA, Model, fit, lr_test
from flexpydcm.datasets import load_ecpe

ecpe = load_ecpe()
df, q_matrix = ecpe.responses, ecpe.q_matrix

spec = Model.uniform(GDINA(), q_matrix=q_matrix)
res = fit(spec, df)  # G-DINA

dina = fit(Model.uniform(DINA(), q_matrix=q_matrix), df)
lr_test(dina, res).round(3)  # likelihood ratio test of nested models
```

```text
               loglik  n_params        aic        bic       x2    df    p
restricted -42841.492        63  85808.985  86185.726      NaN   NaN  NaN
full       -42738.561        81  85639.121  86123.503  205.864  18.0  0.0
```

AIC, BIC and the likelihood ratio test all prefer G-DINA. `compare_fits()` puts several models in
one table, with CAIC and SABIC, and tests each model against the one before it. The additive ACDM,
which lies between DINA and G-DINA, fits about as well as G-DINA with fewer parameters:

```python
from flexpydcm import ACDM, compare_fits

acdm = fit(Model.uniform(ACDM(), q_matrix=q_matrix), df)
compare_fits(dina, acdm, res, names=["DINA", "ACDM", "G-DINA"]).round(3)
```

```text
        n_params     loglik   deviance        aic        bic       caic      sabic       x2   df      p
DINA          63 -42841.492  85682.985  85808.985  86185.726  86248.726  85985.552      NaN  NaN    NaN
ACDM          72 -42745.488  85490.977  85634.977  86065.538  86137.538  85836.768  192.008  9.0  0.000
G-DINA        81 -42738.561  85477.121  85639.121  86123.503  86204.503  85866.136   13.855  9.0  0.128
```

The G-DINA model's limited-information fit and
classification accuracy:

```python
res.m2(df).round(3)  # M2, RMSEA2 with its 90% interval, SRMSR, TLI, CFI
res.classification_accuracy(df)  # classification accuracy and consistency
```

```text
        m2   df    p  rmsea  rmsea_5  rmsea_95  srmsr    tli    cfi
0  508.946  325  0.0  0.014    0.012     0.016  0.032  0.986  0.988

Classification accuracy and consistency
      attribute  accuracy  consistency
      (pattern)  0.755441     0.666876
morphosyntactic  0.898480     0.832105
       cohesive  0.856665     0.810735
        lexical  0.916607     0.854394
```

M2 is significant, but RMSEA2 = 0.014, SRMSR = 0.032, TLI = 0.986 and CFI = 0.988 indicate good
approximate fit. The attribute-level classification accuracy is 0.86 to 0.92.

Wald tests of whether G-DINA can be replaced by a reduced model (DINA, DINO, ACDM, LLM or RRUM)
item by item (with the outer-product-of-scores standard errors, as R GDINA with `SE.type = 3`):

```python
full = fit(spec, df, se="opg")
tests = full.item_model_tests()  # item, model, x2, df, p, adj_p
tests.head(5).round(3)
```

```text
  item model      x2  df      p  adj_p
0   E1  DINA   9.464   2  0.009  0.220
1   E1  DINO  19.053   2  0.000  0.002
2   E1  ACDM   2.048   1  0.152  1.000
3   E1   LLM   3.334   1  0.068  1.000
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

## Fraction subtraction: DINA and a higher-order model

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

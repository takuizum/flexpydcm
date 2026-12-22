# 分析例

[English](examples.md) | 日本語

同梱の実データを使った 2 つの分析例。このページのコードは、上から順に 1 つのスクリプトとして動く。ほかの機能は
[ユーザーガイド](guide.ja.md)を参照。

同梱のデータセット（どちらも R の CDM・GDINA に収録されているものと同一。ファイルは MIT ライセンスの R パッケージ
[edmdata](https://github.com/tmsalab/edmdata) から取った）:

| 関数 | データ | 規模 |
|---|---|---|
| `load_ecpe()` | ECPE（英語能力検定）の文法セクション（Templin & Hoffman, 2013）。属性は形態統語規則・結束規則・語彙規則 | 2922 人 × 28 項目、3 属性 |
| `load_fraction_subtraction()` | Tatsuoka の分数の引き算データ。Q 行列は de la Torre & Douglas (2004) | 536 人 × 20 項目、8 属性 |

## ECPE: モデル比較と適合度

G-DINA モデルと、より制約の強い DINA モデルを推定して比べる:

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
lr_test(dina, res).round(3)  # 入れ子のモデルの尤度比検定
```

```text
               loglik  n_params        aic        bic       x2    df    p
restricted -42841.496        63  85808.993  86185.734      NaN   NaN  NaN
full       -42738.561        81  85639.121  86123.503  205.871  18.0  0.0
```

AIC・BIC・尤度比検定のいずれも G-DINA を選ぶ。G-DINA の限定情報適合度と分類の精度:

```python
res.m2(df).round(3)  # M2, RMSEA2 と 90% 区間, SRMSR
res.classification_accuracy(df)  # 分類の精度と一貫性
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

M2 は有意だが RMSEA2 = 0.014、SRMSR = 0.032 で、近似的な適合はよい。属性ごとの分類精度は 0.86〜0.92。

項目ごとに、G-DINA を縮約モデル（DINA / DINO / ACDM / LLM / RRUM）に置き換えてよいかを Wald 検定で調べる
（標準誤差は R GDINA の既定と同じスコアの外積）:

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

1 属性だけを測る項目は G-DINA と縮約モデルが同じなので表に現れない。Q 行列の検証（PVAF; de la Torre &
Chiu, 2016）は、専門家の Q 行列に 2 か所の追加を提案する:

```python
check = res.validate_q_matrix(df)
check.changed  # 提案する Q 行列で変わった要素
```

```text
  item        attribute  original  suggested
0   E9  morphosyntactic         0          1
1  E13          lexical         0          1
```

## 分数の引き算: DINA と高次モデル

8 属性（256 クラス）の DINA モデル。DINA の項目確率は「必要な属性をすべて習得していない」と「すべて習得している」の
2 つなので、そこから当て推量（guessing）とうっかりミス（slip）が得られる:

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

256 クラスの割合を自由に推定する飽和モデル（255 パラメタ）の代わりに、属性が 1 つの連続的な能力に依存する
高次モデル（de la Torre & Douglas, 2004）を使う:

```python
ho = fit(spec.with_latent(HigherOrder(slopes="equal")), frac.responses)
ho.latent  # 属性ごとの切片と共通の傾き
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

BIC は 246 個少ないパラメタの高次モデルを選ぶ。

# flexpydcm

[English](https://github.com/takuizum/flexpydcm/blob/main/README.md) | 日本語

[![PyPI](https://img.shields.io/pypi/v/flexpydcm)](https://pypi.org/project/flexpydcm/)
[![Python](https://img.shields.io/pypi/pyversions/flexpydcm)](https://pypi.org/project/flexpydcm/)
[![CI](https://github.com/takuizum/flexpydcm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/takuizum/flexpydcm/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/flexpydcm)](https://github.com/takuizum/flexpydcm/blob/main/LICENSE)

Python + JAX による診断分類モデル（DCM / 認知診断モデル, CDM）のライブラリ。G-DINA 族の項目モデルを
周辺最尤法（EM）または変分ベイズで推定し、属性の習得状態の推定、適合度、モデル比較、Q 行列の検証、DIF まで
扱う。

- **R と数値照合済み**: R にある機能は R の GDINA・CDM・variationalDCM と数値で照合している
  （[R との数値比較](https://github.com/takuizum/flexpydcm/blob/main/README.ja.md#r-との数値比較)）。
  R に参照実装がない機能は論文の式から実装し、何で確かめたかを「検証」に書いている。
- **自動微分による標準誤差**: 情報行列・スコアは JAX の自動微分で厳密に求める。推定は JAX でコンパイルされ、
  GPU でも動く。
- **DataFrame で入出力**: 応答と Q 行列は pandas の DataFrame で渡し、推定値も DataFrame で返る。

> 開発中（0.x）。1.0.0 までは公開 API が変わりうる。

## インストール

Python 3.12 以上。

```bash
pip install flexpydcm  # または: uv add flexpydcm
```

GPU で使う場合は、先に CUDA 版の `jax` を入れる（[JAX のインストールガイド](https://docs.jax.dev/en/latest/installation.html)）。

## 基本的な使い方

データは 1 行 1 受検者・1 列 1 項目の DataFrame（0/1、欠測は NaN）と、行 = 項目・列 = 属性の Q 行列
（0/1）。以下は同梱の ECPE データ（後述）を使うので、そのまま動く。

```python
import jax

jax.config.update("jax_enable_x64", True)  # 倍精度が必須（ライブラリ側では設定を変えない）

from flexpydcm import GDINA, Model, fit
from flexpydcm.datasets import load_ecpe

ecpe = load_ecpe()
df, q_matrix = ecpe.responses, ecpe.q_matrix  # 2922 人 × 28 項目、28 項目 × 3 属性

spec = Model.uniform(GDINA(), q_matrix=q_matrix)  # 全項目に G-DINA モデル
res = fit(spec, df)  # 周辺最尤法 (EM)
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

`jax_enable_x64` はユーザーのグローバル設定なので、ライブラリは変更しない。`fit()` の前に一度有効にする
（無効のままだと `fit()` が `PrecisionError` を出す）。

**項目パラメタ**（標準誤差つき）と、属性パターンごとの正答確率:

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

**属性の習得状態**は `res.score()` で推定する。`"EAP"`（既定）は属性ごとの習得確率、`"MAP"` / `"MLE"` は
0/1 の属性パターン:

```python
res.score(df).head(3).round(3)  # 属性ごとの事後習得確率
res.score(df, method="MAP").value_counts()  # 推定された属性パターンの人数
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

ほかの項目モデルも同じように使える: `GDINA()` を `DINA()`, `DINO()`, `ACDM()`, `LLM()`, `RRUM()` に
置き換える。項目ごとに変える場合は `Model.from_items({"E1": DINA(), "E2": GDINA(), ...}, q_matrix=...)`。

## 分析例

同梱のデータセット（どちらも R の CDM・GDINA に収録されているものと同一。ファイルは MIT ライセンスの R パッケージ
[edmdata](https://github.com/tmsalab/edmdata) から取った）:

| 関数 | データ | 規模 |
|---|---|---|
| `load_ecpe()` | ECPE（英語能力検定）の文法セクション（Templin & Hoffman, 2013）。属性は形態統語規則・結束規則・語彙規則 | 2922 人 × 28 項目、3 属性 |
| `load_fraction_subtraction()` | Tatsuoka の分数の引き算データ。Q 行列は de la Torre & Douglas (2004) | 536 人 × 20 項目、8 属性 |

### ECPE: モデル比較と適合度

上の G-DINA の推定 `res` を、より制約の強い DINA モデルと比べる:

```python
from flexpydcm import DINA, lr_test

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

### 分数の引き算: DINA と高次モデル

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

## R との数値比較

同梱の 2 つのデータを flexpydcm と R の GDINA 2.13.2・CDM 8.3.14 で推定し（飽和した属性分布、収束判定
1e-10）、差の最大値を比べた（`benchmarks/compare_datasets.py`。R の結果は `tests/reference/datasets.json` に
保存し、`tests/test_datasets.py` が R なしで照合する）。

| データ / モデル | 対数尤度 | パラメタ数 | 対数尤度の差 (GDINA) | 項目の正答確率 | クラスの割合 | 受検者の習得確率 |
|---|---:|---:|---:|---:|---:|---:|
| ECPE / DINA | -42841.4909 | 63 | 1.5e-11 | 8.9e-12 | 8.3e-11 | 5.6e-10 |
| ECPE / DINO | -42920.3727 | 63 | 5.3e-10 | 7.4e-12 | 1.2e-10 | 8.3e-10 |
| ECPE / ACDM | -42745.4880 | 72 | 1.5e-11 | 5.7e-09 | 3.9e-09 | 4.2e-08 |
| ECPE / LLM | -42744.7574 | 72 | 2.9e-11 | 1.0e-08 | 5.0e-09 | 4.7e-08 |
| ECPE / RRUM | -42745.6425 | 72 | 7.3e-12 | 6.8e-09 | 5.7e-09 | 7.5e-08 |
| ECPE / G-DINA | -42738.5605 | 81 | 7.3e-12 | 3.0e-11 | 1.9e-12 | 7.8e-11 |
| 分数の引き算 / DINA | -4402.2997 | 295 | 2.7e-12 | 4.5e-11 | 1.6e-12 | 2.5e-10 |

右 3 列は GDINA との差の絶対値の最大値（項目 × 属性パターン、クラス、受検者 × 属性）。パラメタ数は GDINA・CDM と
一致する。CDM の対数尤度は ECPE の DINA・DINO で 3e-7 以内で一致し、ほかのモデルでは最大 0.022 ずれる。CDM が
別の量を計算しているためで、理由は 2 つある。

- G-DINA と分数の DINA では CDM の方が高い（7e-4 と 0.012）。flexpydcm と GDINA は項目の正答確率を
  `[1e-4, 1 - 1e-4]` に収め、CDM は収めない。これらの推定値にはその境界に張り付いたものがある。
  `EM(probability_bound=1e-12)` にすると flexpydcm は CDM と 5e-11 以内で一致する。
- ACDM・LLM・RRUM では CDM の方が低い（0.019、0.022、0.0014）。CDM の ACDM と LLM の既定の M ステップは
  リンク関数の尺度での重み付き最小二乗法（`method = "WLS"`）で、最尤法ではない。この M ステップを使った EM の
  不動点は CDM の値を 4e-6（ACDM）と 2e-9（LLM）以内で再現する。RRUM では CDM は期待度数に擬似度数を足した
  尤度を最大化する。この M ステップを再現すると CDM の値と 2e-6 以内で一致した（1 回限りの確認で、テストには
  入れていない）。CDM についての以上の理解はソースコードと上の再現によるもので、CDM を `method = "ML"` で
  動かした確認はしていない。

`tests/test_datasets.py` が最初の 2 つの再現を R なしで確かめる。

照合しているほかの機能（標準誤差、適合度、検定、多母集団、DIF、Q 行列の検証、変分ベイズ）は下の「検証」を参照。

## そのほかの使い方

以下の `spec`, `df`, `res` は手元のモデル・データ・推定結果。

```python
res.vcov  # 自由パラメタの共分散行列。行と列は res.free_parameters の順
res.item_fit(df)  # 項目ごと: 正答率の残差と、他項目との相関・対数オッズ比の最大 |z|
res.item_pair_fit(df)  # 項目対ごとの相関・対数オッズ比の残差
fit(spec, df, se="opg")  # 標準誤差: "hessian"（既定）/ "opg" / "sandwich"
full.item_model_tests(df, test="lr")  # 項目ごとに推定し直す尤度比検定
res.validate_q_matrix(df, method="stepwise_wald")  # stepwise Wald による Q 行列の検証
res.validate_q_matrix(df, method="hull")  # Hull 法。.hull に表
check_identifiability(q_matrix, model="dina")  # Q 行列が識別できる条件
res.person_fit(df)  # 受検者ごと: lz と、異常に高い / 低い反応の尤度比検定
```

変分ベイズ（決定論的な座標上昇法）:

```python
from flexpydcm import VB, BetaPrior

res = fit(spec, df, method=VB(item_prior=BetaPrior(1, 1)))
res.elbo  # 対数周辺尤度の下限（モデル比較に使える）
res.parameters  # DataFrame: item, param, mean, sd
res.item_probabilities  # DataFrame: item, pattern, probability, sd
```

応答だけから DINA モデルの Q 行列を推定する（Oka & Okada, 2023）。ミニバッチと Q 行列の初期値に乱数を使うので
シードが必須で、同じシードなら同じ結果になる。属性の並び順は任意:

```python
from flexpydcm import StochasticVB, align_q_matrix, estimate_q_matrix

est = estimate_q_matrix(df, n_attributes=3, method=StochasticVB(seed=0))
est.q_matrix  # DataFrame: 項目 × 属性
est.mean_q  # 反復の平均（丸める前）
aligned, order = align_q_matrix(est.q_matrix, q_matrix)  # 属性を参照の Q 行列の順に並べる
```

DINA モデルを仮定しない罰則付き尤度による推定（Chen, Liu, Xu & Ying, 2015）。各項目に全属性の飽和ロジット
モデルを当て、SCAD・lasso・truncated lasso の罰則で 0 にならなかった係数から Q 行列を読み取る。罰則の重みは
BIC で選ぶ。初期値に乱数を使うのでシードが必須:

```python
from flexpydcm import PenalizedEM

est = estimate_q_matrix(df, n_attributes=3, method=PenalizedEM(seed=0, penalty="scad"))
est.q_matrix  # DataFrame: 項目 × 属性
est.coefficients  # 罰則なしで推定し直した係数: intercept, A1, ..., A1:A2, ...
est.path  # 罰則の重みごとの非ゼロ係数の数・対数尤度・BIC
```

探索的因子分析による高速で決定論的な初期推定（Wang, Song & Ding, 2018 の discrete factor loading 法）と、
属性数の目安:

```python
from flexpydcm import FactorLoading, compare_n_attributes, parallel_analysis

est = estimate_q_matrix(df, n_attributes=3, method=FactorLoading())
est.q_matrix  # 項目の平均負荷量以上の負荷量を 1 とする
est.loadings  # quartimin 回転後の負荷量（四分相関、最小二乗法）

parallel_analysis(df, seed=0).n_attributes  # 固有値を並べ替えデータと比べる
comparison = compare_n_attributes(df, candidates=range(1, 6))  # 当てはめたモデルの AIC
comparison.table
```

項目パラメタも属性パターンの分布も推定しないノンパラメトリックな分類。EM には小さすぎる標本でも使える。
受検者を、理想反応が受検者の反応に最も近い属性パターンに分類する。NPC は DINA（`gate="and"`）または
DINO（`gate="or"`）モデルの理想反応とハミング距離を使う（Chiu & Douglas, 2013）。GNPC は一部の属性だけを
習得したパターンの理想反応を、分類と交互にデータから推定するので、G-DINA 族のどのモデルにも合う
（Chiu, Sun & Bian, 2018）。距離が同じパターンからは乱数で選び、シードで再現できる:

```python
from flexpydcm import GNPC, NPC, classify

npc = classify(df, q_matrix=q_matrix, method=NPC(distance="weighted_hamming"))
npc.patterns  # DataFrame: 受検者 × 属性（0/1）
npc.distances  # 受検者と各パターンの距離
npc.n_tied  # 最小の距離をとるパターンの数（2 以上なら乱数で選んだ）
gnpc = classify(df, q_matrix=q_matrix, method=GNPC(), seed=0)
gnpc.ideal_responses  # 推定した理想反応: パターン × 項目
gnpc.history  # 反復ごと: changed（クラスが変わった受検者の割合）, total_distance
```

MC-NPC は、錯乱肢を属性にコード化した多肢選択式の反応を分類する（Wang, Chiu & Köhn, 2023）。Q 行列は
`Model.mc_dina()` と同じく (項目, 選択肢) を索引とする選択肢ごとの行列で、コード化した錯乱肢が正答肢に
入れ子になっている必要はない。Q 行列の精緻化（QR; Chiu, 2013）は、NPC の分類のもとで残差平方和が最も大きい
項目の q ベクトルを、それを最小にするものに置き換えることを項目ごとに繰り返し、暫定の Q 行列を修正する:

```python
from flexpydcm import MCNPC, refine_q_matrix

mc = classify(choices, q_matrix=option_q, method=MCNPC(keys={"item5": 3}))
mc.ideal_responses  # 理想の選択肢: パターン × 項目（NaN はコード化していないどの選択肢でもよい）
refined = refine_q_matrix(df, q_matrix=q_matrix)
refined.q_matrix  # 精緻化した Q 行列
refined.modified  # 変更した要素: item, attribute, initial, refined
```

構造モデル（属性パターンの分布）と属性階層:

```python
from flexpydcm import BayesNet, HigherOrder, Independent, LogLinear, Tetrachoric

res = fit(spec.with_latent(HigherOrder(slopes="equal")), df)  # 高次モデル
res.latent  # DataFrame: param, estimate, se（切片・傾き）
fit(spec.with_latent(Independent()), df)  # 属性が独立
fit(spec.with_latent(LogLinear(max_order=2)), df)  # 対数線形（2次の交互作用まで）
# ベイジアンネットワーク（ソフトな階層）: P(習得 | 親)、行は A2|A1=0, A2|A1=1, ...
fit(spec.with_latent(BayesNet(edges=[("A1", "A2"), ("A2", "A3")])), df)
# 多変量正規を二値化したモデル: 閾値と相関（corr[A1,A2], ...）
fit(spec.with_latent(Tetrachoric()), df)
fit(spec.with_latent(Tetrachoric(structure="one_factor")), df)  # 閾値と負荷量

# 属性階層: A1 を習得していないと A2 は習得できない、…
fit(spec.with_hierarchy([("A1", "A2"), ("A2", "A3")]), df)
```

項目パラメタの固定と、項目間の等値（名前は `res.parameters` と同じで、値は項目のリンク関数の尺度）:

```python
fit(spec.fix(item="q3", intercept=0.1), df)  # q3 の切片を 0.1 に固定
fit(spec.fix(item="q3", **{"A1:A2": 0.0}), df)  # 交互作用を除く
fit(spec.equal_across_items(items=None, params=["intercept"]), df)  # 当て推量を全項目で共通に
```

単調な項目（属性が増えても正答確率が下がらない。DINA では当て推量 < 1 − slip）:

```python
fit(Model.uniform(GDINA(monotone=True), q_matrix=q_matrix), df)
```

多値反応 `0, 1, ..., H` は sequential モデルで扱う（Ma & de la Torre, 2016）。Q 行列は 1 行が 1 段階で、
インデックスは (item, step):

```python
import pandas as pd

q_seq = pd.DataFrame(
    [[1, 0], [0, 1], [1, 1]],
    index=pd.MultiIndex.from_tuples([("q1", 1), ("q1", 2), ("q2", 1)], names=["item", "step"]),
    columns=["A1", "A2"],
)
spec_seq = Model.sequential(GDINA(), q_matrix=q_seq)
res = fit(spec_seq, df_poly)  # q1 は {0, 1, 2}, q2 は {0, 1}
res.parameters  # item, step, param, estimate, se
res.category_probs  # P(X_j = h | クラス)。インデックスは (item, category)
fit(spec_seq, df_poly, se="opg").item_model_tests()  # 段階ごと: item, step, model, x2, df, ...
res.validate_q_matrix(df_poly, method="stepwise_wald").q_matrix  # 1 行が (item, step)
```

多肢選択の反応は MC-DINA モデルで扱う（de la Torre, 2009）。Q 行列は 1 行が 1 選択肢で、インデックスは
(item, option)。属性に対応づけない誤答選択肢は 0 の行にし、正答（key）の q ベクトルは他の選択肢の q ベクトルを含む:

```python
q_mc = pd.DataFrame(
    [[0, 0], [1, 0], [1, 1], [0, 0], [0, 1]],
    index=pd.MultiIndex.from_tuples(
        [("q1", 1), ("q1", 2), ("q1", 3), ("q2", 1), ("q2", 2)], names=["item", "option"]
    ),
    columns=["A1", "A2"],
)
res = fit(Model.mc_dina(q_matrix=q_mc), df_mc)  # 反応は選択肢のコード
res.parameters  # item, group（そのグループに対応する選択肢）, option, estimate, se
res.category_probs  # P(X_j = 選択肢 | クラス)
vb = fit(Model.mc_dina(q_matrix=q_mc), df_mc, method=VB())  # 選択肢の確率に Dirichlet 事前分布
vb.parameters  # item, group, option, mean, sd
```

MC-rDINA モデル（DeCarlo, 2025）は項目パラメタを logit 尺度で持ち、錯乱肢ごとに正答に対する効用
`b + d *（正答の属性を持つか）` を持つ。flexpydcm は、隣り合う選択肢の効用の差による stick-breaking（既定は正答が先）で
このモデルを書き、Pólya-Gamma 拡張でパラメタの事後分布を正規分布で求める（VB のみ）。これが DeCarlo の softmax の
モデルを座標を変えて書いたものになるのは、錯乱肢を属性に対応づけないときだけなので、そうした項目だけを受け付ける:

```python
from flexpydcm import NormalPrior

q_r = pd.DataFrame(
    [[0, 0], [0, 0], [1, 1], [0, 0], [0, 1]], index=q_mc.index, columns=["A1", "A2"]
)  # 属性に対応づけるのは正答だけ
spec_r = Model.mc_rdina(q_matrix=q_r)  # distractor_discrimination="free", order="key_first"
vb_r = fit(spec_r, df_mc, method=VB(discrimination_prior=NormalPrior(0, 2)))
vb_r.parameters  # item, param (intercept, discrimination), option, mean, sd
vb_r.monotonicity  # 属性を持つ人のほうが正答を選ぶか（強制はしない）
Model.mc_rdina(
    q_matrix=q_r, distractor_discrimination="equal"
)  # 属性は正答の選択にだけ効く。項目ごとなら {"q1": "equal"}
```

多肢選択の信号検出（MC-SDT）モデル（DeCarlo, 2021）は属性を持たない。受検者は項目の正答を知っているか
いないかのどちらかで、知っている確率 `lambda` を受検者ごとに持ち、知っていると正答の効用が `d` だけ上がる。
`fit_mc_sdt` は、正答を先にした同じ stick-breaking と Pólya-Gamma の VB で推定する（DeCarlo の softmax の
モデルを座標を変えて書いたもので、`d` は同じ）:

```python
from flexpydcm import fit_mc_sdt

sdt = fit_mc_sdt(df_mc, keys={"q1": 3, "q2": 2})  # inference="collapsed"（既定）か "mean_field"
sdt.parameters  # item, param (intercept, discrimination), option, mean, sd
sdt.abilities  # 受検者ごとの lambda の事後分布: mean, sd, a, b
sdt.knowledge  # 受検者と項目ごとの q(正答を知っている)
sdt.option_probs  # P(選択肢 | 知らない, 知っている)
```

縦断データは隠れマルコフ DCM で扱う。時点の間で属性パターンが 1 次マルコフ連鎖に従う（2 時点なら遷移 DCM と同じ）。
データは項目と時点ごとに 1 列で、列名は `f"{item}_{time}"`:

```python
long = spec.longitudinal(times=["pre", "post"])  # invariant=False で時点ごとの項目パラメタ
res = fit(long, df_long)  # 列は q1_pre, ..., q1_post, ...
res.transitions  # from_time, to_time, from, to, probability
res.attribute_transitions  # P(t + 1 時点の属性 | t 時点の属性)
res.attributes  # time, attribute, prevalence
res.score(df_long)  # 受検者ごとの習得確率。列は (time, attribute)
vb = fit(long, df_long, method=VB())  # 遷移行列の各行に Dirichlet 事前分布
vb.transitions  # ..., probability（事後平均）, sd

# 遷移の制約（EM）
spec.longitudinal(times=3, no_forgetting=["A1"])  # A1 は一度習得したら失わない
spec.longitudinal(times=3, transitions="independent")  # 属性ごとの習得・忘却の確率
spec.longitudinal(times=3, homogeneous=True)  # すべての時点の間で同じ遷移
res.attribute_transition_params  # "independent" のとき: 習得・忘却の確率と SE
```

多値属性（水準 `0, ..., M_k - 1`）では、Q 行列の要素は項目が求める水準。G-DINA 系のモデルは「水準が求める水準以上」の
指示変数を使い（pG-DINA; Chen & de la Torre, 2013）、`SPCDM`（飽和した多値属性 CDM; de la Torre, Qiu & Santos, 2025）は
必要な属性の水準ごとに効果を持ち、`GDM`（von Davier, 2008）は水準そのものを logit 尺度で使う:

```python
import numpy as np
from flexpydcm import EM, FAM, GDM, SPCDM

q_levels = np.array([[1, 0], [2, 0], [0, 1], [2, 1], [1, 2]])
res = fit(Model.uniform(GDINA(), q_matrix=q_levels, attribute_levels=3), df)
res.attributes  # attribute, level, proportion
res.score(df)  # 受検者ごとの各水準の確率。列は (attribute, level)
res.score(df, method="MAP")  # 水準
sp = fit(Model.uniform(SPCDM(), q_matrix=q_levels, attribute_levels=3), df)  # prod M_k 個
fam = Model.uniform(FAM(required_level="maximum"), q_matrix=q_levels, attribute_levels=3)
gdm = Model.uniform(GDM(), q_matrix=(q_levels > 0).astype(int), attribute_levels=3)
res = fit(gdm, df, method=EM(n_starts=20, seed=1))  # 局所最大が複数あるので 20 個の初期値を試す
res.starts  # 初期値ごとの対数尤度
res = fit(gdm, df, method=EM(track=True))  # 反復ごとの履歴を記録（VB(track=True) も同様）
res.history.trace  # iter, loglik, max_change
res.history.parameters  # iter, item, param, estimate
```

多母集団（群ごとに属性の分布を推定。項目パラメタは既定で群の間で共通）:

```python
from flexpydcm import Saturated

grouped = spec.with_groups(grade4=Saturated(), grade5=Saturated())
res = fit(grouped, df, group=df_group)  # df_group: 受検者ごとの群ラベル
res.classes  # DataFrame: group, pattern, proportion
fit(grouped.free_across_groups(items=["q3", "q7"]), df, group=df_group)  # q3, q7 は群ごとに推定
res.score(df, group=df_group)
res.dif(df, group=df_group)  # 項目ごとの DIF 検定: item, converged, x2, df, p, adj_p
```

混合モデル（観測されない群。成分のラベルが入れ替わりうるので多重スタートで推定する）:

```python
mix = spec.with_mixture(2).free_across_groups(items=["q3", "q7"])  # q3, q7 は成分ごとに推定
res = fit(mix, df, method=EM(n_starts=20, seed=1))
res.mixture_probs  # DataFrame: component, proportion（大きい順）
res.component_membership(df)  # 受検者ごとの成分の事後確率
res.classes  # DataFrame: component, pattern, proportion
```

構造モデルへの個人の共変量（潜在クラス回帰。`df_person` は受検者ごとに 1 行で `df` と同じ順、数値の列）:

```python
regressed = spec.with_latent(Independent()).with_covariates(["grade", "female"])
res = fit(regressed, df, covariates=df_person)
res.latent  # DataFrame: param, covariate, estimate, se（属性ごとのロジスティック回帰）
res.prior_class_probs(df_person)  # 受検者ごとのクラスの割合
res.score(df, covariates=df_person)  # 受検者ごとの事前分布で推定
# HigherOrder: 能力を共変量に回帰する（theta ~ N(x'gamma, 1)）
fit(spec.with_latent(HigherOrder()).with_covariates(["grade"]), df, covariates=df_person)
```

マルチレベルモデル（学校などのクラスタに受検者が属し、クラスタは潜在的なクラスタクラスごとに属性の分布を持つ）:

```python
ml = spec.with_clusters(2)
res = fit(ml, df, cluster=df_school, method=EM(n_starts=10, seed=1))
res.cluster_classes  # DataFrame: cluster_class, proportion（大きい順）
res.cluster_membership  # クラスタごとのクラスタクラスの事後確率
res.classes  # DataFrame: cluster_class, pattern, proportion
```

## 現在の機能

- 項目モデル: `GDINA`（リンク関数 identity / logit / log）, `DINA`, `DINO`, `ACDM`, `LLM`, `RRUM`, `GDM`,
  `SPCDM` と `FAM`（リンク関数 identity / logit / log）
- 多値属性（`attribute_levels`）。G-DINA 系のモデルは pG-DINA（求める水準に達したかの指示変数）、`SPCDM` は飽和した多値属性
  CDM（sp-CDM。必要な属性の水準とその組み合わせごとに効果を持つ。2 値属性では G-DINA モデル）、`FAM` はその主効果だけのモデル
  （identity リンクで fA-M、logit リンクで交互作用なしの logit sp-CDM、log リンクで RUM-PA。2 値属性では ACDM・LLM・RRUM）で、
  求める水準を上限（`required_level="maximum"`、max-fA-M）や下限（`"minimum"`、min-fA-M）にもできる。`GDM` は水準を等間隔とした
  2PL 型の一般診断モデルで、求める水準で上限を切ることもできる（`GDM(required_level="maximum")`。GDM-PA:
  logit P = delta_0 + sum_k delta_k min(q_jk, alpha_k)）。クラスをよく識別しないデータ（属性・水準ごとの項目が少ない）では sp-CDM の尤度に極大が複数
  あることがあるので、複数の初期値（`EM(n_starts=...)`）を試す。EM のみで、属性の分布は飽和モデルか高次モデル（`HigherOrder`。多値の属性は隣接カテゴリの
  ロジット。Zhan, Wang & Li, 2020）。VB、ほかの属性の分布、属性の階層、多母集団、固定・等値のパラメタ、
  単調な項目、多値反応・縦断データ、診断（`item_fit`, `m2`, `person_fit`, `classification_accuracy`,
  `item_model_tests`, `dif`, `validate_q_matrix`）とはまだ併用できない
- 項目パラメタの固定（`Model.fix`）と項目間の等値（`Model.equal_across_items`）。EM のみで、制約でつながる項目は
  合同に推定する。VB、群別にした項目、`item_model_tests`・`dif`・`validate_q_matrix` とはまだ併用できない
- 多値反応の sequential モデル（`Model.sequential`）。各段階は、前の段階を通過した人だけが答える 2 値の項目モデル
  （G-DINA, DINA, ACDM など）。EM のみ。`item_model_tests()` は 2 つ以上の属性を要する段階ごとに検定し、
  `validate_q_matrix()` は段階ごとの q ベクトルを検証し（PVAF と stepwise Wald）、`m2()` は項目得点の
  限定情報の適合度を返す。多母集団では項目を全段階まとめて群別にでき（`free_across_groups`）、`dif()` は
  項目ごとに全段階をまとめて検定する。固定・等値のパラメタ、2 値反応を前提にしたほかの診断（`item_fit`,
  `person_fit`）とはまだ併用できない
- 多肢選択の MC-DINA モデル（`Model.mc_dina`）。属性パターンを、q ベクトルが一致する選択肢でグループに分け、
  グループごとに選択肢の確率を持つ。選択肢の確率を逐次的な形に書き直して推定する。EM（選択肢の確率の標準誤差は
  デルタ法）と、グループごとの選択肢の確率に Dirichlet 事前分布を置く VB（`VB(option_prior=...)`;
  Yamaguchi, 2020）。固定・等値のパラメタ、群別にした項目、2 値反応を前提にした診断とはまだ併用できない
- 錯乱肢を属性に対応づけない項目の MC-rDINA モデル（`Model.mc_rdina`; DeCarlo, 2025）。正答を参照の選択肢とし、
  錯乱肢ごとに切片 `b` と正答の属性の効果 `d`（項目ごとに、錯乱肢ごとに自由か、すべて等しい）を持つ。選択肢は
  隣り合う選択肢の効用の差による stick-breaking（正答が先か提示順）で選ばれ、Pólya-Gamma 拡張で更新が閉形式になり、
  パラメタの事後分布を正規分布で求める（VB のみ）。受け付ける設定では DeCarlo の softmax の形と同じ選択肢の確率になる:
  効果が自由なとき（どの順序でも。MC-DINA モデルと同じ尤度で、`b` と `d` は DeCarlo とは別の座標）と、効果が等しく
  正答が先のとき（`d` は同じ）。属性に対応づけた錯乱肢、効果のグループ、正答が先でない順序での等しい効果は、
  softmax の形とは別の制約になるので受け付けない。単調性は報告するだけで強制しない（`monotonicity`）。多母集団、
  構造化した属性の分布、`simulate`、2 値反応を前提にした診断とはまだ併用できない
- 多肢選択の信号検出モデル（`fit_mc_sdt`; DeCarlo, 2021）。受検者は受検者ごとの確率 `lambda`（Beta 事前分布）で
  項目の正答を知っており、知っていると正答の効用が `d` だけ上がる。正答を先にした stick-breaking と Pólya-Gamma 拡張
  （Itamiya, 2026）で、`b` と `d` の事後分布を正規分布で求める。`lambda` を積分消去する方法
  （`inference="collapsed"`、既定。Teh et al., 2006 の leave-one-out の Pólya urn を 0 次の近似で使う）と、`lambda` に
  Beta の因子を置く方法（`"mean_field"`。ELBO は減らない）がある。`lambda` と知識状態を分ける平均場近似は `d` を
  大きく過大に推定する。collapsed のほうが偏りは小さいが、なお過大である。どちらも項目が少ないほど偏りが大きくなるので、
  `d` は、特に項目が少ないときは、この偏りを踏まえて読む。シミュレーション（1500 人、4 択、真の `d` は 1.5〜3、
  各 5 データセット。`benchmarks/simulate_mc_sdt_bias.py`）での `d` の偏りの平均:

  | 項目数 | `"collapsed"` | `"mean_field"` |
  |---:|---:|---:|
  | 8 | 1.13 | 3.71 |
  | 15 | 0.94 | 2.58 |
  | 30 | 0.70 | 1.64 |
  | 60 | 0.48 | 0.99 |

- 縦断データの隠れマルコフ DCM（`Model.longitudinal`）。最初の時点のクラスの割合と、隣り合う時点の組ごとの遷移行列を、
  前向き・後ろ向きアルゴリズムの EM（項目パラメタの標準誤差つき）か、最初の時点の割合と遷移行列の各行に Dirichlet
  事前分布を置く VB（`VB(transition_prior=...)`; Yamaguchi & Martinez, 2024。項目は `GDINA`, `DINA`, `DINO`）で
  推定する。項目パラメタは時点の間で共通か時点ごと。途中の時点の欠測も扱える。遷移には制約を置ける（EM のみ）:
  指定した属性の忘却なし（構造的なゼロ）、属性ごとに独立な遷移（属性ごとの習得と忘却の確率）、時点の間で共通の遷移。
  どの組み合わせでも M ステップは閉形式で、SE も出す。多母集団、属性の階層、固定・等値のパラメタ、横断データ用の診断とは
  まだ併用できない
- 単調な項目（`GDINA`・`DINA`・`DINO` の `monotone=True`）。EM のみ。M ステップは属性パターンの順序のもとでの正答率の
  単調回帰（isotonic regression）で、順序制約のもとでの厳密な最大化になる。G-DINA は必要な属性が 4 つまでの項目。
  標準誤差は順序制約を考慮しない（制約のない項目と同じ計算）。制約付きの尤度には複数の極大がありうる
- 推定法
  - `EM`: 周辺最尤法。共分散（`res.vcov`）は自動微分で求めた観測情報行列（`se="hessian"`）、スコアの外積
    （`"opg"`）またはサンドイッチ型（`"sandwich"`）。多重初期値（`EM(n_starts=..., seed=...)`）: ランダムな初期値から
    短い EM を回し、よいものだけ収束まで続けて最も高い最大値を採る（`res.starts`）。縦断モデルでは遷移行列の各行も
    ランダムに引く
  - `EM` の事後モード・初期値・習得率の固定: `EM(item_prior=BetaPrior(a, b))`（全項目に 1 つ、または項目名から
    事前分布への対応）と `EM(class_prior=DirichletPrior(alpha))` で、最尤推定値の代わりに事後モード（MAP）を求める。
    M ステップは閉形式（形状母数は 1 以上。項目の事前分布は G-DINA・DINA・DINO の項目、クラスの事前分布は飽和モデル）で、
    標準誤差は対数事後分布の Hessian から求める。`EM(init=res)` は同じモデルの前の推定結果から始める。
    `EM(fixed_mastery={"A4": 0.4})` は 1 つの属性の習得率を固定する（単一母集団・飽和モデル・`se=None`）。値を変えて
    推定すればプロファイル尤度になる。この事後モードを推定する R のパッケージはないので、M ステップの式から NumPy で
    書いた EM と比べて確かめた（1e-8 で不動点になり、対数尤度が一致する）
  - `VB`: 平均場変分ベイズ（Beta / Dirichlet 共役事前分布）。`GDINA`, `DINA`, `DINO`、MC-DINA モデル、
    縦断モデル（受検者の時点間のクラスの依存は近似に残す）に対応。MC-rDINA モデルでは効用に正規事前分布を置き、stick-breaking と
    Pólya-Gamma 拡張で推定する
  - 長い推定の監視: `fit(..., progress=True)` は `stderr` に 1 行（反復・対数尤度または ELBO・最大変化量）を上書き表示する
    （端末以外では要約行のみ。`FLEXPYDCM_PROGRESS=0` で無効化）。`fit(..., verbose=1)` は段階ごとに、`verbose=2` は反復・初期値ごとに
    `flexpydcm` ロガーへ記録を出す。どちらも推定値は変わらない
- 構造モデル: `Saturated`（既定）, `Independent`, `LogLinear`, `HigherOrder`（傾きは free / equal / fixed。多値属性にも使える）,
  `Tetrachoric`（属性を多変量正規の二値化とみなす。Hartz, 2002; Templin et al., 2008。属性 2〜5 個の構造なしの相関行列を
  Plackett の恒等式と Gauss-Legendre 求積で計算するか、1 因子。閾値・相関・負荷量をデルタ法の SE つきで報告）,
  `BayesNet`（属性の DAG と制約のない条件付き確率表。ソフトな階層。M ステップは閉形式。属性階層と併用するときは、
  前提の属性を親にする）。
  `Model.with_hierarchy` による属性階層（許容パターンの制限）はどの分布とも併用可。禁止されたパターンでしか
  使われない項目パラメタは識別されないので除く（`n_params` に数えない）
  - `VB` は `Saturated`（属性階層つきも可）のみ
- 構造モデルの共変量: `Model.with_covariates` と `fit(..., covariates=DataFrame)` で、受検者ごとのクラスの割合を
  数値の共変量で表す（Dayton & Macready, 1988; Bandeen-Roche et al., 1997）。`Saturated` では属性をひとつも
  習得していないパターンを基準とする多項ロジット、`Independent`・`LogLinear` では主効果を共変量の線形関数とし、
  交互作用には共変量を入れない。`HigherOrder` では能力を共変量に回帰する潜在回帰（θ_i ~ N(x_i'γ, 1)。切片なし。
  求積点を受検者ごとの平均にずらす。共変量が属性に逆向きに効くと、傾きが 0 に、γ が無限大に向かい、`fit` が警告する）。EM で、標準誤差（`hessian`・`opg`・`sandwich`）つき。`score()` と
  `prior_class_probs()` は共変量を受け取る。多母集団、属性の階層、多値属性、縦断モデル、
  マルチレベルモデル、`VB` とはまだ併用できない。全員に共通のクラスの割合を前提にする診断（適合度、分類精度、項目モデルの検定、
  個人適合度、Q 行列の検証）はエラーになる。共変量は標準化せず、カテゴリ変数は数値に直して渡す
- 多母集団: `Model.with_groups` で群ごとの潜在分布、`free_across_groups` で群別の項目パラメタ
  （George & Robitzsch, 2014）。EM のみ。適合度・分類精度・`item_model_tests` は単一母集団のみ
- 混合モデル（`Model.with_mixture`）: 観測されない成分ごとに属性の分布（`Saturated`・`Independent`・`LogLinear`・`HigherOrder`）と、`free_across_groups` で
  指定した項目のパラメタを推定する（von Davier, 2007, 2010）。（成分, パターン）をクラスとするモデルとして推定するので、
  閉形式の M ステップと SE はそのまま使える。EM のみ。観測された群、マルチレベルモデル、共変量、縦断データ、多値属性・多値反応、適合度などの診断とは
  まだ併用できない
- マルチレベルモデル（`Model.with_clusters`）: 受検者はクラスタに属し、各クラスタは W 個の潜在的なクラスタクラスの
  どれかに属して、クラスごとに属性の分布（どの構造モデルでも可）を持つ。項目パラメタは共通（Vermunt, 2003）。
  2 段階の E ステップの EM で推定し、SE はクラスタを独立な単位として計算する。EM のみ。群、縦断データ、多値属性・多値反応、
  固定・等値の項目パラメタ、適合度などの診断とはまだ併用できない。クラスタクラス内の分布が飽和のモデルは R glca と照合済み
- Q 行列の検証: `validate_q_matrix()` による PVAF（de la Torre & Chiu, 2016）、stepwise Wald
  （Ma & de la Torre, 2020）、Hull 法（指標は PVAF または McFadden の R2; Nájera et al., 2021。1 回の適用で、
  反復はしない）。単一母集団のみ。sequential モデルでは段階ごとの q ベクトルを PVAF と stepwise Wald で検証する
  （Hull 法は未対応）
- Q 行列の識別性: `check_identifiability()`（Gu & Xu, 2021）。DINA・DINO モデルの必要十分条件と、一般の
  モデルの必要条件・generic な識別性の十分条件。定理で決まらない場合は `None` を返す
- DINA モデルの Q 行列の推定: `estimate_q_matrix()`。ミニバッチ上の変分ベイズと q ベクトルの探索
  （`StochasticVB`; Oka & Okada, 2023）。乱数を使うがシードで再現できる。参照実装との数値照合はしていない
  （「検証」を参照）
- 罰則付き尤度による Q 行列の推定: `estimate_q_matrix(method=PenalizedEM())`。全属性の飽和ロジットモデルに
  SCAD・lasso（Chen et al., 2015）または truncated lasso（Xu & Shang, 2018）の罰則をかけ、罰則なしで
  推定し直した BIC で重みを選ぶ。属性は 8 個まで。初期値に乱数を使うがシードで再現できる。参照実装との
  数値照合はしていない（「検証」を参照）
- 因子負荷量による Q 行列の推定: `estimate_q_matrix(method=FactorLoading())`（Wang, Song & Ding, 2018）。
  四分相関、重みなし最小二乗法の因子分析、斜交 quartimin 回転のあと、負荷量を項目平均・因子平均・固定値で
  二値化する。R の cdmTools・psych・sirt と照合済み
- 属性数: `parallel_analysis()`（Horn, 1965。Pearson または四分相関の固有値を、列ごとに並べ替えたデータの
  固有値と比べる。シードで再現できる）と `compare_n_attributes()`（推定した Q 行列を PVAF・stepwise Wald・
  Hull 法のいずれかで 1 回検証し、当てはめたモデルの AIC・BIC を比べる）。選択規則は参照実装と照合していない（「検証」を参照）
- DIF: `FitResult.dif()` による項目ごとの Wald 検定（Hou, de la Torre & Nandakumar, 2014）・尤度比検定。
  アンカーは検定しないほかの全項目
- 個人適合度: `person_fit()` による異常に高い・低い反応の尤度比検定（appropriateness; Liu, Douglas &
  Henson, 2009）と `lz`（Drasgow, Levine & Williams, 1985; Cui & Li, 2015）。`lz` は R の GDINA・CDM に
  参照がないため、式との照合だけ
- 欠測データ（NaN）、AIC / BIC、EAP / MAP / MLE によるスコアリング、`simulate` によるデータ生成（sequential・MC-DINA・
  縦断モデルを含む。縦断モデルは最初の時点のクラスの割合と遷移行列を指定できる）
- 適合度: `FitResult.m2()` による M2・RMSEA2・SRMSR（Maydeu-Olivares & Joe, 2005; Hansen et al., 2016。
  sequential モデルでは項目得点の平均と積の平均を使う; Maydeu-Olivares & Joe, 2014）、
  `item_fit()` / `item_pair_fit()` による項目適合度（Chen, de la Torre & Zhang, 2013）
- ノンパラメトリックな分類: `classify()`。`NPC`（Chiu & Douglas, 2013。DINA・DINO の理想反応へのハミング距離・
  重み付きハミング距離・罰則付きハミング距離）と `GNPC`（Chiu, Sun & Bian, 2018。一部の属性を習得したパターンの
  理想反応を分類と交互に最小二乗法で推定）、錯乱肢をコード化した多肢選択式項目の `MCNPC`（Wang, Chiu & Köhn,
  2023）、Q 行列の精緻化 `refine_q_matrix()`（Chiu, 2013）。欠測の反応は距離に入れない。R の NPCDTools と照合済み
- 分類の精度と一貫性: `classification_accuracy()`（Cui, Gierl & Chang, 2012; Wang et al., 2015）。EM・VB の両方
- モデル比較: `item_model_tests()` による項目ごとの縮約モデルの Wald 検定・尤度比検定（de la Torre & Lee, 2013;
  Ma, Iaconangelo & de la Torre, 2016; Sorrel et al., 2017）、`lr_test()` による入れ子のモデルの尤度比検定

## 検証

- `benchmarks/compare_r.py`: R の CDM（および GDINA）と EM の対数尤度を比較
- `benchmarks/compare_m2.py`: R の GDINA `modelfit()` と M2・RMSEA2・SRMSR を比較。
  DINA・DINO・LLM・RRUM（欠測ありを含む）では GDINA の推定値で評価した値が一致する（`tests/test_m2.py`）。
  周辺確率がモデルを局所的に同定しない場合（飽和分布での ACDM、3 属性すべてを要する G-DINA 項目など）は、
  flexpydcm は df をヤコビアンのランクから数え、GDINA はパラメタ数から数えるので M2 の値が異なる。
  構造モデルつきでは GDINA が事後確率の平均を周辺確率の計算に使うため、これも値が異なる
- `benchmarks/compare_sequential_m2.py`: `sim21seqDINA` で sequential の DINA・G-DINA・A-CDM（DINA と G-DINA は
  5% 欠測も）の `m2()` を R の GDINA `modelfit()` と比較。SRMSR は相対 1e-8 で一致する。GDINA の M2 と RMSEA2 とは
  一致しない: 得点の平均と積の平均では、複数の段階をもつ項目ごとに同定されない方向が残り、ヤコビアンのランク
  （GDINA と flexpydcm で同じ）はパラメタ数より 16 小さいが、GDINA は df = s - q のまま直交補空間の一部だけを使う
  （例: G-DINA で GDINA は M2 = 89.21、df = 86、flexpydcm は 96.66、df = 102）。そこで M2 は、`modelfit()` が
  内部で作る行列（ヤコビアン、周辺の共分散、残差）から R で直交補空間全体を使って計算した二次形式と比べ、
  相対 1.5e-11 で一致する（`tests/test_sequential_m2.py`）
- `benchmarks/compare_item_fit.py`: R の GDINA `itemfit()` と項目適合度を比較。GDINA は期待値を応答の
  シミュレーションで近似し、flexpydcm は厳密に計算するので、期待値と z はシミュレーション誤差の範囲で一致し、
  観測値と多重比較の補正は一致する（`tests/test_item_fit.py`）。欠測があるとき、flexpydcm は標準誤差に
  回答者数を使い、GDINA は全体の人数を使う
- `benchmarks/compare_classification.py`: R の CDM `cdm.est.class.accuracy()`（`Pa_est`・`Pc_est`、MAP と MLE、
  パターンと属性）および GDINA `CA()`（`tau`・`tau_k`・`tau_l`）と、各パッケージの推定値で評価した値が
  欠測ありも含めて一致する（`tests/test_classification.py`）
- `benchmarks/compare_sequential_classification.py`: `sim21seqDINA` で sequential の DINA・G-DINA（と 5% を欠測に
  した G-DINA）の `classification_accuracy()` を R の GDINA `CA()` と比較。精度（`tau`・`tau_k`・`tau_l`）と
  分類行列は、GDINA の推定値のもとで 3e-10、flexpydcm 自身の推定で 4e-9 で一致する。一貫性は比較していない:
  GDINA の `gamma` は別の推定量で（事後分布からの 2 回の抽出が一致する確率。G-DINA で 0.59、flexpydcm は 0.52）、
  2 値の項目で `Pc_est` が一致する CDM には sequential モデルがない（`tests/test_sequential_classification.py`）
- `benchmarks/compare_se.py`: `se="opg"` の項目パラメタの共分散が R の GDINA `vcov(fit, SE.type = 3)` と
  一致する（`tests/test_se.py`）。確率の境界に張り付いたパラメタは、GDINA と同じく内点として微分する
- `benchmarks/compare_item_model_tests.py`: 項目ごとの Wald 検定が R の GDINA
  `modelcomp(method = "Wald", Wald.args = list(SE.type = 3))` と GDINA の推定値で評価して一致し、
  尤度比検定が GDINA で縮約モデルを推定し直した逸脱度の差と一致する（`tests/test_item_model_tests.py`）
- `benchmarks/compare_multigroup.py`: 2 群の DINA・G-DINA で、全項目共通・2 項目群別・全項目群別の推定が
  R の CDM `gdina(group =, invariance =)`（全項目共通は GDINA `GDINA(group =)` とも）と対数尤度・パラメタ数・
  項目確率・群ごとのクラス割合で一致する（`tests/test_multigroup.py`）
- `benchmarks/compare_covariates.py`: 構造モデルの共変量。DCM と共変量を決定論的な方法で一緒に推定する R の
  パッケージはない（CDM の `gdm()`・`gdina()` と GDINA は群だけを扱う）ので、構造の部分を単独で R と比べる。
  事後のクラス確率を固定すると M ステップは割合を応答とする多項ロジットになり、その推定値と標準誤差が
  `nnet::multinom`（`Saturated`。差は 1.3e-7 で、その最適化の許容誤差）と、受検者ごとに切片を入れた Poisson の
  `glm`（`Independent`・`LogLinear(2)`。差は 1e-9）と一致する（`tests/test_covariates.py`）。
  `benchmarks/compare_covariates_polca.py` は、別の実装がある唯一の場合でモデル全体を比べる: すべての属性を求める
  G-DINA（identity リンク）の項目は制約のない潜在クラスモデルになり、`Saturated` と共変量を組み合わせたものが、
  flexpydcm の推定値から始めた R poLCA 1.6.0.2 の `poLCA(cbind(...) ~ x1 + x2, nclass = 4)` と一致する（対数尤度の
  差は 1e-8 未満、項目確率 2.3e-7、係数 6.9e-7、`se="opg"` の標準誤差は相対 1.3e-7）。制約のある項目（DINA など）や
  対数線形の形をモデル全体として別の実装と比べてはおらず、帰着で確かめる: 定数だけを共変量にすると共変量のないモデル（対数尤度、項目パラメタと
  その標準誤差）に、群の指示変数を共変量にすると `with_groups` の 2 群のモデル（`Saturated` と `Independent`。
  対数尤度、事後確率、群ごとのクラスの割合。`Independent` では係数と、多母集団の共分散からデルタ法で求めた
  その標準誤差）に一致する。推定値で周辺尤度のスコアが 0 になり、シミュレーションのロジスティック回帰が回復する
- `benchmarks/compare_covariates.py` は高次モデルの潜在回帰（共変量つきの `HigherOrder`。傾きは free と fixed）の
  構造の M ステップも、同じ目的関数を R の `optim`（BFGS）と `optimHess` で解いたものと比べる。能力についての積分は
  R 側で 801 点の台形公式で別に計算する（flexpydcm は 41 点）。推定値は 5e-8、標準誤差は 7e-7 まで一致する。
  共変量つきの高次モデル全体は別の実装と比べておらず、帰着（定数だけなら `HigherOrder` に一致し、能力の平均を
  ずらすことは切片をずらすことに等しい。群の指示変数の帰着にあたる）、推定値でスコアが 0 になること、
  シミュレーションの潜在回帰の回復で確かめる
- `benchmarks/compare_dif.py`: DIF の Wald 検定が R の GDINA `dif(SE.type = 3)` と一致し（GDINA と同じく群の間の
  共分散を除いた場合。flexpydcm の既定はそれを含めるので値が大きくなる）、尤度比検定が CDM で項目を群別にして
  推定し直した対数尤度の差と一致する（`tests/test_dif.py`）
- `benchmarks/compare_sequential_dif.py`: `sim21seqDINA` を無作為に 2 群に分け（第 2 群で項目 14 の得点を下げる）、
  sequential の DINA・G-DINA で項目を 1 つずつ全段階まとめて群別にして R の GDINA と比較。尤度比は、第 2 群の
  項目を別の仮想項目にした `GDINA(group =, sequential = TRUE)` の対数尤度の差と 2e-10 で一致する。GDINA の
  `dif(sequential = TRUE, SE.type = 3)` は段階ごとに、群の間の共分散を除いて検定する。同じ条件で計算した
  flexpydcm の段階ごとの統計量は相対 2.4e-7 で一致する。`dif()` は項目ごとに全段階をまとめ、共分散全体を使って
  1 回検定する（GDINA の `dif()` はこの値を返さない）。この値は、GDINA の `dif()` が当てはめるモデルの推定値と
  共分散から R で同じ二次形式を計算した値と相対 2.5e-7 で一致する。尤度比検定は項目 14 を検出する（DINA では項目 16 も）
  （`tests/test_sequential_dif.py`）
- `benchmarks/compare_q_validation.py`: PVAF の表と提案する Q 行列が R の GDINA `Qval(method = "PVAF")` と、
  stepwise Wald の検定の p 値（第 1 ステップ）と提案する Q 行列が `Qval(method = "wald")` と一致する
  （`tests/test_q_validation.py`）。誤指定した 3 項目がどちらの方法でも真の q ベクトルに戻る
- `benchmarks/compare_q_hull.py`: Hull 法を R の cdmTools 1.0.6 `valQ(iterative = "none")` と比較
  （データは `compare_q_validation.py` と同じ）。GDINA の推定値のもとで、McFadden の R2 は相対 7e-7、
  傾きの比は 6e-9 まで一致。PVAF では傾きの比が 3e-5 まで一致（cdmTools は GDINA が 8 桁に丸めた PVAF を使う）。
  凸包の頂点と提案する Q 行列は同じで、flexpydcm 自身の推定からも同じ Q 行列になる（`tests/test_q_hull.py`）。
  DINA モデルの厳密な識別性の条件は、ランダムな Q 行列 251 個で `is.Qid(model = "DINA")` と一致し、
  generic な識別性は flexpydcm が判定できる 237 個で一致する。Gu & Xu (2021) のそのほかの場合は論文の例で
  確認している。ほかのモデルの `is.Qid()` は参照にしていない（十分条件の 2 つのブロックの対角成分を
  調べていないため）。cdmTools はインストールせず、CRAN のソースを読み込んで実行した（ベンチマークを参照）
- `benchmarks/compare_datasets.py`: 同梱の ECPE・分数の引き算データで、対数尤度・パラメタ数・項目確率・クラスの割合・
  受検者の習得確率が R の GDINA `GDINA()` と一致する（`tests/test_datasets.py`。上の「R との数値比較」）
- `benchmarks/compare_constraints.py`: 固定したパラメタは R の CDM `gdina(delta.fixed =)`（項目全体の固定）および
  GDINA `GDINA(model = "UDF")`（交互作用を 0 に固定）と、対数尤度（3e-10）・パラメタ数・項目とクラスの確率で一致する
  （`tests/test_constraints.py`）。項目間の等値は、CDM の `delta.designmatrix` はパラメタ数こそ同じだが尤度の最大値の
  はるか手前で止まるため、推定値での周辺対数尤度の勾配と、複製した項目（等値にしても制約のない推定と一致する）で確かめる
- `benchmarks/compare_sequential.py`: GDINA 同梱の `sim21seqDINA` で、sequential の DINA・G-DINA・A-CDM（と 5% を
  欠測にした G-DINA）を R の GDINA `GDINA(sequential = TRUE)` と比較。対数尤度は 6e-11、カテゴリ確率は 3e-8、
  クラスの割合は 7e-9、習得確率は 1.4e-7、OPG 標準誤差は相対 5e-10 で一致する（`tests/test_sequential.py`）
- `benchmarks/compare_sequential_item_model_tests.py`: `sim21seqDINA` の sequential G-DINA で、段階ごとの
  縮約モデルの検定（2 つか 3 つの属性を要する 13 段階。5% を欠測にしたデータも）を R の GDINA `modelcomp()` と比較。
  Wald 統計量は `modelcomp(method = "Wald", Wald.args = list(SE.type = 3))` と、GDINA の推定値で評価して
  相対 1e-10、flexpydcm 自身の推定で 7e-9 で一致し、自由度と Holm の調整済み p 値も一致する。尤度比統計量は、
  GDINA で段階を推定し直した逸脱度の差と 1.5e-10 で一致する（`tests/test_sequential_item_model_tests.py`）
- `benchmarks/compare_sequential_q_validation.py`: `sim21seqDINA` の sequential G-DINA の Q 行列検証を R の
  GDINA `Qval()` と比較（データを生成した Q 行列、その 5% を欠測にしたもの、3 つの段階を誤らせた Q 行列）。
  GDINA の推定値のもとで分散は相対 1.3e-7、PVAF は 3.1e-8、stepwise Wald の検定（第 1 ステップ）の p 値の対数は
  1e-8 で一致し、flexpydcm 自身の推定では PVAF が 2.5e-10 で一致する。提案する Q 行列はどのケースでも
  `Qval(method = "PVAF")`・`Qval(method = "wald")` と同じ。stepwise Wald は 3 ケースとも生成時の Q 行列を返す。
  PVAF（閾値 0.95）は GDINA と同じく 40 段階のうち 7〜9 段階で生成時の Q 行列と異なる
  （`tests/test_sequential_q_validation.py`）
- `benchmarks/compare_mcdina.py`: MC-DINA を R の CDM `mcdina`（属性の分布は飽和）と比較。CDM 同梱の
  `data.cdm01`、その 5% を欠測にしたもの、q ベクトルが同じ選択肢を含むシミュレーションで、対数尤度は 8e-8、
  選択肢の確率は 4e-10、クラスの割合は 2e-10、習得確率は 6e-9 で一致する。属性に対応づけない選択肢がない項目を
  含むと、CDM の EM は flexpydcm より 2300 低い極大で止まる。グループの分け方は同じで、CDM の推定値での flexpydcm の
  尤度は CDM の値と 5e-11 で一致する（`tests/test_mcdina.py`）。デルタ法の標準誤差は、選択肢が 2 つの項目が DINA の
  推定と標準誤差を再現することで確かめる
- `benchmarks/compare_longitudinal.py`: 2 時点を、R の TDCM の `tdcm()` と同じ呼び方をした R の CDM `gdina`（遷移 DCM）と、
  収束基準を厳しくして比較。測定不変性なし（シミュレーション）では、対数尤度は 3e-6、項目の確率は 1.2e-5、同時クラスの
  割合は 9e-7、習得確率は 4e-5 で一致する（CDM が少し早く止まる）。TDCM 同梱の `data.tdcm01` では、CDM は
  flexpydcm より 0.88 低い極大で止まる（尤度は同じで、CDM の推定値は EM の不動点）。測定不変性ありでは、CDM の
  `delta.designmatrix` による推定は最大値の手前で止まり、報告する対数尤度が推定値と合わない。そこでは flexpydcm の
  極大のほうが高く、勾配が 0 になることを確かめる。3 時点は、パターンの全経路の尤度と推定値での勾配で確かめる。
  測定不変性なしの 2 時点は、2K 属性の G-DINA を標準誤差まで再現し、単調な項目では 2K 属性の単調な G-DINA を
  再現する（`tests/test_longitudinal.py`）
- `benchmarks/compare_transitions.py`: 遷移の制約。忘却なし（2 時点、時点ごとの G-DINA。A1 のみと両方の属性）は、
  忘れたパターンを除いた TDCM のスキル空間（`tdcm(..., forget.att =)` と同じ作り方）で R の CDM `gdina` と比較。
  flexpydcm の推定値から始めた CDM はそこにとどまり、対数尤度は 2e-11、同時クラスの割合は 2e-11、項目の確率は 2e-5
  （EM が平らな方向で早めに止まるため）で一致し、パラメタ数も同じ。CDM 自身の初期値からは 6e-6 手前で止まる。
  独立な遷移と共通の遷移（3 時点、DINA。忘却のあり・なしの 5 通り）は、R で書き下した尤度（前向きアルゴリズム）を
  `optim` で flexpydcm の推定値と固定の初期値から最大化したものと比較。対数尤度は 1e-10、項目・最初の時点・遷移・
  習得・忘却の確率は 6e-8、その SE（`optimHess` からデルタ法）は 2e-8 で一致する。属性が 1 個なら独立な遷移は
  制約なしの当てはめを、2 時点なら共通の遷移は制約なしの当てはめを再現する（`tests/test_transitions.py`）
- `tests/test_spcdm.py`: R にない sp-CDM を、参照実装なしで確かめる（論文の例のデータは公開されていない）。2 値属性では
  G-DINA モデルを再現する（対数尤度は 1e-8、推定値と標準誤差は 1e-6）。シミュレーションデータ（3 水準の 2 属性、18 項目、
  3000 人）で、3 つのリンクと、ダミー属性 `1{A >= m}` に線形の階層を課した G-DINA モデル（属性の階層の
  コードを通る同じモデル）が同じパラメタ数で同じ最大値に 1e-6 で達する。報告したパラメタから論文の式 (1) で全クラスに
  ついて計算し直した対数尤度は 1e-6 で一致し、推定値での勾配は 1e-4 未満で、特殊型の pG-DINA はそれを下回る。20000 人では
  項目の確率が 0.05、クラスの割合が 0.02 の範囲で真値に戻る
- `tests/test_fam.py`: R にない sp-CDM の主効果の特殊型（`FAM`）を、参照実装なしで確かめる。2 値属性ではどの変種も
  ACDM・LLM・RRUM を再現する（対数尤度は 1e-8）。シミュレーションデータ（3 水準の 2 属性、18 項目、3000 人。各変種から生成）
  で、identity と logit の変種は、使うダミー属性 `1{A >= m}` に線形の階層を課した加法モデルの最大値に、同じパラメタ数で
  1e-6 で達する。対数尤度は pA-CDM（多値属性の ACDM）<= max- / min-fA-M <= fA-M <= sp-CDM の順になり、報告したパラメタから
  全クラスについて計算し直した対数尤度は 1e-6 で一致する。推定値が確率の境界にあるときは、ダミーの経路のほうが低く
  止まることがある（禁止されたダミーのパターンの確率も境界の内側に保つため）。min-fA-M のパラメタ数は `sum(M - q) + 1`
  で、論文の数より属性ごとに 1 少ない。読み方は `FAM` の docstring に書いた
- `tests/test_gdm_pa.py`: GDM-PA（`GDM(required_level="maximum")`）を、参照実装なしで確かめる（R の CDM の `gdm` は水準に
  Q 行列の要素を掛けるだけで、上限を切らない）。求める水準がすべて最高水準なら GDM を再現し（対数尤度は 1e-8）、すべて 1 なら
  指示変数 `1{A >= 1}` の LLM と logit リンクの max-fA-M を再現する（1e-6）。シミュレーションデータ（4 水準の 2 属性、18 項目、
  4000 人）で、logit リンクの max-fA-M を下回り、報告したパラメタから全クラスについて計算し直した対数尤度は 1e-6 で一致し、
  推定値での勾配は 1e-4 未満
- `benchmarks/compare_polytomous.py`: 多値属性をシミュレーションデータで照合。pG-DINA（G-DINA と DINA。3 水準の 2 属性と、
  水準数 3・2・4 の 3 属性で欠測 5%）を R の GDINA `GDINA` と比較し、対数尤度は 5e-11、項目の確率は 7e-9、クラスの割合は
  2e-9、水準ごとの事後確率は 2e-8 まで一致。GDM（3 水準の 2 属性と 3 属性。GDM から生成）は R の CDM
  `gdm(irtmodel = "2PL", skillspace = "full")` と比較。尤度には局所最大が複数あり、CDM の EM（初期値を指定できない）は
  flexpydcm の最大値より 5.6 と 0.4 低い点で止まる。flexpydcm の推定値では勾配が 1e-6 未満で、CDM の推定値での
  flexpydcm の対数尤度は CDM のものと 3e-11 まで一致し、傾きを flexpydcm の推定値に固定した CDM は対数尤度・切片・クラスの
  割合を 3e-7 まで再現する（`tests/test_polytomous.py`）。pG-DINA から生成したデータでは、既定の初期値だと CDM より
  11 低い点で止まるが、20 個の初期値（`EM(n_starts=20)`）では CDM より 6.4 高い最大値（CDM の推定値から始めた EM も
  到達する点）に達する。50 個の初期値（`--multi-start`）では、2 属性のケースは既定の初期値と同じ最大値のままで、3 属性の
  ケースは 0.10 高い最大値に達する（ほぼ空のクラスを持つ最大値が 0.2 の範囲に複数ある）。2 値属性の GDM は LLM を再現する
- `benchmarks/compare_tetrachoric.py`: 四分相関型の構造モデルを R の mvtnorm と比較。最尤推定する DCM のパッケージはない
  （CDM の `gdina(HOGDINA = 1)` は 1 因子モデルを二変量ごとの四分相関と最小二乗の因子分析で推定する）。属性 2〜5 個
  （相関は 0.99 まで）のクラスの割合は `pmvnorm(algorithm = Miwa())` と 3e-10 まで一致する。例外の 5 属性の 1 ケースでは
  Miwa の格子が `abseps = 1e-12` の Genz-Bretz と 9e-6 ずれ、flexpydcm は Genz-Bretz と 9e-9 まで一致する。クラスの度数を
  与えたときの構造モデルの推定値は、Miwa の確率を `optim` で最大化した値と 1e-7 まで一致する（構造なしの 3・4 属性、
  負荷量が自由・等値の 1 因子、EM の当てはめの事後の度数）（`tests/test_tetrachoric.py`）
- `benchmarks/compare_polytomous_higher_order.py`: 多値属性の高次モデル。DCM のパッケージには参照がない（R の GDINA の
  `att.dist = "higher.order"` は水準を 2 値として扱い、水準 2 以上でパターンの確率の和が 1 にならない。CDM には多値属性の
  高次モデルがない）。クラスの期待度数を与えたときの構造モデルの M ステップは、属性パターンを度数で重み付けした一般化部分得点
  モデル（2 値の属性は 2PL）になるので、同じ求積点で R の mirt（`survey.weights`、`theta_lim = c(-6, 6)`）と比較。水準数
  3・2・4 の 3 属性で傾きが free・equal・fixed の場合と、6000 人のシミュレーションデータへの EM の当てはめの事後のクラスの
  度数で、構造モデルの対数尤度は 1e-10、切片と傾きは 3e-6 まで一致する（`tests/test_polytomous_higher_order.py`。
  クラスの割合を直接の計算と 1e-13 まで照合し、シミュレーションでのパラメタの回復も確かめる）
- `benchmarks/compare_multilevel.py`: マルチレベルモデルを R glca 1.4.2 のノンパラメトリックなマルチレベル潜在クラスモデル
  （`glca(..., group =, nclass =, ncluster =)`, Vermunt, 2003）と比較。すべての項目が K 個の属性をすべて求める G-DINA は、
  2^K クラスの制約のない潜在クラスモデルなので、ラベルを除いて同じモデルになる。属性 1 個・クラスタクラス 2 個と、属性 2 個・
  クラスタクラス 3 個（クラスタの大きさは不揃い）。glca の既定の初期値からも flexpydcm の推定値からも、対数尤度、BIC、
  クラスタクラスの割合、クラスの割合、項目の確率が 1e-10 まで一致し、パラメタ数も同じ。glca で当てはめられない制約つきの項目や
  クラスタクラス内の `HigherOrder` は、`tests/test_multilevel.py` で、総当たりの対数尤度、EM の推定値の停留性、1 クラスタ
  1 人での単一レベルの当てはめとの一致、シミュレーションで確かめた。SE は比較していない
- `benchmarks/compare_bayes_net.py`: `BayesNet` を R で周辺尤度を直接最大化した値と比較。最尤推定する R のパッケージは
  ない（CDM の `reduced.skillspace` は対数線形の係数を重みつき最小二乗で推定する）。そこで R の側で、辺から DINA と
  ネットワークの尤度を書き、`optim`（BFGS、解析的な勾配）で最大化した。鎖、v 構造、ハードな階層つき、4 属性の木の
  どれでも、対数尤度は 1e-10、項目と条件付き確率は 1e-7、SE（数値ヘッセ行列の逆行列とデルタ法）は 4e-9 まで一致する。
  辺のないモデルは `Independent` を、完全な DAG は `Saturated` を（属性階層の有無によらず）再現する
  （`tests/test_bayes_net.py`）
- `benchmarks/compare_mixture.py`: 2 成分の混合を、成分を 1 つ多い属性とみなした DCM として R CDM の `gdina` と比較
  （飽和した分布。成分ごとの G-DINA 項目はその属性も求める。成分ごとの DINA 項目は `Mj` で計画 `1, Z, eta, eta*Z` を与え、
  `method = "ML"`）。flexpydcm の推定値から始めた CDM はそこにとどまる。対数尤度は 1e-11、クラスと成分の割合は 1e-10、
  項目の確率は 2e-5（EM が平らな方向で早めに止まるため）まで一致し、パラメタ数も同じ。CDM の既定の初期値からは、DINA の
  混合では同じ最大値に達し、G-DINA の混合では 4.9 低い最大値に止まる。すべての項目を成分ごとにした G-DINA の混合は、
  flexpydcm で属性を 1 つ増やした当てはめとも一致する（`tests/test_mixture.py`）。ほかの構造モデルの混合は、M ステップの
  停留性とシミュレーションで確かめただけ
- `benchmarks/compare_monotone.py`: 単調な項目を R の GDINA `mono.constraint = TRUE` と比較（ECPE の G-DINA、属性が
  4 つまでの G-DINA 項目を含み一部は制約なしのシミュレーション、逆転した項目を 2 つ含む DINA）。対数尤度は 5e-11 と
  5e-8、項目とクラスの確率は 3e-7 で一致する（`tests/test_monotone.py`）。逆転項目のケースでは GDINA の最適化が
  習得者を非習得者より 5e-7 低いまま残して反復上限で止まり、対数尤度が順序を厳密に守る flexpydcm より 5e-4 高い。
  制約付きの尤度には複数の極大がありうるため、ノイズの大きいデータでは開始値の違う両者が別の極大に止まることがある
- `benchmarks/compare_person_fit.py`: appropriateness の検定を、flexpydcm の推定値を渡した R の CDM
  `personfit.appropriateness()` と比較（ECPE の G-DINA、その欠測あり、分数の引き算の DINA）。受検者の対数尤度は
  5e-12 で一致し、両者が同じ最大値に達した受検者では rho が 2e-6、統計量が 1e-4 で一致する（CDM は有限差分）。
  1.5〜6.5% の受検者では、受検者の尤度に複数の極大があり CDM はより低い停留点で止まる。flexpydcm は先に格子を
  探索し、CDM を下回らない（`tests/test_person_fit.py`）
- Q 行列の推定（`StochasticVB`）: 数値照合はしていない。著者のコードは Julia で、手法が乱数を使うため。
  代わりに `tests/test_q_estimation.py` で、全員をバッチにしたときの ELBO が `fit(..., method=VB())` と
  一致すること、同じシードで同じ結果になること、真の Q 行列から始めるとそれが保たれること、Oka & Okada (2023)
  の小規模条件（DINA、3 属性、20 項目、1000 人、guessing = slip = 0.2）のシミュレーションで Q 行列が
  回復すること（属性を並べ替えたうえで要素の 93% 以上。論文と同水準）を確認している
- Q 行列の推定（`PenalizedEM`）: 実装している R パッケージがなく、数値照合はしていない。
  `tests/test_q_penalized.py` でカーネルを別の計算と比べている: 罰則なしで真の q ベクトルの外の係数を 0 に
  固定すると、対数尤度が G-DINA モデルの `fit()` と一致する（1e-6）。1 項目の M ステップが汎用の最適化
  （scipy の L-BFGS-B）の解と一致する。収束点で罰則付き尤度の停留条件が成り立つ（lasso・SCAD・truncated
  lasso）。Chen et al. (2015) のシミュレーション条件（DINA、18 項目、3 属性、guessing = slip = 0.2）の
  2000 人のデータで、SCAD と truncated lasso は真の Q 行列を返し、lasso は要素の 95% 以上を回復する。
  罰則の重みの選び方（推定し直したうえでの BIC）は flexpydcm 独自で、論文に式はない
- `benchmarks/compare_q_factor.py`: 因子負荷量による Q 行列の推定を、シミュレーションデータ（DINA、3 属性、
  20 項目、2000 人）で R の cdmTools 1.0.6 `estQ()`・psych `fa(fm = "uls", rotate = "oblimin")`・sirt
  `tetrachoric2()` と比較。四分相関は 3e-5（sirt は反復を早く止める）、回転後の負荷量・共通性・因子間相関は
  2・3・4 因子で 4e-5 で一致し、項目平均・因子平均のどちらの基準でも Q 行列が一致する。参照値は
  `tests/test_q_factor.py` が使う。cdmTools の Q 行列のブートストラップと `criterion = "loaddiff"` は
  実装していない
- 属性数: `parallel_analysis()` のデータの固有値は R の `eigen(cor(X))` と一致する。並べ替えデータの固有値と
  属性数の提案は cdmTools の `paK()` と照合していない（乱数が異なる）。`compare_n_attributes()` は cdmTools の
  `modelcompK()`（Hull 法で Q 行列を検証する）と照合していない。情報量規準は同じ Q 行列の `fit()` の値である。
  上のシミュレーションデータ（DINA、3 属性）では、既定の G-DINA で当てはめると検証方法によらず 4 属性を
  提案する: 2 つの属性を両方とも要する項目は、属性を 1 つ増やしても少ないパラメータでほぼ同じに表せるため
  である。`item_model=DINA()` と PVAF または stepwise Wald の検証では 3 属性を提案する。提案は慎重に扱うこと
- `benchmarks/compare_nonparametric.py`: `classify()` を R の NPCDTools 1.3.0 `NPC()`・`GNPC()` と、ECPE・分数の
  引き算データと A-CDM から生成したデータ（4 属性、24 項目、400 人）で比較。NPC（AND ゲートのハミング距離と
  重み付きハミング距離、OR ゲートのハミング距離、罰則付きの距離）では、距離は 6e-13 で一致し、同順位のパターンの数も、
  同順位のない受検者のクラスも同じ。NPCDTools は同順位を乱数で選ぶので、GNPC は反復ごとに比べる: NPCDTools の
  前の反復のクラスから計算した flexpydcm の理想反応は 5e-16 で一致し、同順位のない受検者のクラスも同じ
  （6 つの実行の全反復。開始の分類は 2 通り）。NPCDTools がどのシードでも同じ結果を返し、同順位が起きないケース
  （ECPE の NPC からの開始、シミュレーションデータの比例重みからの開始）では、最終的なクラス・理想反応・反復回数が
  一致する。それ以外では結果が同順位の選び方に依存する: GNPC は不動点で止まり、選び方が違えば別の不動点に着く
  （分数の引き算データで NPC から始めると、距離の総和は flexpydcm が 722.4、NPCDTools が 751.2）。flexpydcm は
  現在のクラスが同順位に含まれる受検者のクラスを変えない。NPCDTools は選び直すため、分数の引き算データで比例重み
  から始めると `max.iter` まで循環するが、flexpydcm は同じ距離の総和で 5 回で収束する（`tests/test_nonparametric.py`）。
  欠測と、受検者のいない潜在グループの値は NPCDTools に参照がなく（欠測を受け付けない）、直接の計算と比べている
- `benchmarks/simulate_nonparametric.py`: 属性パターン全体を正しく推定した受検者の割合（PAR）の 50 回の平均
  （3 属性、20 項目、クラスの割合は一様。DINA と A-CDM は guessing = slip = 0.2、G-DINA は項目の確率が乱数）。
  EM は飽和した属性の分布で、MAP のパターン。

  | モデル | N | NPC | GNPC | EM（真のモデル） | EM（G-DINA） |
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

  NPC が合うのは DINA のデータだけ。GNPC は小標本では EM よりよく分類し、N = 500 でもほぼ同じ精度になる
  （Chiu, Sun & Bian, 2018 の報告と同じ傾向）
- `benchmarks/compare_mcnpc_qr.py`: `MCNPC` と `refine_q_matrix()` を NPCDTools 1.3.0 の `MCNPC()`・`QR()` と比較。
  MC-NPC は NPCDTools で生成した反応と選択肢ごとの Q 行列（3 属性・4 選択肢と 4 属性・5 選択肢、各 300 人。正答肢に
  入れ子でない錯乱肢を含む）で、距離が 1e-14 以内で一致し、同順位と同順位のない受検者のクラスも同じ（同順位は丸め誤差を
  許して数える。NPCDTools は小数の重みの和を完全一致で比べる）。QR は、誤りを 4 か所入れた DINA データ（3 属性、20 項目、
  500 人）と ECPE で 1 ステップずつ追跡し、各ステップの NPCDTools の Q 行列とクラスから計算した項目の残差平方和と全候補
  q ベクトルの残差平方和が完全に一致し、更新も同じ。シミュレーションデータでは NPCDTools がどのシードでも同じ最終の
  Q 行列を返し、flexpydcm も同じ（真の Q 行列）。NPCDTools の `QR()` は `gate` を使わず（常に AND）、1 巡で残差平方和の
  合計が変わらないときに止まるが、同順位の乱数でこれが妨げられることがある。flexpydcm は `NPC` の設定のゲートを使い、
  どの q ベクトルも変えなかった巡で止まる（`tests/test_mcnpc_qr.py`）。MC-NPC の選択肢の順序と重みは NPCDTools に
  従っており、論文本体とは照合できていない
- `benchmarks/simulate_q_refinement.py`: 60 要素のうち 4 か所をランダムに反転した Q 行列の回復（DINA データ、3 属性、
  20 項目、50 回）。N = 100 では反転した要素の 99.5% を修正し、その他の 99.96% を保ち、96% の回で真の Q 行列に戻った。
  N = 500 ではすべての回で戻った
- `benchmarks/compare_variationaldcm.py`: R の variationalDCM と変分ベイズを比較。
  `--write-reference` で保存した参照値を `tests/test_variationaldcm.py` が使う（テストに R は不要）
- `benchmarks/compare_vb_mcdina.py`: MC-DINA の VB を R の variationalDCM `mc_dina` と比較（シミュレーション、
  500 人、選択肢が 2〜4 個の 12 項目）。variationalDCM は毎反復で事前分布を推定し直し、開始値が乱数で、報告する
  下限は事前分布の 2 つの項の符号が逆なので、収束した解どうしは比べられない。1 反復ずつなら厳密に比べられる:
  variationalDCM の 2 反復後と 40 反復後の状態から flexpydcm の更新を 1 回行うと、次の反復の期待度数に一致し
  （6e-13）、flexpydcm の下限は符号を直した variationalDCM の値に一致する（6e-12）
  （`tests/test_variationaldcm_mcdina.py`）。項目は両者のグループ分けが一致するものに限っている: variationalDCM は
  どの q ベクトルとも一致しないパターンをすべて「対応づけなし」の選択肢のグループに入れ、対応づけなしの選択肢が
  ない項目や q ベクトルが同じ選択肢を、グループごとの 1 つの多項分布としては扱わない。R を使わない確認として
  `tests/test_vb_mcdina.py` で、各反復と ELBO が、選択肢の確率に Dirichlet の事後分布を置いて直接書いた
  NumPy の実装と一致すること（1e-8。欠測あり・別の事前分布でも）、選択肢が 2 つの項目だけなら DINA の VB と
  一致すること、ELBO が単調に増えること、シミュレーションで選択肢の確率が回復することを確かめている
- `tests/test_mc_rdina.py`: MC-rDINA モデルの VB。このモデルを推定するほかのパッケージはないので、参照実装なしで
  確かめる: 各反復と ELBO が、モデルの定義から潜在クラスごとに直接書いた NumPy の実装と一致する（1e-9。効果が自由な
  項目だけのときと "equal" の項目を混ぜたとき、欠測あり・別の事前分布でも）。ELBO は減らず、収束点で変分パラメタに
  ついての勾配が消える（自動微分で 1e-6 未満）。効果が自由で事前分布が弱い（sd 30）とき、選択肢の確率とクラスの
  割合は MC-DINA の EM の推定値と 0.0065 以内で一致する（シミュレーション、6000 人、10 項目）。正答が先の順序と
  提示順の順序の選択肢の確率は 0.002 以内で一致する。"equal" では錯乱肢どうしの確率の比がクラスによらず（1e-12）、
  属性を持つ人の選択肢の確率は、推定した `d` と、属性を持たない人から求めた切片による DeCarlo の効用の softmax に
  一致する（1e-10）。シミュレーションのパラメタが回復し（20000 人、相関 0.99 超）、属性パターンは真のパラメタと
  ほぼ同じ精度で分類される
- `tests/test_mc_sdt.py`: MC-SDT モデルの VB。両方の方法の収束した推定値が、著者の Julia の実装
  （`StickBreakingVB` と `CollapsedStickBreakingVB`、厳密な更新。シミュレーション、400 人、選択肢 3〜5 の 10 項目）と
  一致する: 平均場では `d` が 2e-4 以内、ELBO が 4e-8 以内（Julia は ELBO の相対変化で止まる）、collapsed では
  `b`・`d`・`lambda` が 1e-6 以内（参照値は `benchmarks/compare_mc_sdt_julia.py` が書き出すので、テストに Julia は
  要らない）。各更新と ELBO が、受検者と項目ごとに直接書いた NumPy の実装と一致する（1e-9。欠測あり・別の事前分布
  でも）。平均場の ELBO は減らず、収束点で勾配が消える。collapsed の収束点は更新式を満たす（1e-10）。選択肢の確率は、
  推定した `d` による DeCarlo の softmax に一致する（1e-10）。シミュレーションの `d` と `lambda` は変分近似の偏りの
  範囲で回復する（相関 0.6 超と 0.75 超。collapsed は平均場より偏りが小さい）
- `benchmarks/compare_vb_hmdcm.py`: 縦断モデルの VB を R の variationalDCM `hm_dcm` と比較（シミュレーション、
  400 人、時点ごとに 8 項目、項目パラメタは時点ごと。variationalDCM の既定の事前分布を flexpydcm のカーネルに渡す）。
  variationalDCM は遷移行列が全時点で共通なので、同じモデルになるのは 2 時点のときだけ。2 時点（飽和モデルと
  DINA）: variationalDCM の解で、flexpydcm の前向き・後ろ向きがそのクラスの帰属（6e-15）と遷移の期待度数
  （2e-13）を再現し、下限は variationalDCM の報告値に一致し（5e-12）、flexpydcm の更新 1 回でパラメタは
  高々 1e-5 しか動かない（variationalDCM の収束の精度）。flexpydcm も同じ下限に達する。3 時点: その解での
  クラスの帰属・遷移の期待度数・下限が同じ精度で一致する。遷移のパラメタの更新はモデルの違いにより異なる
  （flexpydcm の遷移の期待度数を時点の組について足すと variationalDCM の値になる）。参照値は
  `tests/test_variationaldcm_hmdcm.py` が使う。測定不変性と時点の欠測には R の参照がない。R を使わない確認として
  `tests/test_vb_longitudinal.py` で、各反復と ELBO が、確率スケールの前向き・後ろ向きの漸化式で直接書いた
  NumPy の実装と一致すること（1e-8。3 時点・欠測あり、測定不変性あり / なし）、小さい問題で全経路を列挙した
  厳密な対数周辺尤度を ELBO が超えないこと、ELBO が単調に増えること、第 2 時点が未観測で遷移の事前分布を
  強くすると横断の VB に近づくこと、シミュレーションでパラメタが回復することを確かめている

## 開発

開発フロー（ブランチ運用・CI・リリース）は [CONTRIBUTING.ja.md](https://github.com/takuizum/flexpydcm/blob/main/CONTRIBUTING.ja.md) を参照。

# ユーザーガイド

[English](guide.md) | 日本語

flexpydcm で診断分類モデルを指定し、推定し、結果を読む方法をまとめる。このページのコードは、シミュレーションデータを
使い、上から順に 1 つのスクリプトとして動く。実データの分析と出力は[分析例](examples.ja.md)、機能ごとの制限は
[機能一覧](features.ja.md)、関数の引数は [API リファレンス](reference.ja.md)を参照。

1. [準備とデータ](#1-準備とデータ)
2. [モデルの指定](#2-モデルの指定)
3. [推定](#3-推定)
4. [結果の読み方](#4-結果の読み方)
5. [変分ベイズ](#5-変分ベイズ)
6. [適合度と分類精度](#6-適合度と分類精度)
7. [モデルの比較](#7-モデルの比較)
8. [属性の分布](#8-属性の分布)
9. [Q 行列](#9-q-行列)
10. [多母集団・混合・マルチレベル](#10-多母集団混合マルチレベル)
11. [多値反応](#11-多値反応)
12. [多肢選択の反応](#12-多肢選択の反応)
13. [縦断データ](#13-縦断データ)
14. [多値属性](#14-多値属性)
15. [ノンパラメトリックな分類](#15-ノンパラメトリックな分類)
16. [エラーと警告](#16-エラーと警告)

## 1. 準備とデータ

flexpydcm は 64 bit 浮動小数点で計算する。`jax_enable_x64` は JAX のグローバル設定なので、ライブラリは変更しない。
最初の推定の前に一度有効にする。無効のままだと `fit()` が `PrecisionError` を出す。

```python
import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import pandas as pd

from flexpydcm import DINA, EM, GDINA, VB, Model, fit, simulate
```

- **反応データ**: 1 行 1 受検者、1 列 1 項目の DataFrame。値は 0/1 で、欠測は NaN（ランダムな欠測とみなし、尤度に
  入れない）。
- **Q 行列**: 行が項目、列が属性の DataFrame。1 は、その項目がその属性を必要とすることを表す。インデックスと列名が
  項目名と属性名になる。反応データの列は、モデルの項目と過不足なく一致していなければならない。

NumPy の配列も使える。そのときはモデルを作るときに `items=` と `attribute_names=` で名前を付ける。このページの
データは、1000 人が 3 属性・15 項目に答えたものである。

```python
patterns = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]]
q_matrix = pd.DataFrame(
    patterns * 2 + patterns[:3],
    index=[f"q{j}" for j in range(1, 16)],
    columns=["A1", "A2", "A3"],
)
spec = Model.uniform(GDINA(), q_matrix=q_matrix)
data = simulate(spec, 1000, guessing=0.2, slip=0.1, seed=1)
df = data.responses  # 受検者 × 項目
data.attributes  # 真の属性パターン
```

`simulate()` は sequential モデル、MC-DINA モデル、縦断モデルのデータも作れる。

## 2. モデルの指定

`Model` は、項目モデル、Q 行列、属性の分布を持つ。変更できないオブジェクトで、どのメソッドも新しいモデルを返す。

```python
Model.uniform(DINA(), q_matrix=q_matrix)  # 全項目に同じモデル

items = {item: GDINA() if item == "q4" else DINA() for item in q_matrix.index}
Model.from_items(items, q_matrix=q_matrix)  # 項目ごとにモデルを指定
```

2 値属性の項目モデルは `GDINA`（飽和モデル。リンク関数は `"identity"`・`"logit"`・`"log"`）、`DINA`、`DINO`、
`ACDM`、`LLM`、`RRUM` である。

### 単調な項目

`monotone=True` にすると、属性が増えても正答確率が下がらない（DINA では当て推量が 1 − slip を超えない）。

```python
fit(Model.uniform(GDINA(monotone=True), q_matrix=q_matrix), df)
```

### パラメタの固定と等値

パラメタの名前は `res.parameters` と同じで、値は項目のリンク関数の尺度で渡す。

```python
fit(spec.fix(item="q4", intercept=0.2), df)  # q4 の切片を 0.2 に固定
fit(spec.fix(item="q4", **{"A1:A2": 0.0}), df)  # 交互作用を除く
fit(spec.equal_across_items(items=None, params=["intercept"]), df)  # 当て推量を全項目で共通に
```

## 3. 推定

`fit()` は、指定がなければ EM アルゴリズムによる周辺最尤法で推定する。

```python
res = fit(spec, df)
print(res.summary())
```

アルゴリズムの設定は `EM` に、標準誤差の種類は `se` に渡す。

```python
fit(spec, df, method=EM(tol=1e-7, max_iter=5000))
fit(spec, df, se="opg")  # "hessian"（既定）, "opg", "sandwich", None
```

`"hessian"` は観測情報行列の逆行列、`"opg"` はスコアの外積（R の GDINA の Wald 検定の既定）、`"sandwich"` は両方を
組み合わせたものである。

### 複数の初期値

尤度に局所最大が複数あるモデルもある。`EM(n_starts=...)` は、乱数の初期値から短い EM を回し、よいものだけ収束まで
続けて、最も高い最大値を採る。

```python
multi = fit(spec, df, method=EM(n_starts=10, seed=1))
multi.starts  # 初期値ごとの対数尤度
```

### 推定の経過を見る

`fit(..., progress=True)` は `stderr` に状態を 1 行で表示し、`verbose=1`・`2` は `flexpydcm` ロガーに記録を出す。
`track=True` は反復ごとの値を記録する（`VB` でも使える）。

```python
tracked = fit(spec, df, method=EM(track=True))
tracked.history.trace  # iter, loglik, max_change
tracked.history.parameters  # iter, item, param, estimate
```

## 4. 結果の読み方

```python
res.parameters  # item, param, estimate, se
res.item_probabilities  # item, pattern, probability
res.classes  # pattern, proportion
res.attributes  # attribute, prevalence
res.loglik, res.aic, res.bic, res.n_params
res.vcov  # 自由パラメタの共分散行列。順序は res.free_parameters と同じ
```

属性の習得状態は `score()` で推定する。推定に使った受検者にも、新しい受検者にも使える。

```python
res.score(df)  # "EAP": 属性ごとの事後習得確率
res.score(df, method="MAP")  # 事後確率が最も高い 0/1 のパターン
res.score(df, method="MLE")  # 尤度が最も高い 0/1 のパターン
```

## 5. 変分ベイズ

`VB` は共役事前分布を使う決定論的な座標上昇法である。`GDINA`・`DINA`・`DINO` の項目、多肢選択のモデル、縦断モデルに
使える。

```python
from flexpydcm import BetaPrior

vb = fit(spec, df, method=VB(item_prior=BetaPrior(1, 1)))
vb.elbo  # 対数周辺尤度の下限。モデル比較に使える
vb.parameters  # item, param, mean, sd
vb.item_probabilities  # item, pattern, probability, sd
```

## 6. 適合度と分類精度

```python
res.m2(df)  # M2、RMSEA2 と 90% 区間、SRMSR
res.item_fit(df)  # 項目ごと: 正答率の残差と、ほかの項目との最大の |z|
res.item_pair_fit(df)  # 項目対ごとの相関・対数オッズ比の残差
res.person_fit(df)  # 受検者ごと: lz と、異常に高い・低い反応の尤度比検定
res.classification_accuracy(df)  # 分類の精度と一貫性
```

## 7. モデルの比較

`lr_test()` は同じデータに当てはめた入れ子のモデルを比べる。`item_model_tests()` は、G-DINA を縮約モデルに
置き換えられるかを項目ごとに検定する。

```python
from flexpydcm import lr_test

dina = fit(Model.uniform(DINA(), q_matrix=q_matrix), df)
lr_test(dina, res)  # 制約の強いモデルを先に渡す

opg = fit(spec, df, se="opg")
opg.item_model_tests()  # Wald 検定: item, model, x2, df, p, adj_p
opg.item_model_tests(df, test="lr", items=["q4"])  # 推定し直す尤度比検定
```

## 8. 属性の分布

既定では、属性パターンごとに自由な割合を推定する（`Saturated`、$2^K - 1$ 個のパラメタ）。`with_latent()` で、
パラメタの少ない構造モデルを選べる。

```python
from flexpydcm import BayesNet, HigherOrder, Independent, LogLinear, Tetrachoric

higher_order = fit(spec.with_latent(HigherOrder(slopes="equal")), df)
higher_order.latent  # param, estimate, se（切片と傾き）
fit(spec.with_latent(Independent()), df)  # 属性が独立
fit(spec.with_latent(LogLinear(max_order=2)), df)  # 対数線形（2 次の交互作用まで）
# 多変量正規を二値化したモデル: 閾値と相関（corr[A1,A2], ...）
fit(spec.with_latent(Tetrachoric()), df, se=None)  # このモデルの標準誤差は計算に時間がかかる
# ベイジアンネットワーク（ソフトな階層）: P(習得 | 親)、行は A2|A1=0, A2|A1=1, ...
fit(spec.with_latent(BayesNet(edges=[("A1", "A2"), ("A2", "A3")])), df)
```

`Tetrachoric(structure="one_factor")` は、相関の代わりに 1 因子への負荷量を返す。

### 属性階層

属性階層は、許されないパターンを除く。上のどの分布とも組み合わせられる。

```python
# A1 なしに A2 は、A2 なしに A3 は習得できない
linear = spec.with_hierarchy([("A1", "A2"), ("A2", "A3")])
hierarchical_df = simulate(linear, 1000, seed=2).responses
fit(linear, hierarchical_df).classes
```

### 受検者の共変量

属性の分布を数値の共変量で説明できる（潜在クラス回帰）。共変量の表は受検者ごとに 1 行で、反応データと同じ順に並べる。

```python
rng = np.random.default_rng(3)
df_person = pd.DataFrame({"grade": rng.normal(size=1000), "female": rng.integers(0, 2, 1000)})
regressed = spec.with_latent(Independent()).with_covariates(["grade", "female"])
reg = fit(regressed, df, covariates=df_person)
reg.latent  # param, covariate, estimate, se（属性ごとのロジスティック回帰）
reg.prior_class_probs(df_person)  # 受検者ごとのクラスの割合
reg.score(df, covariates=df_person)  # 受検者ごとの事前分布で推定
```

`HigherOrder` では、能力を共変量に回帰する（$\theta_i \sim N(x_i^\top\gamma, 1)$）。

## 9. Q 行列

### 検証

`validate_q_matrix()` は、G-DINA の推定結果から Q 行列の修正を提案する。

```python
check = res.validate_q_matrix(df)  # PVAF
check.q_matrix  # 提案する Q 行列
check.changed  # 変わった要素: item, attribute, original, suggested
res.validate_q_matrix(df, method="stepwise_wald")
res.validate_q_matrix(df, method="hull").hull  # Hull 法とその表
```

`check_identifiability()` は、Q 行列が識別できる条件を調べる（Gu & Xu, 2021）。

```python
from flexpydcm import check_identifiability

check_identifiability(q_matrix, model="dina")  # strict, generic, conditions
```

`refine_q_matrix()` は、パラメトリックなモデルを使わずに暫定の Q 行列を修正する（Chiu, 2013）。
[NPC](#15-ノンパラメトリックな分類) の分類のもとで残差平方和が最も大きい項目の q ベクトルを、それを最小にするものに
置き換えることを、項目ごとに繰り返す。

```python
from flexpydcm import refine_q_matrix

refined = refine_q_matrix(df, q_matrix=q_matrix)
refined.q_matrix  # 修正した Q 行列
refined.modified  # 変わった要素: item, attribute, initial, refined
```

### 反応データからの推定

`estimate_q_matrix()` に必要なのは、反応データと属性数だけである。返ってくる属性の順序は任意なので、
`align_q_matrix()` で参照の Q 行列の順に並べる。

`FactorLoading` は、探索的因子分析の負荷量を二値化する（Wang, Song & Ding, 2018）。高速で決定論的なので、最初の
見当をつけるのに向く。

```python
from flexpydcm import FactorLoading, align_q_matrix, estimate_q_matrix

est = estimate_q_matrix(df, n_attributes=3, method=FactorLoading())
est.loadings  # quartimin 回転後の負荷量（四分相関、最小二乗法）
aligned, order = align_q_matrix(est.q_matrix, q_matrix)
```

`StochasticVB` は DINA モデルの Q 行列を推定する（Oka & Okada, 2023）。ミニバッチと Q 行列の初期値に乱数を使うので
シードが必須で、同じシードなら同じ結果になる。下の設定は、例を短くするために既定値より小さくしている。

```python
from flexpydcm import StochasticVB

est = estimate_q_matrix(
    df, n_attributes=3, method=StochasticVB(seed=0, n_runs=2, n_iter=100, n_discard=20)
)
est.mean_q  # 反復の平均（丸める前）
```

`PenalizedEM` は DINA モデルを仮定しない（Chen, Liu, Xu & Ying, 2015）。各項目に全属性の飽和ロジットモデルを当て、
SCAD・lasso・truncated lasso の罰則で 0 にならなかった係数から Q 行列を読み取る。罰則の重みは BIC で選ぶ。初期値に
乱数を使うので、シードが必須である。

```python
from flexpydcm import PenalizedEM

est = estimate_q_matrix(
    df,
    n_attributes=3,
    method=PenalizedEM(seed=0, penalty="scad", penalty_weights=(0.01, 0.03), n_starts=2),
)
est.coefficients  # 罰則なしで推定し直した intercept, A1, ..., A1:A2, ...
est.path  # 罰則の重みごとの非ゼロ係数の数・対数尤度・BIC
```

### 属性数

```python
from flexpydcm import compare_n_attributes, parallel_analysis

parallel_analysis(df, seed=0).n_attributes  # 固有値を並べ替えたデータと比べる
compare_n_attributes(df, candidates=range(2, 5)).table  # 当てはめたモデルの AIC
```

これらの提案は慎重に読む。既定の G-DINA モデルでは、`compare_n_attributes()` が多すぎる属性数を選ぶことがある
（[精度と検証](accuracy.ja.md#q-行列と属性数)）。

## 10. 多母集団・混合・マルチレベル

### 多母集団と DIF

群ごとに属性の分布を推定する。項目パラメタは、指定した項目を除いて群の間で共通である。

```python
from flexpydcm import Saturated

group = np.repeat(["grade4", "grade5"], 500)  # 受検者ごとの群
grouped = spec.with_groups(grade4=Saturated(), grade5=Saturated())
mg = fit(grouped, df, group=group)
mg.classes  # group, pattern, proportion
mg.score(df, group=group)
fit(grouped.free_across_groups(items=["q3", "q7"]), df, group=group)  # q3, q7 は群ごとに推定
mg.dif(df, group=group, items=["q1", "q4"])  # DIF 検定: item, converged, x2, df, p, adj_p
```

### 混合モデル

群が観測されていない場合に使う。尤度に局所最大が複数ありうるので、複数の初期値を試す。

```python
mix_spec = spec.with_mixture(2).free_across_groups(items=["q3", "q7"])  # q3, q7 は成分ごとに推定
n_quick = EM(n_starts=4, seed=1, tol=1e-4)  # 実際の分析では初期値を増やし、tol は既定値にする
mix = fit(mix_spec, df, method=n_quick, se=None)
mix.mixture_probs  # component, proportion（大きい順）
mix.component_membership(df)  # 受検者ごとの成分の事後確率
```

### マルチレベルモデル

受検者が学校などのクラスタに属する場合に使う。各クラスタは潜在的なクラスタクラスのどれかに属し、クラスタクラスごとに
属性の分布が違う。

```python
school = np.repeat(np.arange(50), 20)  # 受検者ごとのクラスタ
ml = fit(spec.with_clusters(2), df, cluster=school, method=n_quick, se=None)
ml.cluster_classes  # cluster_class, proportion（大きい順）
ml.cluster_membership  # クラスタごとの、クラスタクラスの事後確率
ml.classes  # cluster_class, pattern, proportion
```

## 11. 多値反応

反応 `0, 1, ..., H` は sequential モデルで扱う（Ma & de la Torre, 2016）。Q 行列は 1 行が 1 段階で、インデックスは
(item, step) である。

```python
steps = [(item, step) for item in q_matrix.index for step in (1, 2)]
q_steps = pd.DataFrame(
    np.repeat(q_matrix.to_numpy(), 2, axis=0),
    index=pd.MultiIndex.from_tuples(steps, names=["item", "step"]),
    columns=q_matrix.columns,
)
seq_spec = Model.sequential(GDINA(), q_matrix=q_steps)
df_poly = simulate(seq_spec, 1000, seed=4).responses  # 値は 0, 1, 2
seq = fit(seq_spec, df_poly, se="opg")
seq.parameters  # item, step, param, estimate, se
seq.category_probs  # P(X_j = h | クラス)。インデックスは (item, category)
seq.item_model_tests()  # 段階ごと: item, step, model, x2, df, p, adj_p
seq.validate_q_matrix(df_poly, method="stepwise_wald").q_matrix  # 1 行が (item, step)
```

1 つの項目の中で段階ごとに必要な属性が違ってもよく、段階の数も項目ごとに違ってよい。

## 12. 多肢選択の反応

反応は選択肢のコードで、Q 行列は 1 行が 1 選択肢、インデックスは (item, option) である。

### MC-DINA

MC-DINA モデル（de la Torre, 2009）では、錯乱肢も属性に対応づけられる。対応づけない錯乱肢は 0 の行にし、正答（key）の
q ベクトルは、ほかの選択肢の q ベクトルを含むようにする。

```python
options = {}
for item, q in q_matrix.iterrows():  # 1 が正答、2 は対応づけた錯乱肢、3 は対応づけない錯乱肢
    partial = q.to_numpy() * (np.cumsum(q) == 1) if q.sum() > 1 else 0 * q.to_numpy()
    options |= {(item, 1): q.to_numpy(), (item, 2): partial, (item, 3): 0 * q.to_numpy()}
q_mc = pd.DataFrame(options, index=q_matrix.columns).T
q_mc.index.names = ["item", "option"]

mc_spec = Model.mc_dina(q_matrix=q_mc)
df_mc = simulate(mc_spec, 1000, seed=5).responses  # 値は 1, 2, 3
mc = fit(mc_spec, df_mc)
mc.parameters  # item, group（グループに対応する選択肢）, option, estimate, se
mc.category_probs  # P(X_j = 選択肢 | クラス)
fit(mc_spec, df_mc, method=VB()).parameters  # Dirichlet 事前分布: item, group, option, mean, sd
```

### MC-rDINA

MC-rDINA モデル（DeCarlo, 2025）は項目パラメタを logit 尺度で持つ。錯乱肢ごとに、正答に対する効用
`b + d *（正答の属性を持つか）` がある。flexpydcm は、隣り合う選択肢の効用の差による stick-breaking でこのモデルを書き、
Pólya-Gamma 拡張でパラメタの事後分布を正規分布で求める（`VB` のみ）。これが DeCarlo の softmax のモデルを座標を変えて
書いたものになるのは、錯乱肢を属性に対応づけないときだけなので、そうした項目だけを受け付ける。

```python
from flexpydcm import NormalPrior

q_key = q_mc.copy()
q_key.loc[q_key.index.get_level_values("option") != 1] = 0  # 属性に対応づけるのは正答だけ
rdina_spec = Model.mc_rdina(q_matrix=q_key)
rdina = fit(rdina_spec, df_mc, method=VB(discrimination_prior=NormalPrior(0, 2)))
rdina.parameters  # item, param (intercept, discrimination), option, mean, sd
rdina.monotonicity  # 習得者のほうが正答を選ぶか（強制はしない）

# 項目の錯乱肢すべてに共通の d。項目ごとなら {"q1": "equal"}
Model.mc_rdina(q_matrix=q_key, distractor_discrimination="equal")
```

### 信号検出（MC-SDT）

多肢選択の信号検出モデル（DeCarlo, 2021）は属性を持たない。受検者は項目の正答を知っているかいないかのどちらかで、
知っている確率 `lambda` を受検者ごとに持つ。知っていると、正答の効用が `d` だけ上がる。

```python
from flexpydcm import fit_mc_sdt

sdt = fit_mc_sdt(df_mc, keys=dict.fromkeys(df_mc.columns, 1))
sdt.parameters  # item, param (intercept, discrimination), option, mean, sd
sdt.abilities  # 受検者ごとの lambda の事後分布: mean, sd, a, b
sdt.knowledge  # 受検者と項目ごとの q(正答を知っている)
sdt.option_probs  # P(選択肢 | 知らない, 知っている)
```

`d` は、特に項目が少ないときに、過大に推定される。偏りの大きさは[機能一覧](features.ja.md#mc-sdt-モデル)を参照。

## 13. 縦断データ

隠れマルコフ DCM では、時点の間で属性パターンが 1 次マルコフ連鎖に従う（2 時点なら遷移 DCM と同じ）。データは項目と
時点ごとに 1 列で、列名は `f"{item}_{time}"` である。

```python
long_spec = Model.uniform(DINA(), q_matrix=q_matrix).longitudinal(times=["pre", "post"])
df_long = simulate(long_spec, 1000, seed=6).responses  # q1_pre, ..., q1_post, ...
long = fit(long_spec, df_long)
long.transitions  # from_time, to_time, from, to, probability
long.attribute_transitions  # P(t + 1 時点の属性 | t 時点の属性)
long.attributes  # time, attribute, prevalence
long.score(df_long)  # 受検者ごとの習得確率。列は (time, attribute)
fit(long_spec, df_long, method=VB()).transitions  # 遷移行列の各行に Dirichlet 事前分布
```

項目パラメタは全時点で共通で、`invariant=False` にすると時点ごとに推定する。遷移には制約を置ける（EM のみ）。

```python
dina_spec = Model.uniform(DINA(), q_matrix=q_matrix)
dina_spec.longitudinal(times=3, no_forgetting=["A1"])  # A1 は一度習得したら失わない
dina_spec.longitudinal(times=3, homogeneous=True)  # すべての時点の間で同じ遷移
independent = dina_spec.longitudinal(times=["pre", "post"], transitions="independent")
fit(independent, df_long).attribute_transition_params  # 習得と忘却の確率、se
```

## 14. 多値属性

属性は水準 `0, ..., M_k - 1` を持てる。このとき Q 行列の要素は、項目が求める水準である。

```python
from flexpydcm import FAM, GDM, SPCDM

levels = [[1, 0], [2, 0], [0, 1], [0, 2], [2, 1], [1, 2]]
q_levels = pd.DataFrame(levels * 3, index=[f"p{j}" for j in range(1, 19)], columns=["A1", "A2"])
level_spec = Model.uniform(GDINA(), q_matrix=q_levels, attribute_levels=3)
df_levels = simulate(level_spec, 2000, guessing=0.15, slip=0.1, seed=7).responses
level_res = fit(level_spec, df_levels)
level_res.attributes  # attribute, level, proportion
level_res.score(df_levels)  # 受検者ごとの各水準の確率。列は (attribute, level)
level_res.score(df_levels, method="MAP")  # 水準
```

| 項目モデル | 水準の使い方 |
|---|---|
| `GDINA`, `DINA` など | 「水準が求める水準以上」の指示変数（pG-DINA; Chen & de la Torre, 2013） |
| `SPCDM` | 必要な属性の水準と、その組み合わせごとに効果を持つ（de la Torre, Qiu & Santos, 2025） |
| `FAM` | `SPCDM` の主効果だけ。`required_level="maximum"`・`"minimum"` で、求める水準を上限・下限に使う |
| `GDM` | 水準そのものを logit 尺度で使う（von Davier, 2008） |

```python
Model.uniform(SPCDM(), q_matrix=q_levels, attribute_levels=3)
Model.uniform(FAM(required_level="maximum"), q_matrix=q_levels, attribute_levels=3)
gdm_spec = Model.uniform(GDM(), q_matrix=(q_levels > 0).astype(int), attribute_levels=3)
# 局所最大が複数あることが多いので、初期値を増やす（20 個など）
fit(gdm_spec, df_levels, method=EM(n_starts=4, seed=1), se=None).starts
```

## 15. ノンパラメトリックな分類

`classify()` は項目パラメタも属性パターンの分布も推定しないので、EM には小さすぎる標本でも使える。受検者を、理想反応が
受検者の反応に最も近い属性パターンに分類する。距離が同じパターンからは乱数で選び、シードで再現できる。

- `NPC` は、DINA（`gate="and"`）または DINO（`gate="or"`）モデルの理想反応とハミング距離を使う（Chiu & Douglas, 2013）。
- `GNPC` は、一部の属性だけを習得したパターンの理想反応を、分類と交互にデータから推定する。G-DINA 族のどのモデルにも
  合う（Chiu, Sun & Bian, 2018）。
- `MCNPC` は、錯乱肢を属性に対応づけた多肢選択の反応を分類する（Wang, Chiu & Köhn, 2023）。対応づけた錯乱肢が正答に
  入れ子になっている必要はない。

```python
from flexpydcm import GNPC, MCNPC, NPC, classify

small = df.head(50)
npc = classify(small, q_matrix=q_matrix, method=NPC(distance="weighted_hamming"))
npc.patterns  # 受検者 × 属性（0/1）
npc.distances  # 受検者と各パターンの距離
npc.n_tied  # 最小の距離をとるパターンの数（2 以上なら乱数で選んだ）

gnpc = classify(small, q_matrix=q_matrix, method=GNPC(), seed=0)
gnpc.ideal_responses  # 推定した理想反応: パターン × 項目
gnpc.history  # iteration, changed（受検者の割合）, total_distance

mcnpc = classify(df_mc.head(50), q_matrix=q_mc, method=MCNPC(keys={"q1": 1}))
mcnpc.ideal_responses  # 理想の選択肢: パターン × 項目（NaN は対応づけていないどの選択肢でもよい）
```

## 16. エラーと警告

エラーはすべて `flexpydcm.errors.FlexpydcmError` の、警告はすべて `flexpydcm.errors.FlexpydcmWarning` の派生クラスである。

| クラス | 意味 |
|---|---|
| `SpecificationError` | モデル・データ・推定法が合っていない。推定を始める前に出る |
| `PrecisionError` | `jax_enable_x64` が無効 |
| `ConvergenceWarning` | `max_iter` に達した。値を増やすか、モデルが識別されているかを確かめる |
| `IdentificationWarning` | 標準誤差を計算できないパラメタがあるか、構造モデルのパラメタが発散している |

# API リファレンス

[English](reference.md) | 日本語

flexpydcm の公開 API（`from flexpydcm import ...` で使えるもの）をまとめる。組み合わせ方は
[ユーザーガイド](guide.ja.md)を参照。式と出典は docstring にある（`help(flexpydcm.fit)` など。英語）。

引数のほとんどはキーワード専用である（`*` より後ろ）。`data` は、どの関数でも反応データの DataFrame（受検者 × 項目、
欠測は NaN）か、列名を `item_names` で渡した配列である。

- モデル: [`Model`](#model)、[項目モデル](#項目モデル)、[属性の分布](#属性の分布)
- 推定: [`fit`](#fit)、[`EM`](#em)、[`VB`](#vb)、[事前分布](#事前分布)、[`fit_mc_sdt`](#fit_mc_sdt)
- 結果: [`FitResult`](#fitresult)、[`VBFitResult`](#vbfitresult)、[そのほかのモデルの結果](#そのほかのモデルの結果)、[`lr_test`](#lr_test)
- Q 行列: [`check_identifiability`](#check_identifiability)、[`estimate_q_matrix`](#estimate_q_matrix)、[`refine_q_matrix`](#refine_q_matrix)、[属性数](#属性数)
- [ノンパラメトリックな分類](#ノンパラメトリックな分類)、[データ生成とデータセット](#データ生成とデータセット)、[エラーと警告](#エラーと警告)

## モデル

### `Model`

モデルの指定。変更できないオブジェクトで、下のコンストラクタで作る。`with_...` や `fix` などのメソッドは新しいモデルを返す。

#### `Model.uniform`

```text
Model.uniform(item_model, *, q_matrix, items=None, attribute_names=None,
    attribute_levels=None)
```

全項目に同じ項目モデルを使う。

| 引数 | 説明 |
|---|---|
| `item_model` | `GDINA()` など。 |
| `q_matrix` | Q 行列。項目 × 属性、0/1。DataFrame ならインデックスと列名が項目名と属性名になる。多値属性では、項目が求める水準。 |
| `items` | 項目名。既定は `q_matrix` のインデックスか `item1, item2, ...`。 |
| `attribute_names` | 属性名。既定は列名か `A1, A2, ...`。 |
| `attribute_levels` | 属性の水準の数。全属性に 1 つか、属性ごと。既定は 2。 |

#### `Model.from_items`

```text
Model.from_items(items, *, q_matrix, attribute_names=None, attribute_levels=None)
```

項目ごとにモデルを指定する。

| 引数 | 説明 |
|---|---|
| `items` | 項目名から項目モデルへの辞書。 |
| `q_matrix` | Q 行列。項目 × 属性、0/1。DataFrame ならインデックスと列名が項目名と属性名になる。多値属性では、項目が求める水準。 |
| `attribute_names` | 属性名。既定は列名か `A1, A2, ...`。 |
| `attribute_levels` | 属性の水準の数。全属性に 1 つか、属性ごと。既定は 2。 |

#### `Model.sequential`

```text
Model.sequential(item_model, *, q_matrix, attribute_names=None)
```

反応 `0, 1, ..., H` の sequential モデル（Ma & de la Torre, 2016）。

| 引数 | 説明 |
|---|---|
| `item_model` | 項目モデル。項目名からの辞書も可。 |
| `q_matrix` | 1 行が 1 段階の DataFrame。インデックスは (item, step)。 |
| `attribute_names` | 属性名。既定は列名か `A1, A2, ...`。 |

#### `Model.mc_dina`

```text
Model.mc_dina(*, q_matrix, attribute_names=None)
```

多肢選択の MC-DINA モデル（de la Torre, 2009）。

| 引数 | 説明 |
|---|---|
| `q_matrix` | 1 行が 1 選択肢の DataFrame。インデックスは (item, option) で、option は反応の整数コード。 |
| `attribute_names` | 属性名。既定は列名か `A1, A2, ...`。 |

#### `Model.mc_rdina`

```text
Model.mc_rdina(*, q_matrix, attribute_names=None, order="key_first",
    distractor_discrimination="free")
```

MC-rDINA モデル（DeCarlo, 2025）。推定は `VB` のみ。Q 行列で 0 でない行は正答だけ。

| 引数 | 説明 |
|---|---|
| `q_matrix` | 1 行が 1 選択肢の DataFrame。インデックスは (item, option) で、option は反応の整数コード。 |
| `attribute_names` | 属性名。既定は列名か `A1, A2, ...`。 |
| `order` | stick-breaking の順序。`"key_first"` か `"presentation"`。 |
| `distractor_discrimination` | `"free"` は錯乱肢ごと、`"equal"` は項目に 1 つの効果（正答が先のときだけ）。辞書で項目ごとに指定できる。 |

#### `Model.with_latent`

```text
Model.with_latent(dist)
```

[属性の分布](#属性の分布)を指定する。

| 引数 | 説明 |
|---|---|
| `dist` | `HigherOrder()` など。 |

#### `Model.with_hierarchy`

```text
Model.with_hierarchy(prerequisites)
```

属性階層。前提の属性なしに属性を習得するパターンを除く。

| 引数 | 説明 |
|---|---|
| `prerequisites` | (前提, 属性) の組。 |

#### `Model.with_covariates`

```text
Model.with_covariates(names)
```

属性パターンを受検者の共変量に回帰する。表は `fit(..., covariates=...)` に渡す。

| 引数 | 説明 |
|---|---|
| `names` | 数値の列の名前。 |

#### `Model.with_groups`

```text
Model.with_groups(**latents)
```

群ごとに属性の分布を持つ多母集団モデル。

| 引数 | 説明 |
|---|---|
| `**latents` | 群の名前 = 分布。2 群以上で、すべて同じ種類の分布。 |

#### `Model.with_mixture`

```text
Model.with_mixture(n_components, *, names=None)
```

混合モデル。受検者は観測されない成分のどれかに属する。

| 引数 | 説明 |
|---|---|
| `n_components` | 成分の数（2 以上）。 |
| `names` | 成分の名前。既定は `c1, c2, ...`。 |

#### `Model.with_clusters`

```text
Model.with_clusters(n_classes, *, names=None)
```

マルチレベルモデル。受検者はクラスタに、クラスタは潜在的なクラスタクラスに属する。

| 引数 | 説明 |
|---|---|
| `n_classes` | クラスタクラスの数（2 以上）。 |
| `names` | クラスタクラスの名前。既定は `w1, w2, ...`。 |

#### `Model.free_across_groups`

```text
Model.free_across_groups(*, items)
```

指定した項目のパラメタを、群または混合成分ごとに推定する。

| 引数 | 説明 |
|---|---|
| `items` | 群別にする項目。 |

#### `Model.fix`

```text
Model.fix(*, item, **values)
```

項目のパラメタを固定する。名前は `res.parameters` と同じ。

| 引数 | 説明 |
|---|---|
| `item` | 項目名。 |
| `**values` | パラメタ名 = 値（項目のリンク関数の尺度）。 |

#### `Model.equal_across_items`

```text
Model.equal_across_items(*, items, params)
```

パラメタを項目の間で等しくする。

| 引数 | 説明 |
|---|---|
| `items` | 項目。`None` なら全項目。 |
| `params` | パラメタの名前。 |

#### `Model.longitudinal`

```text
Model.longitudinal(*, times, invariant=True, no_forgetting=False,
    transitions="unrestricted", homogeneous=False)
```

このモデルを複数の時点で観測する隠れマルコフモデル。データの列名は `f"{item}_{time}"`。

| 引数 | 説明 |
|---|---|
| `times` | 時点の数（名前は `t1, t2, ...`）か、時点の名前。 |
| `invariant` | 項目パラメタを全時点で共通にする。 |
| `no_forgetting` | 一度習得したら失わない属性。`True` なら全属性。 |
| `transitions` | `"unrestricted"` か、属性が独立に変化する `"independent"`。 |
| `homogeneous` | どの時点の間でも同じ遷移行列にする。 |

## 項目モデル

どの項目モデルにも `monotone=False` がある。`monotone=True`（`GDINA`・`DINA`・`DINO` のみ）では、属性が増えても
正答確率が下がらない。

### `GDINA`

```text
GDINA(link="identity", *, monotone=False)
```

主効果と交互作用をすべて含む飽和 G-DINA モデル（de la Torre, 2011）。リンク関数を変えても当てはまりは同じで、パラメタの尺度だけが変わる。

| 引数 | 説明 |
|---|---|
| `link` | `"identity"`・`"logit"`・`"log"`。 |

### `DINA`

```text
DINA(*, monotone=False)
```

必要な属性をすべて習得していると正答する（Junker & Sijtsma, 2001）。

### `DINO`

```text
DINO(*, monotone=False)
```

必要な属性のどれか 1 つで足りる（Templin & Henson, 2006）。

### `ACDM`

```text
ACDM(*, monotone=False)
```

加法モデル。確率の尺度での主効果（de la Torre, 2011）。

### `LLM`

```text
LLM(*, monotone=False)
```

線形ロジスティックモデル。logit 尺度での主効果（Maris, 1999）。

### `RRUM`

```text
RRUM(*, monotone=False)
```

縮約 RUM。log 尺度での主効果（Hartz, 2002）。

### `SPCDM`

```text
SPCDM(link="identity", *, monotone=False)
```

多値属性の飽和モデル（sp-CDM; de la Torre, Qiu & Santos, 2025）。水準と、水準の組み合わせごとに効果を持つ。

| 引数 | 説明 |
|---|---|
| `link` | `"identity"`・`"logit"`・`"log"`。 |

### `FAM`

```text
FAM(link="identity", required_level="ignore", *, monotone=False)
```

水準の主効果だけのモデル（fA-M）。

| 引数 | 説明 |
|---|---|
| `link` | `"identity"`・`"logit"`・`"log"`。 |
| `required_level` | `"ignore"` は水準ごとに効果を持つ。`"maximum"` は求める水準以上が同じ効果を持つ。`"minimum"` は求める水準未満を基準の水準と同じにする。 |

### `GDM`

```text
GDM(required_level="ignore", *, monotone=False)
```

一般診断モデル（von Davier, 2008）。水準そのものを logit 尺度で使う。

| 引数 | 説明 |
|---|---|
| `required_level` | `"maximum"` は求める水準で上限を切る（GDM-PA）。 |

### `ItemModel`

項目モデルの基底クラス。

## 属性の分布

`Model.with_latent` と `Model.with_groups` に渡す。

### `Saturated`

```text
Saturated()
```

属性パターンごとに自由な割合（既定）。

### `Independent`

```text
Independent()
```

互いに独立な属性。

### `LogLinear`

```text
LogLinear(max_order=2)
```

属性パターンの対数線形モデル（Xu & von Davier, 2008）。

| 引数 | 説明 |
|---|---|
| `max_order` | 交互作用の最大の次数。 |

### `HigherOrder`

```text
HigherOrder(slopes="free", n_points=41)
```

属性が 1 つの連続的な能力に依存する（de la Torre & Douglas, 2004）: $P(\alpha_k = 1 \mid \theta) = \operatorname{logit}^{-1}(a_k\theta + d_k)$。多値属性では隣接カテゴリのロジットを使う。

| 引数 | 説明 |
|---|---|
| `slopes` | `"free"`（属性 3 つ以上）、`"equal"`、`"fixed"`（すべて 1）。 |
| `n_points` | 求積点の数。 |

### `Tetrachoric`

```text
Tetrachoric(structure="unstructured", loadings="free", n_points=None)
```

属性を、閾値で二値化した正規変数とみなす（Hartz, 2002; Templin et al., 2008）。

| 引数 | 説明 |
|---|---|
| `structure` | `"unstructured"` は制約のない相関行列（属性 2〜5 個）。または `"one_factor"`。 |
| `loadings` | 1 因子のとき: `"free"`（属性 3 つ以上）か `"equal"`。 |
| `n_points` | 求積点の数。既定は 24（構造なし）か 41（1 因子）。 |

### `BayesNet`

```text
BayesNet(edges=())
```

属性のベイジアンネットワーク（ソフトな階層）。親の属性のパターンごとに習得確率を持つ。

| 引数 | 説明 |
|---|---|
| `edges` | 有向非巡回グラフの辺 (親, 子)。 |

### `LatentSpec`

属性の分布の基底クラス。

## 推定

### `fit`

```text
fit(spec, data, *, group=None, covariates=None, cluster=None, item_names=None, method=None,
    se="hessian", progress=False, verbose=False)
```

モデルを推定する。`EM` では [`FitResult`](#fitresult)、`VB` では [`VBFitResult`](#vbfitresult)、ほかのモデルでは[それぞれの結果](#そのほかのモデルの結果)を返す。

| 引数 | 説明 |
|---|---|
| `spec` | `Model`。 |
| `data` | 反応データ。列はモデルの項目と過不足なく一致していること。 |
| `group` | 受検者ごとの群（`Model.with_groups`）。 |
| `covariates` | 数値の共変量の DataFrame。受検者ごとに 1 行で `data` と同じ順（`Model.with_covariates`）。 |
| `cluster` | 受検者ごとのクラスタ（`Model.with_clusters`）。 |
| `item_names` | `data` が配列のときの列名。 |
| `method` | `EM()`（既定）か `VB()`。 |
| `se` | `EM` の標準誤差: `"hessian"`（観測情報行列）、`"opg"`（スコアの外積）、`"sandwich"`、`None`。 |
| `progress` | `stderr` に状態を 1 行で表示する。環境変数 `FLEXPYDCM_PROGRESS=0` で無効になる。 |
| `verbose` | `flexpydcm` ロガーに、`1` は段階ごと、`2` は反復ごとの記録を出す。 |

### `EM`

```text
EM(tol=1e-05, max_iter=2000, m_step_newton_steps=5, probability_bound=0.0001, n_starts=1,
    seed=0, screen_iter=100, n_refine=3, track=False)
```

周辺最尤法の設定。

| 引数 | 説明 |
|---|---|
| `tol`, `max_iter` | 確率の最大変化量についての収束判定と、反復の上限。 |
| `m_step_newton_steps` | 加法的な項目モデルの M ステップでのニュートン法の回数。 |
| `probability_bound` | 項目の確率を `[bound, 1 - bound]` に収める（R の GDINA の `lower.p`・`upper.p`）。 |
| `n_starts`, `seed` | 初期値の数（1 つ目は既定の初期値）と、乱数のシード。 |
| `screen_iter`, `n_refine` | 選ぶ前に各初期値で回す反復の数と、続ける初期値の数。 |
| `track` | 反復ごとの値を `res.history` に記録する。 |

### `VB`

```text
VB(tol=1e-05, max_iter=2000, item_prior=BetaPrior(a=1.0, b=1.0),
    class_prior=DirichletPrior(concentration=1.0),
    option_prior=DirichletPrior(concentration=1.0),
    transition_prior=DirichletPrior(concentration=1.0), track=False,
    intercept_prior=NormalPrior(mean=0.0, sd=2.0),
    discrimination_prior=NormalPrior(mean=0.0, sd=2.0))
```

座標上昇法による平均場変分ベイズの設定。

| 引数 | 説明 |
|---|---|
| `tol`, `max_iter` | 確率の最大変化量についての収束判定と、反復の上限。 |
| `item_prior` | 正答確率の事前分布。 |
| `class_prior` | クラスの割合の事前分布。 |
| `option_prior` | 選択肢の確率の事前分布（MC-DINA）。 |
| `transition_prior` | 遷移行列の各行の事前分布（縦断モデル）。 |
| `track` | 反復ごとの値を `res.history` に記録する。 |
| `intercept_prior`, `discrimination_prior` | `b` と `d` の事前分布（MC-rDINA・MC-SDT）。 |

### `fit_mc_sdt`

```text
fit_mc_sdt(data, *, keys, options=None, method=None, ability_prior=None,
    inference="collapsed", progress=False)
```

多肢選択の信号検出モデル（DeCarlo, 2021）を変分ベイズで推定し、[`MCSDTResult`](#mcsdtresult) を返す。項目が少ないと `d` は過大に推定される（[機能一覧](features.ja.md#mc-sdt-モデル)を参照）。

| 引数 | 説明 |
|---|---|
| `data` | 選択肢のコードの DataFrame。 |
| `keys` | 項目ごとの正答のコード。 |
| `options` | 項目ごとの選択肢のコード。一度も選ばれない選択肢があるときに渡す。 |
| `method` | `b` と `d` の事前分布を含む `VB` の設定。 |
| `ability_prior` | `lambda` の `BetaPrior`。既定は `BetaPrior(1, 1)`。 |
| `inference` | `"collapsed"` は `lambda` を積分消去し、`"mean_field"` は Beta の因子を置く。 |
| `progress` | 状態を 1 行で表示する。 |

## 事前分布

### `BetaPrior`

```text
BetaPrior(a=1.0, b=1.0)
```

確率の Beta 事前分布。既定は一様分布。

### `DirichletPrior`

```text
DirichletPrior(concentration=1.0)
```

確率ベクトルの対称 Dirichlet 事前分布。既定は一様分布。

### `NormalPrior`

```text
NormalPrior(mean=0.0, sd=2.0)
```

logit 尺度のパラメタの正規事前分布。

## 結果

### `FitResult`

`EM` による `fit` の結果。

| 属性・メソッド | 説明 |
|---|---|
| `parameters` | DataFrame: `item`, `param`, `estimate`, `se`。 |
| `item_probabilities` | 項目と、必要な属性のパターンごとの正答確率。 |
| `category_probs` | 項目・反応・潜在クラスごとの確率。 |
| `classes` | クラスの割合: `pattern`, `proportion`。 |
| `attributes` | 属性の習得率: `attribute`, `prevalence`。 |
| `latent` | 属性の分布のパラメタ。 |
| `loglik`, `deviance`, `aic`, `bic`, `n_params` | 対数尤度、情報量規準、パラメタ数。 |
| `vcov`, `free_parameters` | 自由パラメタの共分散行列と、同じ順に並べた表。 |
| `converged`, `n_iter` | EM が収束したかと、反復の数。 |
| `starts`, `history` | 初期値ごとの対数尤度。記録した推定の [`History`](#history)。 |
| `groups`, `mixture_probs` | 群の名前。混合の割合。 |
| `summary()` | 短い要約の文字列。 |

#### `FitResult.score`

```text
FitResult.score(data, *, group=None, covariates=None, item_names=None, method="EAP")
```

受検者ごとの属性の習得状態。推定に使った受検者にも新しい受検者にも使える。

| 引数 | 説明 |
|---|---|
| `group`, `covariates` | `fit` と同じ。必要なモデルでだけ渡す。 |
| `method` | `"EAP"` は事後習得確率（多値属性では各水準の確率）。`"MAP"`・`"MLE"` は事後確率・尤度が最も高いパターン。 |

#### `FitResult.m2`

```text
FitResult.m2(data, *, item_names=None, ci=0.9)
```

限定情報の適合度。`m2`, `df`, `p`, `rmsea`、その信頼区間、`srmsr` の 1 行を返す。

| 引数 | 説明 |
|---|---|
| `ci` | RMSEA2 の信頼区間の水準。 |

#### `FitResult.item_fit`

```text
FitResult.item_fit(data, *, item_names=None, p_adjust="holm")
```

項目ごとの正答率の残差と、ほかの項目との相関・対数オッズ比の標準化残差の最大値（Chen, de la Torre & Zhang, 2013）。

| 引数 | 説明 |
|---|---|
| `p_adjust` | `"holm"`・`"BH"`・`"none"`。 |

#### `FitResult.item_pair_fit`

```text
FitResult.item_pair_fit(data, *, item_names=None, p_adjust="holm")
```

項目の対ごとの同じ残差。

| 引数 | 説明 |
|---|---|
| `p_adjust` | `"holm"`・`"BH"`・`"none"`。 |

#### `FitResult.person_fit`

```text
FitResult.person_fit(data, *, item_names=None, method="MAP")
```

受検者ごとの、異常に高い・低い反応の尤度比検定（Liu, Douglas & Henson, 2009）と `lz`。

| 引数 | 説明 |
|---|---|
| `method` | `lz` で使う分類の方法。 |

#### `FitResult.classification_accuracy`

```text
FitResult.classification_accuracy(data, *, item_names=None, method="MAP")
```

分類の精度と一貫性。[`ClassificationAccuracy`](#classificationaccuracy) を返す。

| 引数 | 説明 |
|---|---|
| `method` | 分類の方法。 |

#### `FitResult.item_model_tests`

```text
FitResult.item_model_tests(data=None, *, test="wald", items=None,
    models=(DINA(), DINO(), ACDM(), LLM(), RRUM()), p_adjust="holm", item_names=None)
```

G-DINA を縮約モデルに置き換えられるかを、項目ごと（sequential モデルでは段階ごと）に検定する。`item`, `model`, `x2`, `df`, `p`, `adj_p` を返す。

| 引数 | 説明 |
|---|---|
| `data` | `test="lr"` のときだけ必要。 |
| `test` | `"wald"` か、検定ごとに推定し直す `"lr"`。 |
| `items`, `models` | 検定する項目と縮約モデル。 |
| `p_adjust` | `"holm"`・`"BH"`・`"none"`。 |

#### `FitResult.dif`

```text
FitResult.dif(data, *, group, items=None, test="wald", p_adjust="holm", item_names=None)
```

多母集団の推定について、ほかの項目をアンカーにして項目ごとに DIF を検定する。`item`, `converged`, `x2`, `df`, `p`, `adj_p` を返す。

| 引数 | 説明 |
|---|---|
| `group` | 受検者ごとの群。`fit` と同じ。 |
| `items` | 検定する項目。既定は群の間で共通の全項目。 |
| `test` | `"wald"` か `"lr"`。 |
| `p_adjust` | `"holm"`・`"BH"`・`"none"`。 |

#### `FitResult.validate_q_matrix`

```text
FitResult.validate_q_matrix(data, *, method="pvaf", pvaf_cutoff=0.95, alpha=0.05,
    hull_index="pvaf", item_names=None)
```

G-DINA の推定から Q 行列を提案する。[`QMatrixValidation`](#qmatrixvalidation) を返す。

| 引数 | 説明 |
|---|---|
| `method` | `"pvaf"`（de la Torre & Chiu, 2016）、`"stepwise_wald"`（Ma & de la Torre, 2020）、`"hull"`（Nájera et al., 2021）。 |
| `pvaf_cutoff` | PVAF の基準値。 |
| `alpha` | stepwise Wald の有意水準。 |
| `hull_index` | Hull 法の指標。`"pvaf"` か `"r2"`。 |

#### `FitResult.component_membership`

```text
FitResult.component_membership(data, *, item_names=None)
```

受検者ごとの、混合成分の事後確率。

#### `FitResult.prior_class_probs`

```text
FitResult.prior_class_probs(covariates)
```

共変量の値から求めた、受検者ごとのクラスの割合。

| 引数 | 説明 |
|---|---|
| `covariates` | `fit` と同じ。 |

### `VBFitResult`

`VB` による `fit` の結果。`item_probabilities`, `classes`, `attributes`, `category_probs`, `history`, `score()`, `person_fit()`, `classification_accuracy()`, `summary()` は [`FitResult`](#fitresult) と同じで、値は事後平均と事後標準偏差。

| 属性・メソッド | 説明 |
|---|---|
| `elbo` | 対数周辺尤度の下限。 |
| `parameters` | `item`, `param`, `mean`, `sd`（MC-DINA では `group` と `option`）。 |

### `lr_test`

```text
lr_test(restricted, full)
```

同じデータに当てはめた入れ子の 2 つのモデルの尤度比検定。入れ子かどうかは調べない。`loglik`, `n_params`, `aic`, `bic`, `x2`, `df`, `p` を返す。

| 引数 | 説明 |
|---|---|
| `restricted`, `full` | パラメタの少ない方と多い方の `FitResult`。 |

### `ClassificationAccuracy`

`classification_accuracy()` の結果。

| 属性・メソッド | 説明 |
|---|---|
| `patterns` | パターン全体の精度と一貫性。 |
| `attributes` | 属性ごとの精度と一貫性。 |
| `classes` | 潜在クラスごとの精度。 |
| `confusion` | 真のパターン（行）ごとの、各パターン（列）に分類される確率。 |

### `QMatrixValidation`

`validate_q_matrix()` の結果。

| 属性・メソッド | 説明 |
|---|---|
| `q_matrix` | 提案する Q 行列。 |
| `changed` | 変わった要素: `item`, `attribute`, `original`, `suggested`。 |
| `pvaf` | 項目と候補の q ベクトルごとの分散と PVAF。 |
| `hull` | Hull 法の表。ほかの方法では `None`。 |

### `History`

`track=True` の推定の、反復ごとの記録。どの表も最初の列が `iter` で、0 は初期値。

| 属性・メソッド | 説明 |
|---|---|
| `trace` | 対数尤度（または ELBO）と最大変化量。 |
| `items`, `classes`, `parameters`, `latent`, `transitions` | 反復ごとの推定値。 |

## そのほかのモデルの結果

### `LongitudinalFitResult`

縦断モデルの `EM` の結果。`parameters`, `loglik`, `aic`, `bic`, `vcov`, `starts`, `history`, `summary()` もある。

| 属性・メソッド | 説明 |
|---|---|
| `transitions` | `from_time`, `to_time`, `from`, `to`, `probability`。 |
| `attribute_transitions` | 属性ごとの遷移。 |
| `attribute_transition_params` | 習得と忘却の確率と `se`（`transitions="independent"`）。 |
| `classes`, `attributes` | 時点ごとのクラスの割合と習得率。 |
| `score(data)` | 習得確率。列は (time, attribute)。 |

### `LongitudinalVBFitResult`

縦断モデルの `VB` の結果。`elbo` と事後標準偏差を持つ。

### `MultilevelFitResult`

マルチレベルモデルの結果。`parameters`, `latent`, `loglik`, `aic`, `bic`, `vcov`, `starts`, `summary()` もある。

| 属性・メソッド | 説明 |
|---|---|
| `cluster_classes` | `cluster_class`, `proportion`。 |
| `cluster_membership` | クラスタごとの、クラスタクラスの事後確率。 |
| `classes`, `attributes` | クラスタクラスごとのクラスの割合と習得率。 |
| `scores` | 推定に使った受検者の習得確率。 |

### `UtilityVBFitResult`

MC-rDINA モデルの結果。[`VBFitResult`](#vbfitresult) と同じで、次が違う。

| 属性・メソッド | 説明 |
|---|---|
| `parameters` | `item`, `param`（`intercept`, `discrimination`）, `option`, `mean`, `sd`。 |
| `monotonicity` | 正答の属性を持つ人のほうが正答を選ぶか。 |

### `MCSDTResult`

`fit_mc_sdt` の結果。`elbo`, `converged`, `n_iter` もある。

| 属性・メソッド | 説明 |
|---|---|
| `parameters` | `item`, `param`（`intercept`, `discrimination`）, `option`, `mean`, `sd`。 |
| `abilities` | 受検者ごとの `lambda` の事後分布: `mean`, `sd`, `a`, `b`。 |
| `knowledge` | 正答を知っている確率。受検者 × 項目。 |
| `option_probs` | 正答を知っているときと知らないときの、選択肢の確率。 |
| `options` | stick-breaking の順に並べた選択肢のコード。 |

## Q 行列

### `check_identifiability`

```text
check_identifiability(q_matrix, *, model="dina")
```

Q 行列が識別できる条件（Gu & Xu, 2021）を調べ、[`QMatrixIdentifiability`](#qmatrixidentifiability) を返す。

| 引数 | 説明 |
|---|---|
| `model` | `"dina"`（DINA と DINO）か `"general"`。 |

### `QMatrixIdentifiability`

`check_identifiability` の結果。

| 属性・メソッド | 説明 |
|---|---|
| `strict`, `generic` | `True`・`False`。定理で決まらないときは `None`。 |
| `conditions` | 条件ごとの成否。 |

### `estimate_q_matrix`

```text
estimate_q_matrix(data, *, n_attributes, method, initial_q=None, item_names=None,
    attribute_names=None)
```

反応データから Q 行列を推定し、方法ごとの結果を返す。

| 引数 | 説明 |
|---|---|
| `n_attributes` | 属性数。 |
| `method` | `StochasticVB`・`PenalizedEM`・`FactorLoading`。 |
| `initial_q` | Q 行列の初期値。既定は乱数。`FactorLoading` では使わない。 |
| `attribute_names` | 属性名。既定は `A1, A2, ...`。 |

### `FactorLoading`

```text
FactorLoading(criterion="row_mean", correlation="tetrachoric")
```

探索的因子分析の負荷量の二値化（Wang, Song & Ding, 2018）。決定論的。

| 引数 | 説明 |
|---|---|
| `criterion` | 基準値: `"row_mean"`・`"column_mean"`・(0, 1) の数。 |
| `correlation` | `"tetrachoric"` か `"pearson"`。 |

### `StochasticVB`

```text
StochasticVB(seed, n_runs=10, n_iter=550, n_discard=50, batch_size=300, tol=1e-05,
    max_iter=1000, item_prior=BetaPrior(a=1.0, b=1.0),
    class_prior=DirichletPrior(concentration=1.0))
```

DINA モデルの、ミニバッチの変分ベイズ（Oka & Okada, 2023）。

| 引数 | 説明 |
|---|---|
| `seed` | 乱数のシード（必須）。同じシードなら同じ結果になる。 |
| `n_runs` | 試行の数。それぞれ別の Q 行列から始める。 |
| `n_iter`, `n_discard` | 試行ごとの反復の数と、平均に入れない最初の反復の数。 |
| `batch_size` | ミニバッチの人数。 |
| `tol`, `max_iter` | ミニバッチでの変分ベイズの収束判定。 |
| `item_prior`, `class_prior` | 事前分布。 |

### `PenalizedEM`

```text
PenalizedEM(seed, penalty="scad",
    penalty_weights=(0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08),
    scad_shape=3.7, truncation=1.0, n_starts=5, tol=1e-06, max_iter=2000)
```

全属性の飽和ロジットモデルの罰則付き尤度（Chen et al., 2015）。属性は 8 個まで。

| 引数 | 説明 |
|---|---|
| `seed` | 乱数のシード（必須）。同じシードなら同じ結果になる。 |
| `penalty` | `"scad"`・`"lasso"`・`"truncated_lasso"`。 |
| `penalty_weights` | 罰則の重みの候補。BIC で選ぶ。 |
| `scad_shape`, `truncation` | SCAD の形状と truncated lasso の閾値。 |
| `n_starts` | 初期値の数。 |
| `tol`, `max_iter` | 収束判定と反復の上限。 |

### `QMatrixEstimate`

下の推定結果の基底クラス。`q_matrix`（項目 × 属性。属性の順序は任意）を持つ。

### `FactorLoadingEstimate`

ほかに次を持つ。

| 属性・メソッド | 説明 |
|---|---|
| `loadings`, `communalities`, `factor_correlation` | 回転後の負荷量、共通性、因子間の相関。 |

### `StochasticVBEstimate`

ほかに次を持つ。

| 属性・メソッド | 説明 |
|---|---|
| `mean_q` | 丸める前の Q 行列の平均。 |
| `elbo`, `run` | 試行ごとの ELBO の平均と、選んだ試行。 |

### `PenalizedEMEstimate`

ほかに次を持つ。

| 属性・メソッド | 説明 |
|---|---|
| `coefficients` | 罰則なしで推定し直した係数。 |
| `path` | 罰則の重みごとの `n_nonzero`, `loglik`, `bic`, `converged`, `selected`。 |
| `penalty_weight`, `loglik`, `bic`, `class_probs` | 選んだ重みと、その推定結果。 |

### `align_q_matrix`

```text
align_q_matrix(q_matrix, reference)
```

参照の Q 行列とできるだけ一致するように属性を並べ替え、Q 行列と順序を返す。

| 引数 | 説明 |
|---|---|
| `q_matrix`, `reference` | 同じ項目を同じ順に並べた Q 行列。 |

### `refine_q_matrix`

```text
refine_q_matrix(data, *, q_matrix, method=NPC(), max_iter=50, seed=0, item_names=None)
```

暫定の Q 行列を Chiu (2013) の方法で修正し、[`QRefinement`](#qrefinement) を返す。

| 引数 | 説明 |
|---|---|
| `method` | 分類に使う `NPC` の設定。 |
| `max_iter` | 全項目を一巡する回数の上限。 |
| `seed` | 同点から選ぶ乱数のシード。 |

### `QRefinement`

`refine_q_matrix` の結果。

| 属性・メソッド | 説明 |
|---|---|
| `q_matrix`, `initial_q_matrix` | 修正後と修正前の Q 行列。 |
| `modified` | 変わった要素: `item`, `attribute`, `initial`, `refined`。 |
| `classes`, `initial_classes` | それぞれの Q 行列での分類。 |
| `rss`, `history` | 項目ごとの残差平方和。ステップごとの記録。 |

## 属性数

### `parallel_analysis`

```text
parallel_analysis(data, *, seed, n_replications=100, correlation="pearson", quantile=None,
    item_names=None)
```

項目間相関の固有値を、並べ替えたデータの固有値と比べる（Horn, 1965）。[`ParallelAnalysis`](#parallelanalysis) を返す。

| 引数 | 説明 |
|---|---|
| `seed` | 乱数のシード（必須）。同じシードなら同じ結果になる。 |
| `n_replications` | 並べ替えたデータの数。 |
| `correlation` | `"pearson"` か `"tetrachoric"`。 |
| `quantile` | 並べ替えたデータの固有値の分位点。既定は平均。 |

### `ParallelAnalysis`

`parallel_analysis` の結果。`n_attributes` と `eigenvalues`（`component`, `data`, `reference`）を持つ。

### `compare_n_attributes`

```text
compare_n_attributes(data, *, candidates=range(1, 8), criterion="aic", q_method=None,
    validation="pvaf", item_model=None, method=None, item_names=None)
```

属性数ごとに因子負荷量で Q 行列を推定し、当てはめたモデルを比べる。[`AttributeNumberComparison`](#attributenumbercomparison) を返す。

| 引数 | 説明 |
|---|---|
| `candidates` | 属性数の候補。 |
| `criterion` | `"aic"` か `"bic"`。 |
| `q_method` | `FactorLoading` の設定。 |
| `validation` | Q 行列を 1 回検証する方法。しないなら `None`。 |
| `item_model`, `method` | 項目モデル（既定は `GDINA()`）と `EM` の設定。 |

### `AttributeNumberComparison`

`compare_n_attributes` の結果。`n_attributes`, `criterion`, `table`（候補ごとに 1 行）, `q_matrices` を持つ。

## ノンパラメトリックな分類

### `classify`

```text
classify(data, *, q_matrix, method=NPC(), seed=0, item_names=None)
```

受検者を、理想反応が最も近い属性パターンに分類する。

| 引数 | 説明 |
|---|---|
| `q_matrix` | Q 行列。`MCNPC` では (item, option) ごとに 1 行。 |
| `method` | `NPC()`（既定）・`GNPC()`・`MCNPC()`。 |
| `seed` | 同じ距離のパターンから選ぶ乱数のシード。 |

### `NPC`

```text
NPC(gate="and", distance="hamming", guess_weight=1.0, slip_weight=1.0)
```

DINA・DINO モデルの理想反応との距離（Chiu & Douglas, 2013）。

| 引数 | 説明 |
|---|---|
| `gate` | `"and"`（DINA）か `"or"`（DINO）。 |
| `distance` | `"hamming"` か `"weighted_hamming"`。 |
| `guess_weight`, `slip_weight` | 2 種類の不一致の重み（罰則付きの距離）。 |

### `GNPC`

```text
GNPC(start=NPC(), tol=0.0, max_iter=1000)
```

一部の属性を習得したパターンの理想反応をデータから推定する（Chiu, Sun & Bian, 2018）。

| 引数 | 説明 |
|---|---|
| `start` | 最初の分類。`NPC` の設定か `"proportional"`。 |
| `tol`, `max_iter` | クラスが変わる受検者の割合がこの値以下なら止める。反復の上限。 |

### `MCNPC`

```text
MCNPC(keys=None)
```

錯乱肢を属性に対応づけた多肢選択の項目（Wang, Chiu & Köhn, 2023）。

| 引数 | 説明 |
|---|---|
| `keys` | 項目の正答。ほかをすべて含む q ベクトルの選択肢がないときに必要。 |

### `NPCResult`

`NPC` による `classify` の結果。

| 属性・メソッド | 説明 |
|---|---|
| `patterns`, `classes` | 受検者ごとのパターン。0/1 の表とラベル。 |
| `distances` | 受検者と各パターンの距離。 |
| `n_tied` | 最小の距離をとるパターンの数。2 以上なら乱数で選んだ。 |
| `ideal_responses`, `item_weights` | 理想反応（パターン × 項目）と項目の重み。 |

### `GNPCResult`

`NPCResult` と同じで `item_weights` はない。`ideal_responses` は推定値で、`history`, `n_iter`, `converged` を持つ。

### `MCNPCResult`

`NPCResult` と同じで、`keys` を持つ。`ideal_responses` は理想の選択肢（NaN は、対応づけていないどの選択肢でもよい）。

## データ生成とデータセット

### `simulate`

```text
simulate(spec, n_persons, *, guessing=0.2, slip=0.2, class_probs=None,
    transition_probs=None, seed=None)
```

反応データを生成する。必要な属性がない人は `guessing`、すべてある人は `1 - slip` の確率で正答し、一部だけある人はその間になる。

| 引数 | 説明 |
|---|---|
| `n_persons` | 人数。 |
| `guessing`, `slip` | 1 つの値か、Q 行列の行ごとの値。 |
| `class_probs` | クラスの割合。受検者ごとの行も可。既定は一様。`spec` の属性の分布は使わない。 |
| `transition_probs` | 縦断モデルの遷移行列。 |
| `seed` | シードか NumPy の乱数生成器。 |

### `SimulatedData`

`simulate` の結果。

| 属性・メソッド | 説明 |
|---|---|
| `responses` | 反応データ。受検者 × 項目。 |
| `attributes` | 真の属性パターン。 |
| `parameters`, `item_class_probs`, `class_probs`, `transition_probs` | 生成に使った値。 |

### `flexpydcm.datasets`

`load_ecpe()` と `load_fraction_subtraction()` は、`responses` と `q_matrix` を持つ `Dataset` を返す。[分析例](examples.ja.md)を参照。

## エラーと警告

`flexpydcm.errors` にある。

### `FlexpydcmError`

エラーの基底クラス。

### `SpecificationError`

モデル・データ・設定が合っていない（`ValueError` でもある）。

### `PrecisionError`

`jax_enable_x64` が無効（`RuntimeError` でもある）。

### `FlexpydcmWarning`

警告の基底クラス。

### `ConvergenceWarning`

`max_iter` で推定が止まった。

### `IdentificationWarning`

識別されていないか、発散しているパラメタがある。

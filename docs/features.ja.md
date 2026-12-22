# 機能一覧

[English](features.md) | 日本語

flexpydcm でできることと、それぞれの制限をテーマ別にまとめる。使い方は[ユーザーガイド](guide.ja.md)、引数は
[API リファレンス](reference.ja.md)、何で確かめたかは[精度と検証](accuracy.ja.md)を参照。

## モデル

### 項目モデル

`GDINA`（リンク関数 identity / logit / log）, `DINA`, `DINO`, `ACDM`, `LLM`, `RRUM`, `GDM`,
`SPCDM` と `FAM`（リンク関数 identity / logit / log）。

### パラメタの固定と等値

項目パラメタの固定（`Model.fix`）と項目間の等値（`Model.equal_across_items`）。EM のみで、制約でつながる項目は
合同に推定する。

VB、群別にした項目、`item_model_tests`・`dif`・`validate_q_matrix` とはまだ併用できない。

### 単調な項目

単調な項目（`GDINA`・`DINA`・`DINO` の `monotone=True`）。EM のみ。M ステップは属性パターンの順序のもとでの正答率の
単調回帰（isotonic regression）で、順序制約のもとでの厳密な最大化になる。G-DINA は必要な属性が 4 つまでの項目。
標準誤差は順序制約を考慮しない（制約のない項目と同じ計算）。制約付きの尤度には複数の極大がありうる。

### 多値属性

多値属性（`attribute_levels`）。G-DINA 系のモデルは pG-DINA（求める水準に達したかの指示変数）、`SPCDM` は飽和した多値属性
CDM（sp-CDM。必要な属性の水準とその組み合わせごとに効果を持つ。2 値属性では G-DINA モデル）、`FAM` はその主効果だけのモデル
（identity リンクで fA-M、logit リンクで交互作用なしの logit sp-CDM、log リンクで RUM-PA。2 値属性では ACDM・LLM・RRUM）で、
求める水準を上限（`required_level="maximum"`、max-fA-M）や下限（`"minimum"`、min-fA-M）にもできる。`GDM` は水準を等間隔とした
2PL 型の一般診断モデルで、求める水準で上限を切ることもできる（`GDM(required_level="maximum")`。GDM-PA:
logit P = delta_0 + sum_k delta_k min(q_jk, alpha_k)）。クラスをよく識別しないデータ（属性・水準ごとの項目が少ない）では sp-CDM の尤度に極大が複数
あることがあるので、複数の初期値（`EM(n_starts=...)`）を試す。EM のみで、属性の分布は飽和モデルか高次モデル（`HigherOrder`。多値の属性は隣接カテゴリの
ロジット。Zhan, Wang & Li, 2020）。

VB、ほかの属性の分布、属性の階層、多母集団、固定・等値のパラメタ、
単調な項目、多値反応・縦断データ、診断（`item_fit`, `m2`, `person_fit`, `classification_accuracy`,
`item_model_tests`, `dif`, `validate_q_matrix`）とはまだ併用できない。

### 多値反応

多値反応の sequential モデル（`Model.sequential`）。各段階は、前の段階を通過した人だけが答える 2 値の項目モデル
（G-DINA, DINA, ACDM など）。EM のみ。`item_model_tests()` は 2 つ以上の属性を要する段階ごとに検定し、
`validate_q_matrix()` は段階ごとの q ベクトルを検証し（PVAF と stepwise Wald）、`m2()` は項目得点の
限定情報の適合度を返す。多母集団では項目を全段階まとめて群別にでき（`free_across_groups`）、`dif()` は
項目ごとに全段階をまとめて検定する。

固定・等値のパラメタ、2 値反応を前提にしたほかの診断（`item_fit`,
`person_fit`）とはまだ併用できない。

### MC-DINA モデル

多肢選択の MC-DINA モデル（`Model.mc_dina`）。属性パターンを、q ベクトルが一致する選択肢でグループに分け、
グループごとに選択肢の確率を持つ。選択肢の確率を逐次的な形に書き直して推定する。EM（選択肢の確率の標準誤差は
デルタ法）と、グループごとの選択肢の確率に Dirichlet 事前分布を置く VB（`VB(option_prior=...)`;
Yamaguchi, 2020）。

固定・等値のパラメタ、群別にした項目、2 値反応を前提にした診断とはまだ併用できない。

### MC-rDINA モデル

錯乱肢を属性に対応づけない項目の MC-rDINA モデル（`Model.mc_rdina`; DeCarlo, 2025）。正答を参照の選択肢とし、
錯乱肢ごとに切片 `b` と正答の属性の効果 `d`（項目ごとに、錯乱肢ごとに自由か、すべて等しい）を持つ。選択肢は
隣り合う選択肢の効用の差による stick-breaking（正答が先か提示順）で選ばれ、Pólya-Gamma 拡張で更新が閉形式になり、
パラメタの事後分布を正規分布で求める（VB のみ）。受け付ける設定では DeCarlo の softmax の形と同じ選択肢の確率になる:
効果が自由なとき（どの順序でも。MC-DINA モデルと同じ尤度で、`b` と `d` は DeCarlo とは別の座標）と、効果が等しく
正答が先のとき（`d` は同じ）。属性に対応づけた錯乱肢、効果のグループ、正答が先でない順序での等しい効果は、
softmax の形とは別の制約になるので受け付けない。単調性は報告するだけで強制しない（`monotonicity`）。

多母集団、
構造化した属性の分布、`simulate`、2 値反応を前提にした診断とはまだ併用できない。

### MC-SDT モデル

多肢選択の信号検出モデル（`fit_mc_sdt`; DeCarlo, 2021）。受検者は受検者ごとの確率 `lambda`（Beta 事前分布）で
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

### 縦断データ

縦断データの隠れマルコフ DCM（`Model.longitudinal`）。最初の時点のクラスの割合と、隣り合う時点の組ごとの遷移行列を、
前向き・後ろ向きアルゴリズムの EM（項目パラメタの標準誤差つき）か、最初の時点の割合と遷移行列の各行に Dirichlet
事前分布を置く VB（`VB(transition_prior=...)`; Yamaguchi & Martinez, 2024。項目は `GDINA`, `DINA`, `DINO`）で
推定する。項目パラメタは時点の間で共通か時点ごと。途中の時点の欠測も扱える。遷移には制約を置ける（EM のみ）:
指定した属性の忘却なし（構造的なゼロ）、属性ごとに独立な遷移（属性ごとの習得と忘却の確率）、時点の間で共通の遷移。
どの組み合わせでも M ステップは閉形式で、SE も出す。

多母集団、属性の階層、固定・等値のパラメタ、横断データ用の診断とは
まだ併用できない。

## 属性の分布と母集団

### 構造モデル

`Saturated`（既定）, `Independent`, `LogLinear`, `HigherOrder`（傾きは free / equal / fixed。多値属性にも使える）,
`Tetrachoric`（属性を多変量正規の二値化とみなす。Hartz, 2002; Templin et al., 2008。属性 2〜5 個の構造なしの相関行列を
Plackett の恒等式と Gauss-Legendre 求積で計算するか、1 因子。閾値・相関・負荷量をデルタ法の SE つきで報告）,
`BayesNet`（属性の DAG と制約のない条件付き確率表。ソフトな階層。M ステップは閉形式。属性階層と併用するときは、
前提の属性を親にする）。
`Model.with_hierarchy` による属性階層（許容パターンの制限）はどの分布とも併用可。禁止されたパターンでしか
使われない項目パラメタは識別されないので除く（`n_params` に数えない）。

- `VB` は `Saturated`（属性階層つきも可）のみ

### 共変量

`Model.with_covariates` と `fit(..., covariates=DataFrame)` で、受検者ごとのクラスの割合を
数値の共変量で表す（Dayton & Macready, 1988; Bandeen-Roche et al., 1997）。`Saturated` では属性をひとつも
習得していないパターンを基準とする多項ロジット、`Independent`・`LogLinear` では主効果を共変量の線形関数とし、
交互作用には共変量を入れない。`HigherOrder` では能力を共変量に回帰する潜在回帰（θ_i ~ N(x_i'γ, 1)。切片なし。
求積点を受検者ごとの平均にずらす。共変量が属性に逆向きに効くと、傾きが 0 に、γ が無限大に向かい、`fit` が警告する）。EM で、標準誤差（`hessian`・`opg`・`sandwich`）つき。`score()` と
`prior_class_probs()` は共変量を受け取る。

多母集団、属性の階層、多値属性、縦断モデル、
マルチレベルモデル、`VB` とはまだ併用できない。全員に共通のクラスの割合を前提にする診断（適合度、分類精度、項目モデルの検定、
個人適合度、Q 行列の検証）はエラーになる。共変量は標準化せず、カテゴリ変数は数値に直して渡す。

### 多母集団

`Model.with_groups` で群ごとの潜在分布、`free_across_groups` で群別の項目パラメタ
（George & Robitzsch, 2014）。EM のみ。適合度・分類精度・`item_model_tests` は単一母集団のみ。

### 混合モデル

混合モデル（`Model.with_mixture`）: 観測されない成分ごとに属性の分布（`Saturated`・`Independent`・`LogLinear`・`HigherOrder`）と、`free_across_groups` で
指定した項目のパラメタを推定する（von Davier, 2007, 2010）。（成分, パターン）をクラスとするモデルとして推定するので、
閉形式の M ステップと SE はそのまま使える。EM のみ。

観測された群、マルチレベルモデル、共変量、縦断データ、多値属性・多値反応、適合度などの診断とは
まだ併用できない。

### マルチレベルモデル

マルチレベルモデル（`Model.with_clusters`）: 受検者はクラスタに属し、各クラスタは W 個の潜在的なクラスタクラスの
どれかに属して、クラスごとに属性の分布（どの構造モデルでも可）を持つ。項目パラメタは共通（Vermunt, 2003）。
2 段階の E ステップの EM で推定し、SE はクラスタを独立な単位として計算する。EM のみ。

群、縦断データ、多値属性・多値反応、
固定・等値の項目パラメタ、適合度などの診断とはまだ併用できない。クラスタクラス内の分布が飽和のモデルは R glca と照合済み。

## 推定とスコアリング

### 推定法

- `EM`: 周辺最尤法。共分散（`res.vcov`）は自動微分で求めた観測情報行列（`se="hessian"`）、スコアの外積
  （`"opg"`）またはサンドイッチ型（`"sandwich"`）。多重初期値（`EM(n_starts=..., seed=...)`）: ランダムな初期値から
  短い EM を回し、よいものだけ収束まで続けて最も高い最大値を採る（`res.starts`）。縦断モデルでは遷移行列の各行も
  ランダムに引く
- `VB`: 平均場変分ベイズ（Beta / Dirichlet 共役事前分布）。`GDINA`, `DINA`, `DINO`、MC-DINA モデル、
  縦断モデル（受検者の時点間のクラスの依存は近似に残す）に対応。MC-rDINA モデルでは効用に正規事前分布を置き、stick-breaking と
  Pólya-Gamma 拡張で推定する
- 長い推定の監視: `fit(..., progress=True)` は `stderr` に 1 行（反復・対数尤度または ELBO・最大変化量）を上書き表示する
  （端末以外では要約行のみ。`FLEXPYDCM_PROGRESS=0` で無効化）。`fit(..., verbose=1)` は段階ごとに、`verbose=2` は反復・初期値ごとに
  `flexpydcm` ロガーへ記録を出す。どちらも推定値は変わらない

### 欠測・スコアリング・データ生成

欠測データ（NaN）、AIC / BIC、EAP / MAP / MLE によるスコアリング、`simulate` によるデータ生成（sequential・MC-DINA・
縦断モデルを含む。縦断モデルは最初の時点のクラスの割合と遷移行列を指定できる）。

## 適合度・検定・分類精度

### モデルと項目の適合度

`FitResult.m2()` による M2・RMSEA2・SRMSR（Maydeu-Olivares & Joe, 2005; Hansen et al., 2016。
sequential モデルでは項目得点の平均と積の平均を使う; Maydeu-Olivares & Joe, 2014）、
`item_fit()` / `item_pair_fit()` による項目適合度（Chen, de la Torre & Zhang, 2013）。

### モデル比較

`item_model_tests()` による項目ごとの縮約モデルの Wald 検定・尤度比検定（de la Torre & Lee, 2013;
Ma, Iaconangelo & de la Torre, 2016; Sorrel et al., 2017）、`lr_test()` による入れ子のモデルの尤度比検定。

### 特異項目機能（DIF）

`FitResult.dif()` による項目ごとの Wald 検定（Hou, de la Torre & Nandakumar, 2014）・尤度比検定。
アンカーは検定しないほかの全項目。

### 個人適合度

`person_fit()` による異常に高い・低い反応の尤度比検定（appropriateness; Liu, Douglas &
Henson, 2009）と `lz`（Drasgow, Levine & Williams, 1985; Cui & Li, 2015）。`lz` は R の GDINA・CDM に
参照がないため、式との照合だけ。

### 分類の精度と一貫性

`classification_accuracy()`（Cui, Gierl & Chang, 2012; Wang et al., 2015）。EM・VB の両方。

## Q 行列

### Q 行列の検証

`validate_q_matrix()` による PVAF（de la Torre & Chiu, 2016）、stepwise Wald
（Ma & de la Torre, 2020）、Hull 法（指標は PVAF または McFadden の R2; Nájera et al., 2021。1 回の適用で、
反復はしない）。単一母集団のみ。sequential モデルでは段階ごとの q ベクトルを PVAF と stepwise Wald で検証する
（Hull 法は未対応）。

### 識別性

`check_identifiability()`（Gu & Xu, 2021）。DINA・DINO モデルの必要十分条件と、一般の
モデルの必要条件・generic な識別性の十分条件。定理で決まらない場合は `None` を返す。

### 推定: 変分ベイズ

DINA モデルの Q 行列の推定: `estimate_q_matrix()`。ミニバッチ上の変分ベイズと q ベクトルの探索
（`StochasticVB`; Oka & Okada, 2023）。乱数を使うがシードで再現できる。参照実装との数値照合はしていない
（[精度と検証](accuracy.ja.md)を参照）。

### 推定: 罰則付き尤度

`estimate_q_matrix(method=PenalizedEM())`。全属性の飽和ロジットモデルに
SCAD・lasso（Chen et al., 2015）または truncated lasso（Xu & Shang, 2018）の罰則をかけ、罰則なしで
推定し直した BIC で重みを選ぶ。属性は 8 個まで。初期値に乱数を使うがシードで再現できる。参照実装との
数値照合はしていない（[精度と検証](accuracy.ja.md)を参照）。

### 推定: 因子負荷量

`estimate_q_matrix(method=FactorLoading())`（Wang, Song & Ding, 2018）。
四分相関、重みなし最小二乗法の因子分析、斜交 quartimin 回転のあと、負荷量を項目平均・因子平均・固定値で
二値化する。R の cdmTools・psych・sirt と照合済み。

### 属性数

`parallel_analysis()`（Horn, 1965。Pearson または四分相関の固有値を、列ごとに並べ替えたデータの
固有値と比べる。シードで再現できる）と `compare_n_attributes()`（推定した Q 行列を PVAF・stepwise Wald・
Hull 法のいずれかで 1 回検証し、当てはめたモデルの AIC・BIC を比べる）。選択規則は参照実装と照合していない（[精度と検証](accuracy.ja.md)を参照）。

## ノンパラメトリックな方法

### 分類と Q 行列の精緻化

`classify()`。`NPC`（Chiu & Douglas, 2013。DINA・DINO の理想反応へのハミング距離・
重み付きハミング距離・罰則付きハミング距離）と `GNPC`（Chiu, Sun & Bian, 2018。一部の属性を習得したパターンの
理想反応を分類と交互に最小二乗法で推定）、錯乱肢をコード化した多肢選択式項目の `MCNPC`（Wang, Chiu & Köhn,
2023）、Q 行列の精緻化 `refine_q_matrix()`（Chiu, 2013）。欠測の反応は距離に入れない。R の NPCDTools と照合済み。

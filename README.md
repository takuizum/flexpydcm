# flexpydcm

Python + JAX による診断分類モデル（DCM / CDM）のライブラリ。

```python
import jax

jax.config.update("jax_enable_x64", True)  # 倍精度が必須（ライブラリ側では変更しない）

import pandas as pd
from flexpydcm import DINA, EM, GDINA, VB, BetaPrior, Model, fit

q_matrix = pd.read_csv("q_matrix.csv", index_col=0)  # 行 = 項目, 列 = 属性, 0/1
df = pd.read_csv("responses.csv")  # 列 = 項目, 0/1, 欠測は NaN

spec = Model.uniform(GDINA(), q_matrix=q_matrix)
res = fit(spec, df)  # 周辺最尤法 (EM)

res  # 要約
res.parameters  # DataFrame: item, param, estimate, se
res.item_probabilities  # DataFrame: item, pattern, probability
res.classes  # DataFrame: pattern, proportion
res.attributes  # DataFrame: attribute, prevalence
res.loglik, res.aic, res.bic
res.vcov  # 自由パラメタの共分散行列。行と列は res.free_parameters の順
res.m2(df)  # 限定情報適合度: M2, df, p, RMSEA2 と 90% 区間, SRMSR
res.item_fit(df)  # 項目ごと: 正答率の残差と、他項目との相関・対数オッズ比の最大 |z|
res.item_pair_fit(df)  # 項目対ごとの相関・対数オッズ比の残差
res.classification_accuracy(df)  # 分類の精度と一貫性（パターン・属性ごと、分類行列）
res.score(df, method="EAP")  # 属性ごとの習得確率。"MAP" / "MLE" は 0/1 の属性パターン
```

項目ごとにモデルを変える場合:

```python
spec = Model.from_items({"q1": DINA(), "q2": GDINA(), ...}, q_matrix=q_matrix)
res = fit(spec, df, method=EM(tol=1e-6, max_iter=5000), se="hessian")
fit(spec, df, se="opg")  # 標準誤差: "hessian"（既定）/ "opg" / "sandwich"
```

項目ごとに縮約モデルを検定し、入れ子のモデルを比べる:

```python
from flexpydcm import lr_test

full = fit(Model.uniform(GDINA(), q_matrix=q_matrix), df, se="opg")
full.item_model_tests()  # Wald 検定: item, model, x2, df, p, adj_p（DINA / DINO / ACDM / LLM / RRUM）
full.item_model_tests(df, test="lr")  # 項目ごとに推定し直す尤度比検定
lr_test(fit(Model.uniform(DINA(), q_matrix=q_matrix), df), full)  # 入れ子のモデルの尤度比検定
check = full.validate_q_matrix(df)  # PVAF による Q 行列の検証（method="stepwise_wald" も可）
check.q_matrix, check.changed  # 提案する Q 行列と、変わった要素
```

変分ベイズ（決定論的な座標上昇法）:

```python
res = fit(spec, df, method=VB(item_prior=BetaPrior(1, 1)))
res.elbo  # 対数周辺尤度の下限（モデル比較に使える）
res.parameters  # DataFrame: item, param, mean, sd
res.item_probabilities  # DataFrame: item, pattern, probability, sd
```

構造モデル（属性パターンの分布）と属性階層:

```python
from flexpydcm import HigherOrder, Independent, LogLinear

spec = Model.uniform(GDINA(), q_matrix=q_matrix)
res = fit(spec.with_latent(HigherOrder(slopes="equal")), df)  # 高次モデル
res.latent  # DataFrame: param, estimate, se（切片・傾き）
fit(spec.with_latent(Independent()), df)  # 属性が独立
fit(spec.with_latent(LogLinear(max_order=2)), df)  # 対数線形（2次の交互作用まで）

# 属性階層: A1 を習得していないと A2 は習得できない、…
fit(spec.with_hierarchy([("A1", "A2"), ("A2", "A3")]), df)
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

## 現在の機能

- 項目モデル: `GDINA`（リンク関数 identity / logit / log）, `DINA`, `DINO`, `ACDM`, `LLM`, `RRUM`
- 推定法
  - `EM`: 周辺最尤法。共分散（`res.vcov`）は自動微分で求めた観測情報行列（`se="hessian"`）、スコアの外積
    （`"opg"`）またはサンドイッチ型（`"sandwich"`）
  - `VB`: 平均場変分ベイズ（Beta / Dirichlet 共役事前分布）。`GDINA`, `DINA`, `DINO` に対応
- 構造モデル: `Saturated`（既定）, `Independent`, `LogLinear`, `HigherOrder`（傾きは free / equal / fixed）。
  `Model.with_hierarchy` による属性階層（許容パターンの制限）はどの分布とも併用可
  - `VB` は `Saturated`（属性階層つきも可）のみ
- 多母集団: `Model.with_groups` で群ごとの潜在分布、`free_across_groups` で群別の項目パラメタ
  （George & Robitzsch, 2014）。EM のみ。適合度・分類精度・`item_model_tests` は単一母集団のみ
- Q 行列の検証: `validate_q_matrix()` による PVAF（de la Torre & Chiu, 2016）と stepwise Wald
  （Ma & de la Torre, 2020）。単一母集団のみ
- DIF: `FitResult.dif()` による項目ごとの Wald 検定（Hou, de la Torre & Nandakumar, 2014）・尤度比検定。
  アンカーは検定しないほかの全項目
- 欠測データ（NaN）、AIC / BIC、EAP / MAP / MLE によるスコアリング、`simulate` によるデータ生成
- 適合度: `FitResult.m2()` による M2・RMSEA2・SRMSR（Maydeu-Olivares & Joe, 2005; Hansen et al., 2016）、
  `item_fit()` / `item_pair_fit()` による項目適合度（Chen, de la Torre & Zhang, 2013）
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
- `benchmarks/compare_item_fit.py`: R の GDINA `itemfit()` と項目適合度を比較。GDINA は期待値を応答の
  シミュレーションで近似し、flexpydcm は厳密に計算するので、期待値と z はシミュレーション誤差の範囲で一致し、
  観測値と多重比較の補正は一致する（`tests/test_item_fit.py`）。欠測があるとき、flexpydcm は標準誤差に
  回答者数を使い、GDINA は全体の人数を使う
- `benchmarks/compare_classification.py`: R の CDM `cdm.est.class.accuracy()`（`Pa_est`・`Pc_est`、MAP と MLE、
  パターンと属性）および GDINA `CA()`（`tau`・`tau_k`・`tau_l`）と、各パッケージの推定値で評価した値が
  欠測ありも含めて一致する（`tests/test_classification.py`）
- `benchmarks/compare_se.py`: `se="opg"` の項目パラメタの共分散が R の GDINA `vcov(fit, SE.type = 3)` と
  一致する（`tests/test_se.py`）。確率の境界に張り付いたパラメタは、GDINA と同じく内点として微分する
- `benchmarks/compare_item_model_tests.py`: 項目ごとの Wald 検定が R の GDINA
  `modelcomp(method = "Wald", Wald.args = list(SE.type = 3))` と GDINA の推定値で評価して一致し、
  尤度比検定が GDINA で縮約モデルを推定し直した逸脱度の差と一致する（`tests/test_item_model_tests.py`）
- `benchmarks/compare_multigroup.py`: 2 群の DINA・G-DINA で、全項目共通・2 項目群別・全項目群別の推定が
  R の CDM `gdina(group =, invariance =)`（全項目共通は GDINA `GDINA(group =)` とも）と対数尤度・パラメタ数・
  項目確率・群ごとのクラス割合で一致する（`tests/test_multigroup.py`）
- `benchmarks/compare_dif.py`: DIF の Wald 検定が R の GDINA `dif(SE.type = 3)` と一致し（GDINA と同じく群の間の
  共分散を除いた場合。flexpydcm の既定はそれを含めるので値が大きくなる）、尤度比検定が CDM で項目を群別にして
  推定し直した対数尤度の差と一致する（`tests/test_dif.py`）
- `benchmarks/compare_q_validation.py`: PVAF の表と提案する Q 行列が R の GDINA `Qval(method = "PVAF")` と、
  stepwise Wald の検定の p 値（第 1 ステップ）と提案する Q 行列が `Qval(method = "wald")` と一致する
  （`tests/test_q_validation.py`）。誤指定した 3 項目がどちらの方法でも真の q ベクトルに戻る
- `benchmarks/compare_variationaldcm.py`: R の variationalDCM と変分ベイズを比較。
  `--write-reference` で保存した参照値を `tests/test_variationaldcm.py` が使う（テストに R は不要）

## 開発

開発フロー（ブランチ運用・CI・リリース）は [CONTRIBUTING.ja.md](https://github.com/takuizum/flexpydcm/blob/main/CONTRIBUTING.ja.md) を参照。

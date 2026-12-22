# 精度と検証

[English](accuracy.md) | 日本語

flexpydcm の結果を何で確かめているか、R とどこまで一致するか、どこが違うかをまとめる。

## 確かめ方

flexpydcm は R のコードの移植ではなく、論文の式から実装している。何と比べるかは機能によって違う。

- **R にある機能**は、R のパッケージ（GDINA・CDM・variationalDCM と、下に挙げるもの）と数値で照合する。参照値は R で
  一度計算して `tests/reference/` に保存し、テストは R なしでそれと比べる。
- **決定論的な参照実装がない機能**は、別の方法をいくつか組み合わせて確かめる。照合済みの機能に帰着する特殊型、尤度の
  独立な計算、推定値で勾配が 0 になること、シミュレーションでのパラメタの回復である。表では「参照なし」と書く。

参照値の計算と比較は `benchmarks/` のスクリプトで行う。

| 機能 | 比較の相手 |
|---|---|
| G-DINA, DINA, DINO, ACDM, LLM, RRUM | R の GDINA・CDM |
| 標準誤差（`se="opg"`） | R の GDINA |
| 単調な項目 | R の GDINA |
| 項目パラメタの固定 | R の CDM・GDINA |
| 項目間の等値 | 参照なし（勾配、複製した項目） |
| sequential モデル | R の GDINA |
| 多値属性: pG-DINA, GDM | R の GDINA・CDM |
| 多値属性: `SPCDM`, `FAM`, GDM-PA | 参照なし（特殊型、尤度の独立な計算） |
| 四分相関型の構造モデル | R の mvtnorm（クラスの割合と構造の部分） |
| 多値属性の高次モデル | R の mirt（構造の部分） |
| `BayesNet` | R で直接最大化した尤度 |
| 共変量 | R の nnet・`glm`・`optim`（構造の部分）、R の poLCA（モデル全体は 1 つの場合だけ） |
| 多母集団 | R の CDM・GDINA |
| 混合モデル | R の CDM（飽和分布） |
| マルチレベルモデル | R の glca（飽和分布） |
| MC-DINA | R の CDM（EM）、R の variationalDCM（VB） |
| MC-rDINA | 参照なし（NumPy による直接の実装、MC-DINA の推定値） |
| MC-SDT | 著者の Julia のコード |
| 縦断モデル | TDCM と同じ呼び方の R の CDM（EM）、R の variationalDCM（VB） |
| 遷移の制約 | R の CDM、R で直接最大化した尤度 |
| 変分ベイズ | R の variationalDCM |
| M2・RMSEA2・SRMSR、項目適合度 | R の GDINA |
| 個人適合度 | R の CDM（appropriateness）。`lz` は式との照合だけ |
| 分類精度 | R の CDM・GDINA |
| 項目ごとのモデルの検定、DIF | R の GDINA・CDM |
| Q 行列の検証、識別性 | R の GDINA・cdmTools |
| Q 行列の推定: `FactorLoading` | R の cdmTools・psych・sirt |
| Q 行列の推定: `StochasticVB`, `PenalizedEM` | 参照なし（シミュレーションでの Q 行列の回復、停留条件） |
| NPC, GNPC, MC-NPC, Q 行列の精緻化 | R の NPCDTools |

## 同梱データでの R との比較

同梱の 2 つのデータを flexpydcm と R の GDINA 2.13.2・CDM 8.3.14 で推定し（飽和した属性分布、収束判定
1e-10）、差の最大値を比べた（[`benchmarks/compare_datasets.py`](../benchmarks/compare_datasets.py)。R の結果は [`tests/reference/datasets.json`](../tests/reference/datasets.json) に
保存し、[`tests/test_datasets.py`](../tests/test_datasets.py) が R なしで照合する）。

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

[`tests/test_datasets.py`](../tests/test_datasets.py) が最初の 2 つの再現を R なしで確かめる。

## 機能ごとの詳細

### 推定と項目モデル

- [`benchmarks/compare_r.py`](../benchmarks/compare_r.py): R の CDM（および GDINA）と EM の対数尤度を比較
- [`benchmarks/compare_datasets.py`](../benchmarks/compare_datasets.py): 同梱の ECPE・分数の引き算データで、対数尤度・パラメタ数・項目確率・クラスの割合・
  受検者の習得確率が R の GDINA `GDINA()` と一致する（[`tests/test_datasets.py`](../tests/test_datasets.py)。上の「[同梱データでの R との比較](#同梱データでの-r-との比較)」）
- [`benchmarks/compare_se.py`](../benchmarks/compare_se.py): `se="opg"` の項目パラメタの共分散が R の GDINA `vcov(fit, SE.type = 3)` と
  一致する（[`tests/test_se.py`](../tests/test_se.py)）。確率の境界に張り付いたパラメタは、GDINA と同じく内点として微分する
- [`benchmarks/compare_monotone.py`](../benchmarks/compare_monotone.py): 単調な項目を R の GDINA `mono.constraint = TRUE` と比較（ECPE の G-DINA、属性が
  4 つまでの G-DINA 項目を含み一部は制約なしのシミュレーション、逆転した項目を 2 つ含む DINA）。対数尤度は 5e-11 と
  5e-8、項目とクラスの確率は 3e-7 で一致する（[`tests/test_monotone.py`](../tests/test_monotone.py)）。逆転項目のケースでは GDINA の最適化が
  習得者を非習得者より 5e-7 低いまま残して反復上限で止まり、対数尤度が順序を厳密に守る flexpydcm より 5e-4 高い。
  制約付きの尤度には複数の極大がありうるため、ノイズの大きいデータでは開始値の違う両者が別の極大に止まることがある
- [`benchmarks/compare_constraints.py`](../benchmarks/compare_constraints.py): 固定したパラメタは R の CDM `gdina(delta.fixed =)`（項目全体の固定）および
  GDINA `GDINA(model = "UDF")`（交互作用を 0 に固定）と、対数尤度（3e-10）・パラメタ数・項目とクラスの確率で一致する
  （[`tests/test_constraints.py`](../tests/test_constraints.py)）。項目間の等値は、CDM の `delta.designmatrix` はパラメタ数こそ同じだが尤度の最大値の
  はるか手前で止まるため、推定値での周辺対数尤度の勾配と、複製した項目（等値にしても制約のない推定と一致する）で確かめる
- [`benchmarks/compare_sequential.py`](../benchmarks/compare_sequential.py): GDINA 同梱の `sim21seqDINA` で、sequential の DINA・G-DINA・A-CDM（と 5% を
  欠測にした G-DINA）を R の GDINA `GDINA(sequential = TRUE)` と比較。対数尤度は 6e-11、カテゴリ確率は 3e-8、
  クラスの割合は 7e-9、習得確率は 1.4e-7、OPG 標準誤差は相対 5e-10 で一致する（[`tests/test_sequential.py`](../tests/test_sequential.py)）

### 属性の分布

- [`benchmarks/compare_tetrachoric.py`](../benchmarks/compare_tetrachoric.py): 四分相関型の構造モデルを R の mvtnorm と比較。最尤推定する DCM のパッケージはない
  （CDM の `gdina(HOGDINA = 1)` は 1 因子モデルを二変量ごとの四分相関と最小二乗の因子分析で推定する）。属性 2〜5 個
  （相関は 0.99 まで）のクラスの割合は `pmvnorm(algorithm = Miwa())` と 3e-10 まで一致する。例外の 5 属性の 1 ケースでは
  Miwa の格子が `abseps = 1e-12` の Genz-Bretz と 9e-6 ずれ、flexpydcm は Genz-Bretz と 9e-9 まで一致する。クラスの度数を
  与えたときの構造モデルの推定値は、Miwa の確率を `optim` で最大化した値と 1e-7 まで一致する（構造なしの 3・4 属性、
  負荷量が自由・等値の 1 因子、EM の当てはめの事後の度数）（[`tests/test_tetrachoric.py`](../tests/test_tetrachoric.py)）
- [`benchmarks/compare_polytomous_higher_order.py`](../benchmarks/compare_polytomous_higher_order.py): 多値属性の高次モデル。DCM のパッケージには参照がない（R の GDINA の
  `att.dist = "higher.order"` は水準を 2 値として扱い、水準 2 以上でパターンの確率の和が 1 にならない。CDM には多値属性の
  高次モデルがない）。クラスの期待度数を与えたときの構造モデルの M ステップは、属性パターンを度数で重み付けした一般化部分得点
  モデル（2 値の属性は 2PL）になるので、同じ求積点で R の mirt（`survey.weights`、`theta_lim = c(-6, 6)`）と比較。水準数
  3・2・4 の 3 属性で傾きが free・equal・fixed の場合と、6000 人のシミュレーションデータへの EM の当てはめの事後のクラスの
  度数で、構造モデルの対数尤度は 1e-10、切片と傾きは 3e-6 まで一致する（[`tests/test_polytomous_higher_order.py`](../tests/test_polytomous_higher_order.py)。
  クラスの割合を直接の計算と 1e-13 まで照合し、シミュレーションでのパラメタの回復も確かめる）
- [`benchmarks/compare_bayes_net.py`](../benchmarks/compare_bayes_net.py): `BayesNet` を R で周辺尤度を直接最大化した値と比較。最尤推定する R のパッケージは
  ない（CDM の `reduced.skillspace` は対数線形の係数を重みつき最小二乗で推定する）。そこで R の側で、辺から DINA と
  ネットワークの尤度を書き、`optim`（BFGS、解析的な勾配）で最大化した。鎖、v 構造、ハードな階層つき、4 属性の木の
  どれでも、対数尤度は 1e-10、項目と条件付き確率は 1e-7、SE（数値ヘッセ行列の逆行列とデルタ法）は 4e-9 まで一致する。
  辺のないモデルは `Independent` を、完全な DAG は `Saturated` を（属性階層の有無によらず）再現する
  （[`tests/test_bayes_net.py`](../tests/test_bayes_net.py)）
- [`benchmarks/compare_covariates.py`](../benchmarks/compare_covariates.py): 構造モデルの共変量。DCM と共変量を決定論的な方法で一緒に推定する R の
  パッケージはない（CDM の `gdm()`・`gdina()` と GDINA は群だけを扱う）ので、構造の部分を単独で R と比べる。
  事後のクラス確率を固定すると M ステップは割合を応答とする多項ロジットになり、その推定値と標準誤差が
  `nnet::multinom`（`Saturated`。差は 1.3e-7 で、その最適化の許容誤差）と、受検者ごとに切片を入れた Poisson の
  `glm`（`Independent`・`LogLinear(2)`。差は 1e-9）と一致する（[`tests/test_covariates.py`](../tests/test_covariates.py)）。
  [`benchmarks/compare_covariates_polca.py`](../benchmarks/compare_covariates_polca.py) は、別の実装がある唯一の場合でモデル全体を比べる: すべての属性を求める
  G-DINA（identity リンク）の項目は制約のない潜在クラスモデルになり、`Saturated` と共変量を組み合わせたものが、
  flexpydcm の推定値から始めた R poLCA 1.6.0.2 の `poLCA(cbind(...) ~ x1 + x2, nclass = 4)` と一致する（対数尤度の
  差は 1e-8 未満、項目確率 2.3e-7、係数 6.9e-7、`se="opg"` の標準誤差は相対 1.3e-7）。制約のある項目（DINA など）や
  対数線形の形をモデル全体として別の実装と比べてはおらず、帰着で確かめる: 定数だけを共変量にすると共変量のないモデル（対数尤度、項目パラメタと
  その標準誤差）に、群の指示変数を共変量にすると `with_groups` の 2 群のモデル（`Saturated` と `Independent`。
  対数尤度、事後確率、群ごとのクラスの割合。`Independent` では係数と、多母集団の共分散からデルタ法で求めた
  その標準誤差）に一致する。推定値で周辺尤度のスコアが 0 になり、シミュレーションのロジスティック回帰が回復する
- [`benchmarks/compare_covariates.py`](../benchmarks/compare_covariates.py) は高次モデルの潜在回帰（共変量つきの `HigherOrder`。傾きは free と fixed）の
  構造の M ステップも、同じ目的関数を R の `optim`（BFGS）と `optimHess` で解いたものと比べる。能力についての積分は
  R 側で 801 点の台形公式で別に計算する（flexpydcm は 41 点）。推定値は 5e-8、標準誤差は 7e-7 まで一致する。
  共変量つきの高次モデル全体は別の実装と比べておらず、帰着（定数だけなら `HigherOrder` に一致し、能力の平均を
  ずらすことは切片をずらすことに等しい。群の指示変数の帰着にあたる）、推定値でスコアが 0 になること、
  シミュレーションの潜在回帰の回復で確かめる

### 多母集団・混合・マルチレベル

- [`benchmarks/compare_multigroup.py`](../benchmarks/compare_multigroup.py): 2 群の DINA・G-DINA で、全項目共通・2 項目群別・全項目群別の推定が
  R の CDM `gdina(group =, invariance =)`（全項目共通は GDINA `GDINA(group =)` とも）と対数尤度・パラメタ数・
  項目確率・群ごとのクラス割合で一致する（[`tests/test_multigroup.py`](../tests/test_multigroup.py)）
- [`benchmarks/compare_mixture.py`](../benchmarks/compare_mixture.py): 2 成分の混合を、成分を 1 つ多い属性とみなした DCM として R CDM の `gdina` と比較
  （飽和した分布。成分ごとの G-DINA 項目はその属性も求める。成分ごとの DINA 項目は `Mj` で計画 `1, Z, eta, eta*Z` を与え、
  `method = "ML"`）。flexpydcm の推定値から始めた CDM はそこにとどまる。対数尤度は 1e-11、クラスと成分の割合は 1e-10、
  項目の確率は 2e-5（EM が平らな方向で早めに止まるため）まで一致し、パラメタ数も同じ。CDM の既定の初期値からは、DINA の
  混合では同じ最大値に達し、G-DINA の混合では 4.9 低い最大値に止まる。すべての項目を成分ごとにした G-DINA の混合は、
  flexpydcm で属性を 1 つ増やした当てはめとも一致する（[`tests/test_mixture.py`](../tests/test_mixture.py)）。ほかの構造モデルの混合は、M ステップの
  停留性とシミュレーションで確かめただけ
- [`benchmarks/compare_multilevel.py`](../benchmarks/compare_multilevel.py): マルチレベルモデルを R glca 1.4.2 のノンパラメトリックなマルチレベル潜在クラスモデル
  （`glca(..., group =, nclass =, ncluster =)`, Vermunt, 2003）と比較。すべての項目が K 個の属性をすべて求める G-DINA は、
  2^K クラスの制約のない潜在クラスモデルなので、ラベルを除いて同じモデルになる。属性 1 個・クラスタクラス 2 個と、属性 2 個・
  クラスタクラス 3 個（クラスタの大きさは不揃い）。glca の既定の初期値からも flexpydcm の推定値からも、対数尤度、BIC、
  クラスタクラスの割合、クラスの割合、項目の確率が 1e-10 まで一致し、パラメタ数も同じ。glca で当てはめられない制約つきの項目や
  クラスタクラス内の `HigherOrder` は、[`tests/test_multilevel.py`](../tests/test_multilevel.py) で、総当たりの対数尤度、EM の推定値の停留性、1 クラスタ
  1 人での単一レベルの当てはめとの一致、シミュレーションで確かめた。SE は比較していない

### 多値属性

- [`benchmarks/compare_polytomous.py`](../benchmarks/compare_polytomous.py): 多値属性をシミュレーションデータで照合。pG-DINA（G-DINA と DINA。3 水準の 2 属性と、
  水準数 3・2・4 の 3 属性で欠測 5%）を R の GDINA `GDINA` と比較し、対数尤度は 5e-11、項目の確率は 7e-9、クラスの割合は
  2e-9、水準ごとの事後確率は 2e-8 まで一致。GDM（3 水準の 2 属性と 3 属性。GDM から生成）は R の CDM
  `gdm(irtmodel = "2PL", skillspace = "full")` と比較。尤度には局所最大が複数あり、CDM の EM（初期値を指定できない）は
  flexpydcm の最大値より 5.6 と 0.4 低い点で止まる。flexpydcm の推定値では勾配が 1e-6 未満で、CDM の推定値での
  flexpydcm の対数尤度は CDM のものと 3e-11 まで一致し、傾きを flexpydcm の推定値に固定した CDM は対数尤度・切片・クラスの
  割合を 3e-7 まで再現する（[`tests/test_polytomous.py`](../tests/test_polytomous.py)）。pG-DINA から生成したデータでは、既定の初期値だと CDM より
  11 低い点で止まるが、20 個の初期値（`EM(n_starts=20)`）では CDM より 6.4 高い最大値（CDM の推定値から始めた EM も
  到達する点）に達する。50 個の初期値（`--multi-start`）では、2 属性のケースは既定の初期値と同じ最大値のままで、3 属性の
  ケースは 0.10 高い最大値に達する（ほぼ空のクラスを持つ最大値が 0.2 の範囲に複数ある）。2 値属性の GDM は LLM を再現する
- [`tests/test_spcdm.py`](../tests/test_spcdm.py): R にない sp-CDM を、参照実装なしで確かめる（論文の例のデータは公開されていない）。2 値属性では
  G-DINA モデルを再現する（対数尤度は 1e-8、推定値と標準誤差は 1e-6）。シミュレーションデータ（3 水準の 2 属性、18 項目、
  3000 人）で、3 つのリンクと、ダミー属性 `1{A >= m}` に線形の階層を課した G-DINA モデル（属性の階層の
  コードを通る同じモデル）が同じパラメタ数で同じ最大値に 1e-6 で達する。報告したパラメタから論文の式 (1) で全クラスに
  ついて計算し直した対数尤度は 1e-6 で一致し、推定値での勾配は 1e-4 未満で、特殊型の pG-DINA はそれを下回る。20000 人では
  項目の確率が 0.05、クラスの割合が 0.02 の範囲で真値に戻る
- [`tests/test_fam.py`](../tests/test_fam.py): R にない sp-CDM の主効果の特殊型（`FAM`）を、参照実装なしで確かめる。2 値属性ではどの変種も
  ACDM・LLM・RRUM を再現する（対数尤度は 1e-8）。シミュレーションデータ（3 水準の 2 属性、18 項目、3000 人。各変種から生成）
  で、identity と logit の変種は、使うダミー属性 `1{A >= m}` に線形の階層を課した加法モデルの最大値に、同じパラメタ数で
  1e-6 で達する。対数尤度は pA-CDM（多値属性の ACDM）<= max- / min-fA-M <= fA-M <= sp-CDM の順になり、報告したパラメタから
  全クラスについて計算し直した対数尤度は 1e-6 で一致する。推定値が確率の境界にあるときは、ダミーの経路のほうが低く
  止まることがある（禁止されたダミーのパターンの確率も境界の内側に保つため）。min-fA-M のパラメタ数は `sum(M - q) + 1`
  で、論文の数より属性ごとに 1 少ない。読み方は `FAM` の docstring に書いた
- [`tests/test_gdm_pa.py`](../tests/test_gdm_pa.py): GDM-PA（`GDM(required_level="maximum")`）を、参照実装なしで確かめる（R の CDM の `gdm` は水準に
  Q 行列の要素を掛けるだけで、上限を切らない）。求める水準がすべて最高水準なら GDM を再現し（対数尤度は 1e-8）、すべて 1 なら
  指示変数 `1{A >= 1}` の LLM と logit リンクの max-fA-M を再現する（1e-6）。シミュレーションデータ（4 水準の 2 属性、18 項目、
  4000 人）で、logit リンクの max-fA-M を下回り、報告したパラメタから全クラスについて計算し直した対数尤度は 1e-6 で一致し、
  推定値での勾配は 1e-4 未満

### 多肢選択のモデル

- [`benchmarks/compare_mcdina.py`](../benchmarks/compare_mcdina.py): MC-DINA を R の CDM `mcdina`（属性の分布は飽和）と比較。CDM 同梱の
  `data.cdm01`、その 5% を欠測にしたもの、q ベクトルが同じ選択肢を含むシミュレーションで、対数尤度は 8e-8、
  選択肢の確率は 4e-10、クラスの割合は 2e-10、習得確率は 6e-9 で一致する。属性に対応づけない選択肢がない項目を
  含むと、CDM の EM は flexpydcm より 2300 低い極大で止まる。グループの分け方は同じで、CDM の推定値での flexpydcm の
  尤度は CDM の値と 5e-11 で一致する（[`tests/test_mcdina.py`](../tests/test_mcdina.py)）。デルタ法の標準誤差は、選択肢が 2 つの項目が DINA の
  推定と標準誤差を再現することで確かめる
- [`tests/test_mc_rdina.py`](../tests/test_mc_rdina.py): MC-rDINA モデルの VB。このモデルを推定するほかのパッケージはないので、参照実装なしで
  確かめる: 各反復と ELBO が、モデルの定義から潜在クラスごとに直接書いた NumPy の実装と一致する（1e-9。効果が自由な
  項目だけのときと "equal" の項目を混ぜたとき、欠測あり・別の事前分布でも）。ELBO は減らず、収束点で変分パラメタに
  ついての勾配が消える（自動微分で 1e-6 未満）。効果が自由で事前分布が弱い（sd 30）とき、選択肢の確率とクラスの
  割合は MC-DINA の EM の推定値と 0.0065 以内で一致する（シミュレーション、6000 人、10 項目）。正答が先の順序と
  提示順の順序の選択肢の確率は 0.002 以内で一致する。"equal" では錯乱肢どうしの確率の比がクラスによらず（1e-12）、
  属性を持つ人の選択肢の確率は、推定した `d` と、属性を持たない人から求めた切片による DeCarlo の効用の softmax に
  一致する（1e-10）。シミュレーションのパラメタが回復し（20000 人、相関 0.99 超）、属性パターンは真のパラメタと
  ほぼ同じ精度で分類される
- [`tests/test_mc_sdt.py`](../tests/test_mc_sdt.py): MC-SDT モデルの VB。両方の方法の収束した推定値が、著者の Julia の実装
  （`StickBreakingVB` と `CollapsedStickBreakingVB`、厳密な更新。シミュレーション、400 人、選択肢 3〜5 の 10 項目）と
  一致する: 平均場では `d` が 2e-4 以内、ELBO が 4e-8 以内（Julia は ELBO の相対変化で止まる）、collapsed では
  `b`・`d`・`lambda` が 1e-6 以内（参照値は [`benchmarks/compare_mc_sdt_julia.py`](../benchmarks/compare_mc_sdt_julia.py) が書き出すので、テストに Julia は
  要らない）。各更新と ELBO が、受検者と項目ごとに直接書いた NumPy の実装と一致する（1e-9。欠測あり・別の事前分布
  でも）。平均場の ELBO は減らず、収束点で勾配が消える。collapsed の収束点は更新式を満たす（1e-10）。選択肢の確率は、
  推定した `d` による DeCarlo の softmax に一致する（1e-10）。シミュレーションの `d` と `lambda` は変分近似の偏りの
  範囲で回復する（相関 0.6 超と 0.75 超。collapsed は平均場より偏りが小さい）

### 縦断モデル

- [`benchmarks/compare_longitudinal.py`](../benchmarks/compare_longitudinal.py): 2 時点を、R の TDCM の `tdcm()` と同じ呼び方をした R の CDM `gdina`（遷移 DCM）と、
  収束基準を厳しくして比較。測定不変性なし（シミュレーション）では、対数尤度は 3e-6、項目の確率は 1.2e-5、同時クラスの
  割合は 9e-7、習得確率は 4e-5 で一致する（CDM が少し早く止まる）。TDCM 同梱の `data.tdcm01` では、CDM は
  flexpydcm より 0.88 低い極大で止まる（尤度は同じで、CDM の推定値は EM の不動点）。測定不変性ありでは、CDM の
  `delta.designmatrix` による推定は最大値の手前で止まり、報告する対数尤度が推定値と合わない。そこでは flexpydcm の
  極大のほうが高く、勾配が 0 になることを確かめる。3 時点は、パターンの全経路の尤度と推定値での勾配で確かめる。
  測定不変性なしの 2 時点は、2K 属性の G-DINA を標準誤差まで再現し、単調な項目では 2K 属性の単調な G-DINA を
  再現する（[`tests/test_longitudinal.py`](../tests/test_longitudinal.py)）
- [`benchmarks/compare_transitions.py`](../benchmarks/compare_transitions.py): 遷移の制約。忘却なし（2 時点、時点ごとの G-DINA。A1 のみと両方の属性）は、
  忘れたパターンを除いた TDCM のスキル空間（`tdcm(..., forget.att =)` と同じ作り方）で R の CDM `gdina` と比較。
  flexpydcm の推定値から始めた CDM はそこにとどまり、対数尤度は 2e-11、同時クラスの割合は 2e-11、項目の確率は 2e-5
  （EM が平らな方向で早めに止まるため）で一致し、パラメタ数も同じ。CDM 自身の初期値からは 6e-6 手前で止まる。
  独立な遷移と共通の遷移（3 時点、DINA。忘却のあり・なしの 5 通り）は、R で書き下した尤度（前向きアルゴリズム）を
  `optim` で flexpydcm の推定値と固定の初期値から最大化したものと比較。対数尤度は 1e-10、項目・最初の時点・遷移・
  習得・忘却の確率は 6e-8、その SE（`optimHess` からデルタ法）は 2e-8 で一致する。属性が 1 個なら独立な遷移は
  制約なしの当てはめを、2 時点なら共通の遷移は制約なしの当てはめを再現する（[`tests/test_transitions.py`](../tests/test_transitions.py)）

### 変分ベイズ

- [`benchmarks/compare_variationaldcm.py`](../benchmarks/compare_variationaldcm.py): R の variationalDCM と変分ベイズを比較。
  `--write-reference` で保存した参照値を [`tests/test_variationaldcm.py`](../tests/test_variationaldcm.py) が使う（テストに R は不要）
- [`benchmarks/compare_vb_mcdina.py`](../benchmarks/compare_vb_mcdina.py): MC-DINA の VB を R の variationalDCM `mc_dina` と比較（シミュレーション、
  500 人、選択肢が 2〜4 個の 12 項目）。variationalDCM は毎反復で事前分布を推定し直し、開始値が乱数で、報告する
  下限は事前分布の 2 つの項の符号が逆なので、収束した解どうしは比べられない。1 反復ずつなら厳密に比べられる:
  variationalDCM の 2 反復後と 40 反復後の状態から flexpydcm の更新を 1 回行うと、次の反復の期待度数に一致し
  （6e-13）、flexpydcm の下限は符号を直した variationalDCM の値に一致する（6e-12）
  （[`tests/test_variationaldcm_mcdina.py`](../tests/test_variationaldcm_mcdina.py)）。項目は両者のグループ分けが一致するものに限っている: variationalDCM は
  どの q ベクトルとも一致しないパターンをすべて「対応づけなし」の選択肢のグループに入れ、対応づけなしの選択肢が
  ない項目や q ベクトルが同じ選択肢を、グループごとの 1 つの多項分布としては扱わない。R を使わない確認として
  [`tests/test_vb_mcdina.py`](../tests/test_vb_mcdina.py) で、各反復と ELBO が、選択肢の確率に Dirichlet の事後分布を置いて直接書いた
  NumPy の実装と一致すること（1e-8。欠測あり・別の事前分布でも）、選択肢が 2 つの項目だけなら DINA の VB と
  一致すること、ELBO が単調に増えること、シミュレーションで選択肢の確率が回復することを確かめている
- [`benchmarks/compare_vb_hmdcm.py`](../benchmarks/compare_vb_hmdcm.py): 縦断モデルの VB を R の variationalDCM `hm_dcm` と比較（シミュレーション、
  400 人、時点ごとに 8 項目、項目パラメタは時点ごと。variationalDCM の既定の事前分布を flexpydcm のカーネルに渡す）。
  variationalDCM は遷移行列が全時点で共通なので、同じモデルになるのは 2 時点のときだけ。2 時点（飽和モデルと
  DINA）: variationalDCM の解で、flexpydcm の前向き・後ろ向きがそのクラスの帰属（6e-15）と遷移の期待度数
  （2e-13）を再現し、下限は variationalDCM の報告値に一致し（5e-12）、flexpydcm の更新 1 回でパラメタは
  高々 1e-5 しか動かない（variationalDCM の収束の精度）。flexpydcm も同じ下限に達する。3 時点: その解での
  クラスの帰属・遷移の期待度数・下限が同じ精度で一致する。遷移のパラメタの更新はモデルの違いにより異なる
  （flexpydcm の遷移の期待度数を時点の組について足すと variationalDCM の値になる）。参照値は
  [`tests/test_variationaldcm_hmdcm.py`](../tests/test_variationaldcm_hmdcm.py) が使う。測定不変性と時点の欠測には R の参照がない。R を使わない確認として
  [`tests/test_vb_longitudinal.py`](../tests/test_vb_longitudinal.py) で、各反復と ELBO が、確率スケールの前向き・後ろ向きの漸化式で直接書いた
  NumPy の実装と一致すること（1e-8。3 時点・欠測あり、測定不変性あり / なし）、小さい問題で全経路を列挙した
  厳密な対数周辺尤度を ELBO が超えないこと、ELBO が単調に増えること、第 2 時点が未観測で遷移の事前分布を
  強くすると横断の VB に近づくこと、シミュレーションでパラメタが回復することを確かめている

### モデル・項目・個人の適合度

- [`benchmarks/compare_m2.py`](../benchmarks/compare_m2.py): R の GDINA `modelfit()` と M2・RMSEA2・SRMSR を比較。
  DINA・DINO・LLM・RRUM（欠測ありを含む）では GDINA の推定値で評価した値が一致する（[`tests/test_m2.py`](../tests/test_m2.py)）。
  周辺確率がモデルを局所的に同定しない場合（飽和分布での ACDM、3 属性すべてを要する G-DINA 項目など）は、
  flexpydcm は df をヤコビアンのランクから数え、GDINA はパラメタ数から数えるので M2 の値が異なる。
  構造モデルつきでは GDINA が事後確率の平均を周辺確率の計算に使うため、これも値が異なる
- [`benchmarks/compare_sequential_m2.py`](../benchmarks/compare_sequential_m2.py): `sim21seqDINA` で sequential の DINA・G-DINA・A-CDM（DINA と G-DINA は
  5% 欠測も）の `m2()` を R の GDINA `modelfit()` と比較。SRMSR は相対 1e-8 で一致する。GDINA の M2 と RMSEA2 とは
  一致しない: 得点の平均と積の平均では、複数の段階をもつ項目ごとに同定されない方向が残り、ヤコビアンのランク
  （GDINA と flexpydcm で同じ）はパラメタ数より 16 小さいが、GDINA は df = s - q のまま直交補空間の一部だけを使う
  （例: G-DINA で GDINA は M2 = 89.21、df = 86、flexpydcm は 96.66、df = 102）。そこで M2 は、`modelfit()` が
  内部で作る行列（ヤコビアン、周辺の共分散、残差）から R で直交補空間全体を使って計算した二次形式と比べ、
  相対 1.5e-11 で一致する（[`tests/test_sequential_m2.py`](../tests/test_sequential_m2.py)）
- [`benchmarks/compare_item_fit.py`](../benchmarks/compare_item_fit.py): R の GDINA `itemfit()` と項目適合度を比較。GDINA は期待値を応答の
  シミュレーションで近似し、flexpydcm は厳密に計算するので、期待値と z はシミュレーション誤差の範囲で一致し、
  観測値と多重比較の補正は一致する（[`tests/test_item_fit.py`](../tests/test_item_fit.py)）。欠測があるとき、flexpydcm は標準誤差に
  回答者数を使い、GDINA は全体の人数を使う
- [`benchmarks/compare_person_fit.py`](../benchmarks/compare_person_fit.py): appropriateness の検定を、flexpydcm の推定値を渡した R の CDM
  `personfit.appropriateness()` と比較（ECPE の G-DINA、その欠測あり、分数の引き算の DINA）。受検者の対数尤度は
  5e-12 で一致し、両者が同じ最大値に達した受検者では rho が 2e-6、統計量が 1e-4 で一致する（CDM は有限差分）。
  1.5〜6.5% の受検者では、受検者の尤度に複数の極大があり CDM はより低い停留点で止まる。flexpydcm は先に格子を
  探索し、CDM を下回らない（[`tests/test_person_fit.py`](../tests/test_person_fit.py)）

### 分類精度

- [`benchmarks/compare_classification.py`](../benchmarks/compare_classification.py): R の CDM `cdm.est.class.accuracy()`（`Pa_est`・`Pc_est`、MAP と MLE、
  パターンと属性）および GDINA `CA()`（`tau`・`tau_k`・`tau_l`）と、各パッケージの推定値で評価した値が
  欠測ありも含めて一致する（[`tests/test_classification.py`](../tests/test_classification.py)）
- [`benchmarks/compare_sequential_classification.py`](../benchmarks/compare_sequential_classification.py): `sim21seqDINA` で sequential の DINA・G-DINA（と 5% を欠測に
  した G-DINA）の `classification_accuracy()` を R の GDINA `CA()` と比較。精度（`tau`・`tau_k`・`tau_l`）と
  分類行列は、GDINA の推定値のもとで 3e-10、flexpydcm 自身の推定で 4e-9 で一致する。一貫性は比較していない:
  GDINA の `gamma` は別の推定量で（事後分布からの 2 回の抽出が一致する確率。G-DINA で 0.59、flexpydcm は 0.52）、
  2 値の項目で `Pc_est` が一致する CDM には sequential モデルがない（[`tests/test_sequential_classification.py`](../tests/test_sequential_classification.py)）

### 項目ごとのモデルの検定と DIF

- [`benchmarks/compare_item_model_tests.py`](../benchmarks/compare_item_model_tests.py): 項目ごとの Wald 検定が R の GDINA
  `modelcomp(method = "Wald", Wald.args = list(SE.type = 3))` と GDINA の推定値で評価して一致し、
  尤度比検定が GDINA で縮約モデルを推定し直した逸脱度の差と一致する（[`tests/test_item_model_tests.py`](../tests/test_item_model_tests.py)）
- [`benchmarks/compare_sequential_item_model_tests.py`](../benchmarks/compare_sequential_item_model_tests.py): `sim21seqDINA` の sequential G-DINA で、段階ごとの
  縮約モデルの検定（2 つか 3 つの属性を要する 13 段階。5% を欠測にしたデータも）を R の GDINA `modelcomp()` と比較。
  Wald 統計量は `modelcomp(method = "Wald", Wald.args = list(SE.type = 3))` と、GDINA の推定値で評価して
  相対 1e-10、flexpydcm 自身の推定で 7e-9 で一致し、自由度と Holm の調整済み p 値も一致する。尤度比統計量は、
  GDINA で段階を推定し直した逸脱度の差と 1.5e-10 で一致する（[`tests/test_sequential_item_model_tests.py`](../tests/test_sequential_item_model_tests.py)）
- [`benchmarks/compare_dif.py`](../benchmarks/compare_dif.py): DIF の Wald 検定が R の GDINA `dif(SE.type = 3)` と一致し（GDINA と同じく群の間の
  共分散を除いた場合。flexpydcm の既定はそれを含めるので値が大きくなる）、尤度比検定が CDM で項目を群別にして
  推定し直した対数尤度の差と一致する（[`tests/test_dif.py`](../tests/test_dif.py)）
- [`benchmarks/compare_sequential_dif.py`](../benchmarks/compare_sequential_dif.py): `sim21seqDINA` を無作為に 2 群に分け（第 2 群で項目 14 の得点を下げる）、
  sequential の DINA・G-DINA で項目を 1 つずつ全段階まとめて群別にして R の GDINA と比較。尤度比は、第 2 群の
  項目を別の仮想項目にした `GDINA(group =, sequential = TRUE)` の対数尤度の差と 2e-10 で一致する。GDINA の
  `dif(sequential = TRUE, SE.type = 3)` は段階ごとに、群の間の共分散を除いて検定する。同じ条件で計算した
  flexpydcm の段階ごとの統計量は相対 2.4e-7 で一致する。`dif()` は項目ごとに全段階をまとめ、共分散全体を使って
  1 回検定する（GDINA の `dif()` はこの値を返さない）。この値は、GDINA の `dif()` が当てはめるモデルの推定値と
  共分散から R で同じ二次形式を計算した値と相対 2.5e-7 で一致する。尤度比検定は項目 14 を検出する（DINA では項目 16 も）
  （[`tests/test_sequential_dif.py`](../tests/test_sequential_dif.py)）

### Q 行列と属性数

- [`benchmarks/compare_q_validation.py`](../benchmarks/compare_q_validation.py): PVAF の表と提案する Q 行列が R の GDINA `Qval(method = "PVAF")` と、
  stepwise Wald の検定の p 値（第 1 ステップ）と提案する Q 行列が `Qval(method = "wald")` と一致する
  （[`tests/test_q_validation.py`](../tests/test_q_validation.py)）。誤指定した 3 項目がどちらの方法でも真の q ベクトルに戻る
- [`benchmarks/compare_q_hull.py`](../benchmarks/compare_q_hull.py): Hull 法を R の cdmTools 1.0.6 `valQ(iterative = "none")` と比較
  （データは `compare_q_validation.py` と同じ）。GDINA の推定値のもとで、McFadden の R2 は相対 7e-7、
  傾きの比は 6e-9 まで一致。PVAF では傾きの比が 3e-5 まで一致（cdmTools は GDINA が 8 桁に丸めた PVAF を使う）。
  凸包の頂点と提案する Q 行列は同じで、flexpydcm 自身の推定からも同じ Q 行列になる（[`tests/test_q_hull.py`](../tests/test_q_hull.py)）。
  DINA モデルの厳密な識別性の条件は、ランダムな Q 行列 251 個で `is.Qid(model = "DINA")` と一致し、
  generic な識別性は flexpydcm が判定できる 237 個で一致する。Gu & Xu (2021) のそのほかの場合は論文の例で
  確認している。ほかのモデルの `is.Qid()` は参照にしていない（十分条件の 2 つのブロックの対角成分を
  調べていないため）。cdmTools はインストールせず、CRAN のソースを読み込んで実行した（ベンチマークを参照）
- [`benchmarks/compare_sequential_q_validation.py`](../benchmarks/compare_sequential_q_validation.py): `sim21seqDINA` の sequential G-DINA の Q 行列検証を R の
  GDINA `Qval()` と比較（データを生成した Q 行列、その 5% を欠測にしたもの、3 つの段階を誤らせた Q 行列）。
  GDINA の推定値のもとで分散は相対 1.3e-7、PVAF は 3.1e-8、stepwise Wald の検定（第 1 ステップ）の p 値の対数は
  1e-8 で一致し、flexpydcm 自身の推定では PVAF が 2.5e-10 で一致する。提案する Q 行列はどのケースでも
  `Qval(method = "PVAF")`・`Qval(method = "wald")` と同じ。stepwise Wald は 3 ケースとも生成時の Q 行列を返す。
  PVAF（閾値 0.95）は GDINA と同じく 40 段階のうち 7〜9 段階で生成時の Q 行列と異なる
  （[`tests/test_sequential_q_validation.py`](../tests/test_sequential_q_validation.py)）
- Q 行列の推定（`StochasticVB`）: 数値照合はしていない。著者のコードは Julia で、手法が乱数を使うため。
  代わりに [`tests/test_q_estimation.py`](../tests/test_q_estimation.py) で、全員をバッチにしたときの ELBO が `fit(..., method=VB())` と
  一致すること、同じシードで同じ結果になること、真の Q 行列から始めるとそれが保たれること、Oka & Okada (2023)
  の小規模条件（DINA、3 属性、20 項目、1000 人、guessing = slip = 0.2）のシミュレーションで Q 行列が
  回復すること（属性を並べ替えたうえで要素の 93% 以上。論文と同水準）を確認している
- Q 行列の推定（`PenalizedEM`）: 実装している R パッケージがなく、数値照合はしていない。
  [`tests/test_q_penalized.py`](../tests/test_q_penalized.py) でカーネルを別の計算と比べている: 罰則なしで真の q ベクトルの外の係数を 0 に
  固定すると、対数尤度が G-DINA モデルの `fit()` と一致する（1e-6）。1 項目の M ステップが汎用の最適化
  （scipy の L-BFGS-B）の解と一致する。収束点で罰則付き尤度の停留条件が成り立つ（lasso・SCAD・truncated
  lasso）。Chen et al. (2015) のシミュレーション条件（DINA、18 項目、3 属性、guessing = slip = 0.2）の
  2000 人のデータで、SCAD と truncated lasso は真の Q 行列を返し、lasso は要素の 95% 以上を回復する。
  罰則の重みの選び方（推定し直したうえでの BIC）は flexpydcm 独自で、論文に式はない
- [`benchmarks/compare_q_factor.py`](../benchmarks/compare_q_factor.py): 因子負荷量による Q 行列の推定を、シミュレーションデータ（DINA、3 属性、
  20 項目、2000 人）で R の cdmTools 1.0.6 `estQ()`・psych `fa(fm = "uls", rotate = "oblimin")`・sirt
  `tetrachoric2()` と比較。四分相関は 3e-5（sirt は反復を早く止める）、回転後の負荷量・共通性・因子間相関は
  2・3・4 因子で 4e-5 で一致し、項目平均・因子平均のどちらの基準でも Q 行列が一致する。参照値は
  [`tests/test_q_factor.py`](../tests/test_q_factor.py) が使う。cdmTools の Q 行列のブートストラップと `criterion = "loaddiff"` は
  実装していない
- 属性数: `parallel_analysis()` のデータの固有値は R の `eigen(cor(X))` と一致する。並べ替えデータの固有値と
  属性数の提案は cdmTools の `paK()` と照合していない（乱数が異なる）。`compare_n_attributes()` は cdmTools の
  `modelcompK()`（Hull 法で Q 行列を検証する）と照合していない。情報量規準は同じ Q 行列の `fit()` の値である。
  上のシミュレーションデータ（DINA、3 属性）では、既定の G-DINA で当てはめると検証方法によらず 4 属性を
  提案する: 2 つの属性を両方とも要する項目は、属性を 1 つ増やしても少ないパラメータでほぼ同じに表せるため
  である。`item_model=DINA()` と PVAF または stepwise Wald の検証では 3 属性を提案する。提案は慎重に扱うこと

### ノンパラメトリックな方法

- [`benchmarks/compare_nonparametric.py`](../benchmarks/compare_nonparametric.py): `classify()` を R の NPCDTools 1.3.0 `NPC()`・`GNPC()` と、ECPE・分数の
  引き算データと A-CDM から生成したデータ（4 属性、24 項目、400 人）で比較。NPC（AND ゲートのハミング距離と
  重み付きハミング距離、OR ゲートのハミング距離、罰則付きの距離）では、距離は 6e-13 で一致し、同順位のパターンの数も、
  同順位のない受検者のクラスも同じ。NPCDTools は同順位を乱数で選ぶので、GNPC は反復ごとに比べる: NPCDTools の
  前の反復のクラスから計算した flexpydcm の理想反応は 5e-16 で一致し、同順位のない受検者のクラスも同じ
  （6 つの実行の全反復。開始の分類は 2 通り）。NPCDTools がどのシードでも同じ結果を返し、同順位が起きないケース
  （ECPE の NPC からの開始、シミュレーションデータの比例重みからの開始）では、最終的なクラス・理想反応・反復回数が
  一致する。それ以外では結果が同順位の選び方に依存する: GNPC は不動点で止まり、選び方が違えば別の不動点に着く
  （分数の引き算データで NPC から始めると、距離の総和は flexpydcm が 722.4、NPCDTools が 751.2）。flexpydcm は
  現在のクラスが同順位に含まれる受検者のクラスを変えない。NPCDTools は選び直すため、分数の引き算データで比例重み
  から始めると `max.iter` まで循環するが、flexpydcm は同じ距離の総和で 5 回で収束する（[`tests/test_nonparametric.py`](../tests/test_nonparametric.py)）。
  欠測と、受検者のいない潜在グループの値は NPCDTools に参照がなく（欠測を受け付けない）、直接の計算と比べている
- [`benchmarks/simulate_nonparametric.py`](../benchmarks/simulate_nonparametric.py): 属性パターン全体を正しく推定した受検者の割合（PAR）の 50 回の平均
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

- [`benchmarks/compare_mcnpc_qr.py`](../benchmarks/compare_mcnpc_qr.py): `MCNPC` と `refine_q_matrix()` を NPCDTools 1.3.0 の `MCNPC()`・`QR()` と比較。
  MC-NPC は NPCDTools で生成した反応と選択肢ごとの Q 行列（3 属性・4 選択肢と 4 属性・5 選択肢、各 300 人。正答肢に
  入れ子でない錯乱肢を含む）で、距離が 1e-14 以内で一致し、同順位と同順位のない受検者のクラスも同じ（同順位は丸め誤差を
  許して数える。NPCDTools は小数の重みの和を完全一致で比べる）。QR は、誤りを 4 か所入れた DINA データ（3 属性、20 項目、
  500 人）と ECPE で 1 ステップずつ追跡し、各ステップの NPCDTools の Q 行列とクラスから計算した項目の残差平方和と全候補
  q ベクトルの残差平方和が完全に一致し、更新も同じ。シミュレーションデータでは NPCDTools がどのシードでも同じ最終の
  Q 行列を返し、flexpydcm も同じ（真の Q 行列）。NPCDTools の `QR()` は `gate` を使わず（常に AND）、1 巡で残差平方和の
  合計が変わらないときに止まるが、同順位の乱数でこれが妨げられることがある。flexpydcm は `NPC` の設定のゲートを使い、
  どの q ベクトルも変えなかった巡で止まる（[`tests/test_mcnpc_qr.py`](../tests/test_mcnpc_qr.py)）。MC-NPC の選択肢の順序と重みは NPCDTools に
  従っており、論文本体とは照合できていない
- [`benchmarks/simulate_q_refinement.py`](../benchmarks/simulate_q_refinement.py): 60 要素のうち 4 か所をランダムに反転した Q 行列の回復（DINA データ、3 属性、
  20 項目、50 回）。N = 100 では反転した要素の 99.5% を修正し、その他の 99.96% を保ち、96% の回で真の Q 行列に戻った。
  N = 500 ではすべての回で戻った

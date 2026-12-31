# flexpydcm

[English](https://github.com/takuizum/flexpydcm/blob/main/README.md) | 日本語

[![PyPI](https://img.shields.io/pypi/v/flexpydcm)](https://pypi.org/project/flexpydcm/)
[![Python](https://img.shields.io/pypi/pyversions/flexpydcm)](https://pypi.org/project/flexpydcm/)
[![CI](https://github.com/takuizum/flexpydcm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/takuizum/flexpydcm/actions/workflows/ci.yml)
[![Docs](https://github.com/takuizum/flexpydcm/actions/workflows/docs.yml/badge.svg?branch=main)](https://takuizum.github.io/flexpydcm/ja/)
[![License](https://img.shields.io/pypi/l/flexpydcm)](https://github.com/takuizum/flexpydcm/blob/main/LICENSE)

Python + JAX による診断分類モデル（DCM / 認知診断モデル, CDM）のライブラリ。G-DINA 族の項目モデルを
周辺最尤法（EM）または変分ベイズで推定し、属性の習得状態の推定、適合度、モデル比較、Q 行列の検証と推定、DIF、
テストのリンキングまで扱う。

- **数値で検証**: R にある機能は R の GDINA・CDM・variationalDCM などと数値で照合している。R に参照実装がない機能は
  論文の式から実装し、何で確かめたかを[精度と検証](https://takuizum.github.io/flexpydcm/ja/accuracy/)に書いている。
- **自動微分による標準誤差**: 情報行列・スコアは JAX の自動微分で厳密に求める。推定は JAX でコンパイルされ、
  GPU でも動く。
- **DataFrame で入出力**: 応答と Q 行列は pandas の DataFrame で渡し、推定値も DataFrame で返る。

> 開発中（0.x）。1.0.0 までは公開 API が変わりうる。

**ドキュメント: <https://takuizum.github.io/flexpydcm/ja/>**

## インストール

Python 3.12 以上。

```bash
pip install flexpydcm  # または: uv add flexpydcm
```

追加の依存: `pip install "flexpydcm[plot]"` は[図](https://takuizum.github.io/flexpydcm/ja/guide/#17-図)のための matplotlib、`flexpydcm[polars]` は
polars の入力、`flexpydcm[arviz]` はギブスサンプリングの標本の ArviZ への変換に使う。

GPU で使う場合は、先に CUDA 版の `jax` を入れる（[JAX のインストールガイド](https://docs.jax.dev/en/latest/installation.html)）。

## 基本的な使い方

データは 1 行 1 受検者・1 列 1 項目の DataFrame（0/1、欠測は NaN）と、行 = 項目・列 = 属性の Q 行列
（0/1）。以下は同梱の ECPE データを使うので、そのまま動く。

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
  iterations: 169  converged: True
  log-likelihood: -42738.5606  parameters: 81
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
3   E1  morphosyntactic:cohesive     0.485  0.336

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
置き換える。多母集団・多値反応・縦断データなどは[ユーザーガイド](https://takuizum.github.io/flexpydcm/ja/guide/)、
適合度やモデル比較まで行う実データの例は[分析例](https://takuizum.github.io/flexpydcm/ja/examples/)を参照。

## できること

| 分野 | できること | ガイド |
|---|---|---|
| **項目モデル** | G-DINA、対数線形 CDM、DINA、DINO、ACDM、LLM、RRUM、独自の項目モデル。1 つのテストに混ぜてよい。単調な項目、パラメタの固定・等値 | [項目モデル](https://takuizum.github.io/flexpydcm/ja/guide/#2-モデルの指定) |
| **反応の種類** | 2 値、多値（sequential モデル）、多肢選択（MC-DINA, MC-rDINA, MC-SDT）、縦断データ（隠れマルコフ DCM）。欠測、標本ウェイト | [多値反応](https://takuizum.github.io/flexpydcm/ja/guide/#11-多値反応)、[多肢選択](https://takuizum.github.io/flexpydcm/ja/guide/#12-多肢選択の反応)、[縦断データ](https://takuizum.github.io/flexpydcm/ja/guide/#13-縦断データ)、[標本ウェイト](https://takuizum.github.io/flexpydcm/ja/guide/#標本ウェイト) |
| **多値属性** | pG-DINA, sp-CDM, fA-M, GDM | [多値属性](https://takuizum.github.io/flexpydcm/ja/guide/#14-多値属性) |
| **属性の分布** | 飽和、独立、対数線形、高次、四分相関、ベイジアンネットワーク。属性階層、共変量 | [属性の分布](https://takuizum.github.io/flexpydcm/ja/guide/#8-属性の分布) |
| **母集団** | 多母集団、混合モデル、マルチレベルモデル | [母集団](https://takuizum.github.io/flexpydcm/ja/guide/#10-多母集団混合マルチレベル) |
| **推定** | EM による周辺最尤法（標準誤差、多重初期値、事後モード）、変分ベイズ。実験的な機能: ギブスサンプリング | [EM](https://takuizum.github.io/flexpydcm/ja/guide/#3-推定)、[変分ベイズ](https://takuizum.github.io/flexpydcm/ja/guide/#5-変分ベイズ)、[ギブスサンプリング](https://takuizum.github.io/flexpydcm/ja/guide/#18-ギブスサンプリングexperimental) |
| **スコアリングと分類** | EAP、MAP、MLE、plausible values。分類の精度と一貫性、属性の信頼性。ノンパラメトリックな分類（NPC, GNPC, MC-NPC） | [スコアリング](https://takuizum.github.io/flexpydcm/ja/guide/#4-結果の読み方)、[分類精度](https://takuizum.github.io/flexpydcm/ja/guide/#6-適合度と分類精度)、[ノンパラメトリック](https://takuizum.github.io/flexpydcm/ja/guide/#15-ノンパラメトリックな分類) |
| **適合度と検定** | M2・RMSEA2・SRMSR、項目適合度、個人適合度。モデル比較（テスト全体、項目ごと）。Wald 検定、スコア検定、プロファイル尤度の信頼区間、ブートストラップ | [適合度](https://takuizum.github.io/flexpydcm/ja/guide/#6-適合度と分類精度)、[モデル比較](https://takuizum.github.io/flexpydcm/ja/guide/#7-モデルの比較)、[ブートストラップ](https://takuizum.github.io/flexpydcm/ja/guide/#ブートストラップ) |
| **DIF** | Wald 検定と尤度比検定、アンカーの純化、効果量 | [DIF](https://takuizum.github.io/flexpydcm/ja/guide/#多母集団と-dif) |
| **リンキングと等化** | 共通項目（項目バンクの値に固定、変化の検査）、高次モデルの能力のリンキング、合計得点の等化 | [共通項目](https://takuizum.github.io/flexpydcm/ja/guide/#共通項目のある複数フォーム)、[能力](https://takuizum.github.io/flexpydcm/ja/guide/#高次モデルの能力のリンキング)、[等化](https://takuizum.github.io/flexpydcm/ja/guide/#合計得点の等化) |
| **Q 行列** | 検証（PVAF、stepwise Wald、Hull 法）、精緻化、識別性、反応データからの推定、属性数 | [Q 行列](https://takuizum.github.io/flexpydcm/ja/guide/#9-q-行列) |
| **そのほか** | 古典的な項目分析、データの生成、結果の JSON 保存、図 | [項目分析](https://takuizum.github.io/flexpydcm/ja/guide/#推定の前の項目分析)、[保存](https://takuizum.github.io/flexpydcm/ja/guide/#保存と読み込み)、[図](https://takuizum.github.io/flexpydcm/ja/guide/#17-図) |

機能によっては、まだ組み合わせられないものがある。機能ごとの制限と、モデルごとに使える推定法は[機能一覧](https://takuizum.github.io/flexpydcm/ja/features/)に
まとめている。R から移る人には、対応する関数を示す[R の GDINA・CDM を使っている人へ](https://takuizum.github.io/flexpydcm/ja/r_users/)がある。

## ドキュメント

- [ユーザーガイド](https://takuizum.github.io/flexpydcm/ja/guide/): モデルの指定、推定、結果の読み方と、機能ごとの使い方
- [チュートリアルとケーススタディ](https://github.com/takuizum/flexpydcm-tutorials/blob/main/README.ja.md): 分析の目的ごとに
  結果を 1 つずつ説明するノートブック。Google Colab ですぐに動かせる
- [分析例](https://takuizum.github.io/flexpydcm/ja/examples/): 同梱の実データを使った分析
- [機能一覧](https://takuizum.github.io/flexpydcm/ja/features/): できることと制限
- [API リファレンス](https://takuizum.github.io/flexpydcm/ja/reference/): 公開クラス・関数と引数
- [精度と検証](https://takuizum.github.io/flexpydcm/ja/accuracy/): R との数値照合と、参照実装がない機能の確かめ方
- [R の GDINA・CDM を使っている人へ](https://takuizum.github.io/flexpydcm/ja/r_users/): R の関数・引数と flexpydcm の対応

## フィードバック

不具合の報告や質問は [GitHub Issues](https://github.com/takuizum/flexpydcm/issues) へ。

## ライセンス

[MIT](https://github.com/takuizum/flexpydcm/blob/main/LICENSE)

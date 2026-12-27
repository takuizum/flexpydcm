# flexpydcm

[English](https://github.com/takuizum/flexpydcm/blob/main/README.md) | 日本語

[![PyPI](https://img.shields.io/pypi/v/flexpydcm)](https://pypi.org/project/flexpydcm/)
[![Python](https://img.shields.io/pypi/pyversions/flexpydcm)](https://pypi.org/project/flexpydcm/)
[![CI](https://github.com/takuizum/flexpydcm/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/takuizum/flexpydcm/actions/workflows/ci.yml)
[![Docs](https://github.com/takuizum/flexpydcm/actions/workflows/docs.yml/badge.svg?branch=main)](https://takuizum.github.io/flexpydcm/ja/)
[![License](https://img.shields.io/pypi/l/flexpydcm)](https://github.com/takuizum/flexpydcm/blob/main/LICENSE)

Python + JAX による診断分類モデル（DCM / 認知診断モデル, CDM）のライブラリ。G-DINA 族の項目モデルを
周辺最尤法（EM）または変分ベイズで推定し、属性の習得状態の推定、適合度、モデル比較、Q 行列の検証、DIF まで
扱う。

- **R と数値照合済み**: R にある機能は R の GDINA・CDM・variationalDCM などと数値で照合している。R に参照実装がない機能は
  論文の式から実装し、何で確かめたかを[精度と検証](https://takuizum.github.io/flexpydcm/ja/accuracy/)に書いている。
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
置き換える。多母集団・多値反応・縦断データなどは[ユーザーガイド](https://takuizum.github.io/flexpydcm/ja/guide/)、
適合度やモデル比較まで行う実データの例は[分析例](https://takuizum.github.io/flexpydcm/ja/examples/)を参照。

## 機能

| 分野 | できること |
|---|---|
| 項目モデル | G-DINA, DINA, DINO, ACDM, LLM, RRUM。単調な項目、パラメタの固定・等値 |
| 反応の種類 | 2 値、多値（sequential モデル）、多肢選択（MC-DINA, MC-rDINA, MC-SDT）、縦断データ（隠れマルコフ DCM）。欠測も可 |
| 多値属性 | pG-DINA, sp-CDM, fA-M, GDM |
| 属性の分布 | 飽和、独立、対数線形、高次、四分相関、ベイジアンネットワーク。属性階層、共変量 |
| 母集団 | 多母集団、混合モデル、マルチレベルモデル |
| 推定 | EM による周辺最尤法（標準誤差、多重初期値）、変分ベイズ |
| スコアリングと分類 | EAP, MAP, MLE、分類の精度と一貫性。ノンパラメトリックな分類（NPC, GNPC, MC-NPC） |
| 適合度と検定 | M2・RMSEA2・SRMSR、項目適合度、個人適合度、項目ごとのモデル比較、DIF |
| Q 行列 | 検証（PVAF、stepwise Wald、Hull 法）、識別性、反応データからの推定、属性数 |

詳細と制限は[機能一覧](https://takuizum.github.io/flexpydcm/ja/features/)を参照。機能によっては、まだ組み合わせられないものがある。

## ドキュメント

**<https://takuizum.github.io/flexpydcm/ja/>**

- [ユーザーガイド](https://takuizum.github.io/flexpydcm/ja/guide/): モデルの指定、推定、結果の読み方と、機能ごとの使い方
- [チュートリアルとケーススタディ](https://github.com/takuizum/flexpydcm-tutorials/blob/main/README.ja.md): 分析の目的ごとに
  結果を 1 つずつ説明するノートブック。Google Colab ですぐに動かせる
- [分析例](https://takuizum.github.io/flexpydcm/ja/examples/): 同梱の実データを使った分析
- [機能一覧](https://takuizum.github.io/flexpydcm/ja/features/): できることと制限
- [API リファレンス](https://takuizum.github.io/flexpydcm/ja/reference/): 公開クラス・関数と引数
- [精度と検証](https://takuizum.github.io/flexpydcm/ja/accuracy/): R との数値照合と、参照実装がない機能の確かめ方

## フィードバック

不具合の報告や質問は [GitHub Issues](https://github.com/takuizum/flexpydcm/issues) へ。

## ライセンス

[MIT](https://github.com/takuizum/flexpydcm/blob/main/LICENSE)

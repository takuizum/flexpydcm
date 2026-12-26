# CLAUDE.md — flexpydcm

JAX ベースの診断分類モデル（DCM / CDM）ライブラリ。設計・命名・開発フローは姉妹プロジェクト
[flexpyirt](https://github.com/takuizum/flexpyirt) に揃えている。作業前に `CONTRIBUTING.ja.md` を読むこと。

## 最優先の原則

1. **正しさ > 速さ > 機能の多さ。** 各機能は数値で検証するテストが通るまで「完成」としない。R の焼き直し
   ではなく数式から実装し、参照実装（R の GDINA・CDM・variationalDCM）があれば検証の参照値として使う。
   参照実装がない機能も論文の式から実装してよい。そのときは CONTRIBUTING.ja.md「参照実装がない機能の検証」
   の基準で確かめる。
2. **機能を水増ししない。** 未検証の機能を README や `docs/` に検証済みとして載せない。参照実装なしで確かめた
   機能は、何で確かめたかを `docs/accuracy` に書き、「R と照合済み」とは書かない。
3. **関数型コア + オブジェクト指向シェル。** jit される内部（`_core.py`）は純粋関数と pytree のみ。
   名前・DataFrame・検証・エラーメッセージは外側の Python 層で扱う。
4. **float64 必須。** `jax_enable_x64` は import 時ではなく `fit()` などの入口で `check_x64()` する
   （ユーザーのグローバル設定を勝手に変えない）。
5. **推定法は EM と VB が基本。MCMC はギブスサンプラーを中心に実装する。** 乱数を使う推定は明示的な JAX の
   `key` を受け取り、同じ `key` で同じ結果を返す。MCMC の結果は、収束の診断（R-hat・有効標本サイズ）と一緒に返す。

## 構成

- 仕様層: `model.py`（`Model`）, `items.py`（項目モデル）, `latent.py`（構造モデル）, `priors.py`, `method.py`（`EM`, `VB`）
- 推定の入口: `fit.py`。結果: `result.py`（`FitResult`, `VBFitResult`）
- コンパイル: `_design.py`（仕様 → パディングした設計配列）, `_data.py`（データ検証）
- 推定と結果の共有部品: `_problem.py`（カーネルへの入力、VB の事前分布）, `_starts.py`（初期値、多重スタート）,
  `_tables.py`（項目パラメタの表）, `_se.py`（自動微分による漸近共分散）。`fit.py`・`result.py`・`_longitudinal.py` が互いを import しないよう、共有するものはここに置く。
- カーネル: `_core.py`（EM、座標上昇法の変分ベイズ、構造モデル）
- ノンパラメトリックな分類（NPC・GNPC・MC-NPC）と Q 行列の精緻化（QR）: `nonparametric.py`（入口と結果）, `_nonparametric.py`（距離と潜在グループの集計のカーネル）

## ドキュメント

- README は概要・インストール・基本的な使い方だけにとどめ、詳細は `docs/` に書く（使い方は `guide`、実データの例は
  `examples`、機能と制限は `features`、引数は `reference`、照合の結果は `accuracy`）。英日 2 言語。
  README と CONTRIBUTING は `X.md` と `X.ja.md` の両方を直す。`docs/` は英語（`docs/X.md`）が原本で、`X.ja.md` は
  置かない。英語を直したら `scripts/docs_i18n.py sync` で `locale/ja/X.po` に空のエントリを作り、`msgstr` に訳を
  書く。詳細は CONTRIBUTING.ja.md「ドキュメント」。
- `docs/` は MkDocs のサイト（`mkdocs.yml`）にもなる。`uv run --group docs mkdocs build --strict` が CI と同じ検査。

## コーディング規約

- 公開関数・クラスは型ヒント必須、docstring は NumPy スタイル。公開 API は keyword-only 引数（`*`）を基本にし、
  選択肢は `Literal[...]`。
- 数式を実装した関数には、docstring に対応する式（LaTeX）と出典（著者・年）を書く。
- jit 関数内で Python の分岐が shape に依存しないこと。可変長はパディング + マスク。
- 例外は `flexpydcm.errors` の具体的なクラスで投げる。
- 命名は PEP 8（詳細は CONTRIBUTING.ja.md「命名」）。R パッケージの引数名を持ち込まない。

## 開発フロー

- `feature/<slug>` と `fix/<issue番号>-<slug>` を `develop` から切り、`develop` へ PR。fix は issue 必須（`Closes #N`）。
- リリースは `develop` → `main` の PR（タイトル `release(major|minor|patch): ...`）。バージョンは git タグから（hatch-vcs）。
- **PR はオーナーがレビューしてマージする。Claude は PR を作るまでで、マージしない。**
- Python 環境は `uv` のみ。コミット前に
  `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest` を通す。
- R の参照値は `tests/reference/` にコミットし、CI では R を走らせない。

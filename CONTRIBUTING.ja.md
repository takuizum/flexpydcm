# 開発フロー

[English](CONTRIBUTING.md) | 日本語

[flexpyirt](https://github.com/takuizum/flexpyirt) と同じ運用にしている。

## ブランチ

| ブランチ | 役割 | 作り方 / マージ先 |
|---|---|---|
| `main` | リリース済みの状態だけを置く。直接 push しない | `develop` からのリリース PR だけを受け付ける |
| `develop` | 統合ブランチ。次のリリースに入る変更が集まる | `feature/*` と `fix/*` の PR を受け付ける |
| `feature/<slug>` | 機能追加・ドキュメント・リファクタリングなど | `develop` から切り、`develop` へ PR |
| `fix/<issue番号>-<slug>` | バグ修正。**必ず issue に対応させる** | `develop` から切り、`develop` へ PR |

- `<slug>` は小文字・数字・`.`・`_`・`-` だけ（例: `feature/higher-order`, `fix/12-hessian-se`）。
- fix ブランチの PR 説明には `Closes #<issue番号>` を書く。issue は open でなければならない。
  （`develop` は既定ブランチではないので、issue はマージ時ではなく**リリース時**にワークフローが閉じる。）
- これらは PR ごとに `PR rules` チェック（`scripts/check_pr.py`）が検査する。

## PR とレビュー

- すべての変更は PR で入れる。`main` と `develop` はルールセットで保護され、CI（`test (3.12/3.13)`）と
  `pr-rules` が通らないとマージできない。
- PR はリポジトリのオーナーがレビューしてからマージする（自動マージしない）。
- 数値計算に関わる変更は、参照実装（R の GDINA・CDM・variationalDCM）との照合テストが通ることが前提。
  参照実装がない機能は、下の「参照実装がない機能の検証」の基準を満たすテストが通ることが前提。

## リリース

バージョンは **git タグ**（`vX.Y.Z`）から決まる（hatch-vcs）。`pyproject.toml` にはバージョンを書かず、
リリースはタグを打つことで行う。タグのない開発中のコミットは `0.0.2.dev3+g1a2b3c4` のような開発版になる。

1. `develop` → `main` の PR を作る。**タイトルでバージョンの上げ方を決める**:
   - `release(major): ...` / `release(minor): ...` / `release(patch): ...`
   - PR は**マージコミット**でマージする（`main` のルールセットはマージコミットだけを許可）。
2. マージされると `.github/workflows/release.yml` が動く:
   1. `plan` ジョブ: PR タイトルと最新の `vX.Y.Z` タグから次のバージョンを決める。
   2. `publish` ジョブ（`release` 環境、`main` からのみ）: `main` にタグ `vX.Y.Z` を打って `uv build` し、
      GitHub Release を作成する（wheel / sdist 添付、リリースノート自動生成）。このリリースに含まれる
      fix PR が `Closes` していた issue を閉じる。
   3. `pypi` ジョブ: **`pypi` 環境の承認待ちになる**。オーナーが Actions 画面で承認すると、同じ
      wheel / sdist を PyPI に公開する（Trusted Publishing。API トークンは使わない）。
3. **最初のリリース**（`v*` タグがまだない）は、タイトルの上げ方に関係なく **v0.0.1**。
4. 手動実行（`workflow_dispatch`）は dry run 専用で、次のバージョンの計算とビルドだけを行う。
5. **PyPI の初回設定（一度だけ）**: 最初のリリースの前に、オーナーが PyPI の
   [Publishing 設定](https://pypi.org/manage/account/publishing/)で pending publisher を登録する
   （PyPI プロジェクト名 `flexpydcm`、オーナー `takuizum`、リポジトリ `flexpydcm`、ワークフロー `release.yml`、
   環境 `pypi`）。最初の公開でプロジェクトが作られ、以後はこの publisher だけが公開できる。

`main` へのマージコミットは `develop` に戻さない（`develop` は保護されていて、ボットは push できない）。
このため `develop` 上の開発版の番号は直前のリリースタグを参照しないことがあるが、リリースには影響しない。

バージョンは [Semantic Versioning](https://semver.org/lang/ja/) に従う。1.0.0 までは公開 API が変わりうる。

## セキュリティ（誰がリリースできるか）

- **`main` を更新できるのはリポジトリ管理者だけ**（ルールセット `main-release-gate`）。PR と CI の要件
  （ルールセット `main`）は管理者にも適用される。
- **`publish` ジョブは `release` 環境で動き、`main` からしかデプロイできない**ので、他のブランチやフォーク
  からはタグも Release も作れない。
- **PyPI への公開は Trusted Publishing**（OIDC）。PyPI 側に「リポジトリ `takuizum/flexpydcm`、
  ワークフロー `release.yml`、環境 `pypi`」だけを信頼する publisher を登録する。`pypi` 環境はオーナーの
  承認が必要で、保護ブランチからしかデプロイできない。PyPI に一度上げた番号は削除しても再利用できない。
- ワークフローの `GITHUB_TOKEN` は既定で読み取り専用（`permissions: contents: read`）。書き込みは
  `publish` ジョブだけ。
- 協力者を追加するときは write 権限にとどめる。管理者を増やすとリリースできる人が増える。

## ローカル開発

Python 環境は `uv` だけで管理する（pip は使わない）。JAX は 64 bit 浮動小数点が必須で、テストは
`tests/conftest.py` で有効にしている。

```bash
uv sync --all-extras --dev
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

### テスト

テストは並列に走る（pytest-xdist、`-n auto`、モジュールごとに 1 つの worker）。直列に走らせるには `-n 0` を渡す。
flexpyirt と同じく 2 段に分ける。

| 段 | 内容 | 走る場所 |
|---|---|---|
| fast | `-m "not slow"`。Python ごとに 3 シャード | すべての PR、`develop`・`main` への push |
| full | すべて。Python ごとに 2 シャード | `develop` で毎晩、リリース PR（`develop` → `main`）、手動実行（*Run workflow*） |

- 5 秒を超えるテストには `@pytest.mark.slow` を付ける。モジュール単位の fixture の当てはめは、最初に使うテストの
  時間に入る。時間は直列で測る。直列で走らせると（`uv run pytest -n 0 -m "not slow"`）、最後に `slow` が付いていない
  5 秒超のテストの一覧が出る（"tests over 5 s not marked slow"）。並列の実行（CI を含む）ではこの一覧を出さない。
  worker がコアを分け合うので、どのテストも実際より数倍遅く見えるため。
  `slow` は少数にとどめ、R の参照値との照合はなるべく fast の段に残す。
- モジュールは 1 つの worker で走る。時間のかかる当てはめは別のモジュールに分ける（例:
  `tests/test_longitudinal_cdm.py`、`tests/test_polytomous_gdm.py`）。
- CI はジョブの間で JAX のコンパイルのキャッシュを持ち越す（`JAX_COMPILATION_CACHE_DIR`）。
- full のシャードは `tests/durations.json`、fast のシャードは `tests/durations-fast.json`（`--durations-file`）の
  モジュールごとの秒数で釣り合わせる。重いモジュールを足したり分けたりしたら作り直す:
  `uv run pytest -n 0 --write-durations tests/durations.json` と
  `uv run pytest -n 0 -m "not slow" --write-durations tests/durations-fast.json`（または CI の `durations-*`
  アーティファクトをまとめる）。ファイルにないモジュールは、テストの数 × ほかのモジュールのテスト 1 件あたりの平均秒数として
  数える。
- CI は 1 つのテストを 30 分（pytest-timeout、`.github/workflows/ci.yml` の `TEST_TIMEOUT`）、ジョブを 60 分（fast）・
  90 分（full）で止める。

### 参照実装との照合

R の参照値は `tests/reference/` にコミットし、CI では R を走らせない。

```bash
uv run python benchmarks/compare_r.py                            # R CDM / GDINA と EM の対数尤度
uv run python benchmarks/compare_variationaldcm.py               # R variationalDCM と変分ベイズ
uv run python benchmarks/compare_variationaldcm.py --write-reference  # 参照値を作り直す
```

### 参照実装がない機能の検証

R に決定論的な参照実装がない機能も、論文の式から実装してよい。そのときは次のうち当てはまるものをすべて
テストにする。1 つだけで済ませない。

1. **特殊型への帰着**: 制約を課すと、照合済みの機能と同じモデルになる場合は、尤度・確率・パラメタ数が
   一致すること（例: sp-CDM の特殊型の pG-DINA が R GDINA の参照値と一致する）。
2. **論文の数値の再現**: 論文がデータと推定値・適合度などを載せている場合は、表の桁数の範囲で再現すること。
   データが公開されていない場合は、そのことを `docs/accuracy.md` とテストの docstring に書く。
3. **著者のコード**: 著者が補足資料（OSF・GitHub など）で決定論的なコードを公開している場合は、言語を問わず
   その出力を参照値として `tests/reference/` にコミットする。MCMC の出力は参照にしない。
4. **独立な計算**: 対数尤度などを、カーネルとは別の素朴な実装（NumPy のループ、全パターンの列挙）で計算し
   直して一致すること。推定値では勾配が消えること（自動微分）、制約が満たされること。
5. **シミュレーションでの回復**: 既知のパラメタから生成したデータで、推定値が真値の近くに戻ること
   （シードを固定する）。これだけでは検証として不十分なので、1–4 のどれかと組み合わせる。

ドキュメントには「R と照合済み」と書かず、上のどれで確かめたかを `docs/accuracy.md` に書く。参照実装が後で見つかったら
照合テストを足す。

## 命名

名前は PEP 8 に従い、R ではなく Python として読めるものにする。`ruff` が `N` 規則を検査する。

- 関数・メソッド・引数・変数は `snake_case`、クラスは `CapWords`、モジュール定数は `UPPER_SNAKE_CASE`。
- R パッケージの引数名をそのまま使わない。対応する名前は docstring に書く
  （`probability_bound` ← GDINA の `lower.p` / `upper.p`）。
- 公開名は略さない。定着した略語は使ってよい: モデル名（`GDINA`, `DINA`, `LLM`）、推定法（`EM`, `VB`）、
  個数を表す接頭辞 `n_`、`se`, `loglik`, `elbo`。
- 同じ概念には API 全体で同じ名前を使う（`n_items`, `n_attributes`, `n_classes`）。同じ系統のクラスは
  接尾辞を揃える（`BetaPrior`, `DirichletPrior`）。
- `Literal` の文字列の選択肢は小文字の `snake_case`。定着した頭字語は大文字のまま（`"EAP"`, `"MAP"`）。
- 数式に対応する場所では数式記号を使ってよい: jit されるカーネル内の大文字の記号（`X`, `W`, `M`, `H`。
  このため ruff の `N803`/`N806` は無視している）。
- ローカルのクロージャは役割で名付ける（`negative_loglik`, `not_converged`。`obj` や `tmp` は使わない）。

## ドキュメント

文書は英日 2 言語で、内容は同じ。README と CONTRIBUTING には英語版（`*.md`）と日本語版（`*.ja.md`）があり、片方を
変えたら両方を直す。`docs/` のページは英語が原本で、日本語ページは翻訳ファイルから作る（下の「`docs/` の日本語訳」）。

| 文書 | 内容 |
|---|---|
| `README` | 概要、インストール、基本的な使い方、機能の一覧表。詳細は書かず、サイトへリンクする |
| `docs/index` | サイトのホーム。README と同じ内容 |
| `docs/guide` | 機能ごとの使い方 |
| `docs/examples` | 同梱の実データの分析と、その出力 |
| `docs/features` | 機能と制限（まだ併用できないもの） |
| `docs/reference` | 公開 API の引数と結果 |
| `docs/accuracy` | 何で確かめたか、R との差 |

`docs/` はそのまま英日のサイト（<https://takuizum.github.io/flexpydcm/>、日本語は `/ja/`）にもなる（MkDocs、`mkdocs.yml`）。
`.github/workflows/docs.yml` が PR ごとにビルドを検査し、`main` への push で公開するので、サイトはリリース済みの状態を表す。
公開には、オーナーがリポジトリの Settings → Pages で Source を「GitHub Actions」にしておく（一度だけ）。

```bash
uv run --group docs mkdocs serve           # プレビュー
uv run --group docs mkdocs build --strict  # CI と同じ検査（リンク切れ・アンカー切れで失敗）
```

- 文書内のリンクは相対リンクで書く。`docs/` の外を指すリンクは、サイトでは GitHub 上のファイルに書き換わる
  （`scripts/mkdocs_hooks.py`）。README は PyPI にも表示されるので、リンクは絶対 URL で書く。
- README とサイトは利用者向け。開発環境、ブランチ運用、CI のことは書かない。
- 公開名を足したら `docs/reference` に見出しを足す。文書を足したら `mkdocs.yml` の `nav` と `nav_translations` にも足す。
- `tests/test_docs.py` が、Python のコード例が動くこと、英日のコードが同じこと、`docs/reference` に公開名がすべてあり、
  引数が実装と一致することを確かめる。

### `docs/` の日本語訳

`docs/X.md`（英語）が原本で、`X.ja.md` はない。日本語ページは、英語ページと翻訳ファイル `locale/ja/X.po` からサイトの
ビルド時に作る。英語ページだけを直し、そのあと PO ファイルを更新する。

```bash
uv run --group docs python scripts/docs_i18n.py translate guide  # 足りない訳の下訳を Gemini で作る（GEMINI_API_KEY が要る）
uv run --group docs python scripts/docs_i18n.py sync guide       # 足りない訳の空のエントリだけを作る（手で訳すとき）
uv run --group docs python scripts/docs_i18n.py check            # 未訳・fuzzy・不要なエントリの数
uv run --group docs python scripts/docs_i18n.py build guide      # 日本語ページを表示
```

- エントリは、見出し・段落・リスト項目・表のセル・Python コードのコメントごとに 1 つ。`translate` は訳のないものだけを
  送り、下訳に `#, fuzzy` を付ける。下訳を読んで直し、`#, fuzzy` の行を消す。訳のあるエントリは上書きしない。
- 訳を直すには `msgstr` を書き換える。改行も含めてそのままページに出る。`msgid` にあるインラインコード、数式、リンク先は
  残す（テストが比べる）。リンク先は英語のまま（`guide.md#3-fitting`）書く。ビルドが日本語のページと見出しに書き換える。
- 訳は英語の文面に付いているので、英語を少しでも変えると新しいエントリになる（折り返しだけの変更なら変わらない）。前の訳は
  `#~` のエントリとして残るので、そこから写せる。全エントリに訳が付いたあとの `translate` か `sync` が消す。
- 同じ英語の文面には、ページ内で訳が 1 つだけ。
- 下訳で使う訳語は `locale/glossary.ja.toml`、文体の指示は `scripts/docs_i18n.py` の `system_prompt()` にある。
- 訳のないエントリや不要なエントリがあると `tests/test_docs_i18n.py` が失敗する。

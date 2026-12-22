## Summary / 概要
<!-- What changed and why / 何を・なぜ変えたか -->

## Type / 種類
- [ ] feature (`feature/<slug>` → `develop`)
- [ ] fix (`fix/<issue number>-<slug>` → `develop`) — add `Closes #<issue number>` below / 下に `Closes #<issue番号>` を書く
- [ ] release (`develop` → `main`) — title `release(major|minor|patch): ...` / タイトルを `release(major|minor|patch): ...` にする

Closes #

## Checks / 確認
- [ ] `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest` passes / が通る
- [ ] Numerical changes come with agreement tests against a reference implementation (R GDINA, CDM, variationalDCM), or, without one, the checks of "Verifying features without a reference implementation" in CONTRIBUTING / 数値計算の変更なら参照実装（R の GDINA・CDM・variationalDCM）との照合テストを追加・更新した。参照実装がなければ CONTRIBUTING の「参照実装がない機能の検証」のテストを書いた
- [ ] Public API changes are reflected in docs/reference, docs/features and docs/guide, with their Japanese translation in locale/ja / 公開 API を変えたなら docs/reference・docs/features・docs/guide と locale/ja の訳を更新した

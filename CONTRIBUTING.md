# Development workflow

English | [日本語](CONTRIBUTING.ja.md)

The workflow is the same as in [flexpyirt](https://github.com/takuizum/flexpyirt).

## Branches

| Branch | Role | Created from / merged into |
|---|---|---|
| `main` | Released state only. Never pushed to directly | Accepts only release PRs from `develop` |
| `develop` | Integration branch for the next release | Accepts `feature/*` and `fix/*` PRs |
| `feature/<slug>` | Features, documentation, refactoring, ... | Branch from `develop`, PR into `develop` |
| `fix/<issue number>-<slug>` | Bug fixes. **Always tied to an issue** | Branch from `develop`, PR into `develop` |

- `<slug>` uses lowercase letters, digits, `.`, `_` and `-` only (e.g. `feature/higher-order`,
  `fix/12-hessian-se`).
- The description of a fix PR contains `Closes #<issue number>`, and the issue must be open.
  (`develop` is not the default branch, so the workflow closes issues **at release time**, not at
  merge time.)
- The `PR rules` check (`scripts/check_pr.py`) enforces this on every PR.

## PRs and review

- Every change goes through a PR. `main` and `develop` are protected by rulesets; CI
  (`test (3.12/3.13)`) and `pr-rules` must pass before merging.
- The repository owner reviews and merges PRs (no auto-merge).
- Numerical changes must pass the agreement tests against a reference implementation (R GDINA,
  CDM, variationalDCM). Features without a reference implementation must pass tests that meet
  "Verifying features without a reference implementation" below.

## Releases

The version comes from **git tags** (`vX.Y.Z`, hatch-vcs). `pyproject.toml` holds no version;
releasing means tagging. Untagged development commits get a development version such as
`0.0.2.dev3+g1a2b3c4`.

1. Open a `develop` → `main` PR. **The title decides the version bump**:
   - `release(major): ...` / `release(minor): ...` / `release(patch): ...`
   - Merge with a **merge commit** (the `main` ruleset allows nothing else).
2. Merging runs `.github/workflows/release.yml`:
   1. `plan`: computes the next version from the PR title and the latest `vX.Y.Z` tag.
   2. `publish` (`release` environment, from `main` only): tags `main` with `vX.Y.Z`, runs
      `uv build` and creates the GitHub Release (wheel and sdist attached, generated notes). It
      closes the issues that the fix PRs in this release `Closes`.
   3. `pypi`: **waits for approval in the `pypi` environment**. Once the owner approves it in the
      Actions page, the same wheel and sdist are published to PyPI (Trusted Publishing, no API
      token).
3. **The first release** (no `v*` tag yet) is **v0.0.1** whatever the title says.
4. A manual run (`workflow_dispatch`) is a dry run: it computes the next version and builds.
5. **PyPI setup (once)**: before the first release the owner registers a pending publisher in
   PyPI's [publishing settings](https://pypi.org/manage/account/publishing/) (PyPI project
   `flexpydcm`, owner `takuizum`, repository `flexpydcm`, workflow `release.yml`, environment
   `pypi`). The first upload creates the project; from then on only this publisher can publish.

The merge commit on `main` is not merged back into `develop` (`develop` is protected and the bot
cannot push to it). Development version numbers on `develop` may therefore not refer to the latest
release tag; releases are unaffected.

Versions follow [Semantic Versioning](https://semver.org/). Before 1.0.0 the public API may change.

## Security (who can release)

- **Only repository admins can update `main`** (ruleset `main-release-gate`). The PR and CI
  requirements (ruleset `main`) apply to admins too.
- **The `publish` job runs in the `release` environment, which deploys from `main` only**, so no
  other branch or fork can create tags or releases.
- **PyPI uses Trusted Publishing** (OIDC). PyPI trusts only "repository `takuizum/flexpydcm`,
  workflow `release.yml`, environment `pypi`". The `pypi` environment needs the owner's approval
  and deploys from protected branches only. A version number uploaded to PyPI can never be reused.
- The workflows' `GITHUB_TOKEN` is read-only by default (`permissions: contents: read`); only the
  `publish` job writes.
- Give collaborators write access at most. More admins means more people who can release.

## Local development

The Python environment is managed with `uv` only (no pip). JAX must run in 64-bit floating point;
the tests enable it in `tests/conftest.py`.

```bash
uv sync --all-extras --dev
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

### Tests

Tests run in parallel (pytest-xdist, `-n auto`, one module per worker); pass `-n 0` to run
serially. As in flexpyirt they come in two tiers:

| Tier | What | Where it runs |
|---|---|---|
| fast | `-m "not slow"`, split into 3 shards per Python | every PR, every push to `develop`/`main` |
| full | everything, split into 2 shards per Python | nightly on `develop`, release PRs (`develop` → `main`), manual runs (*Run workflow*) |

- Mark a test `@pytest.mark.slow` when it takes more than 5 s, counting a module-scoped fixture's
  fit in the first test that uses it, measured serially. A serial run
  (`uv run pytest -n 0 -m "not slow"`) ends with the unmarked tests over 5 s ("tests over 5 s
  not marked slow"); parallel runs, CI's included, leave this list out, since workers sharing the
  cores make every test look several times slower. Keep `slow` tests few, and the agreement tests against the R
  reference values in the fast tier where possible.
- A module runs on one worker, so a fit that takes long goes in a module of its own (e.g.
  `tests/test_longitudinal_cdm.py`, `tests/test_polytomous_gdm.py`).
- CI keeps a persistent JAX compilation cache between runs (`JAX_COMPILATION_CACHE_DIR`).
- Full-tier shards are balanced by the seconds per module in `tests/durations.json`, fast-tier
  shards by those in `tests/durations-fast.json` (`--durations-file`). After adding or splitting
  heavy modules, refresh them: `uv run pytest -n 0 --write-durations tests/durations.json` and
  `uv run pytest -n 0 -m "not slow" --write-durations tests/durations-fast.json` (or merge the
  `durations-*` artifacts of a CI run). A module missing from a file counts as its number of
  tests times the mean seconds per test of the other modules.
- CI stops a test after 30 minutes (pytest-timeout, `TEST_TIMEOUT` in
  `.github/workflows/ci.yml`) and a job after 60 minutes (fast) or 90 minutes (full).

### Agreement with reference implementations

Reference values from R are committed under `tests/reference/`; CI does not run R.

```bash
uv run python benchmarks/compare_r.py                            # EM log-likelihood vs R CDM / GDINA
uv run python benchmarks/compare_variationaldcm.py               # variational Bayes vs R variationalDCM
uv run python benchmarks/compare_variationaldcm.py --write-reference  # regenerate the reference values
```

### Verifying features without a reference implementation

A feature that no deterministic R implementation offers may still be implemented from the
equations of its paper. Test it with every check below that applies; one alone is not enough.

1. **Reduction to special cases**: where constraints turn the model into an already-verified one,
   the likelihood, probabilities and number of parameters agree (e.g. pG-DINA as a special case
   of the sp-CDM agrees with the R GDINA reference values).
2. **Reproducing the paper**: where the paper reports data with estimates or fit statistics,
   reproduce them to the digits of its tables. If the data are not public, say so in
   `docs/accuracy.md` and in the test's docstring.
3. **The authors' code**: where the authors publish deterministic code (supplementary material,
   OSF, GitHub), use its output as reference values under `tests/reference/`, whatever its
   language. MCMC output is not a reference.
4. **Independent computation**: recompute the log-likelihood and the like by a plain
   implementation apart from the kernel (NumPy loops, enumerating all patterns) and check the
   agreement; at the estimate the gradient vanishes (automatic differentiation) and the
   constraints hold.
5. **Recovery in simulation**: on data generated from known parameters (fixed seed), the
   estimates return close to the truth. This is not enough on its own; combine it with one of
   1–4.

The documentation does not call such a feature "verified against R"; `docs/accuracy.md` says which
of these checks it passed. Add agreement tests if a reference implementation turns up later.

## Naming

Names follow PEP 8 and read as Python, not R. `ruff` checks the `N` rules.

- Functions, methods, arguments and variables are `snake_case`, classes `CapWords`, module
  constants `UPPER_SNAKE_CASE`.
- Do not carry over argument names of R packages; mention the R name in the docstring
  (`probability_bound` ← GDINA's `lower.p` / `upper.p`).
- Public names are not abbreviated. Established abbreviations are fine: model names (`GDINA`,
  `DINA`, `LLM`), methods (`EM`, `VB`), the count prefix `n_`, `se`, `loglik`, `elbo`.
- One concept has one name across the API (`n_items`, `n_attributes`, `n_classes`). Classes of a
  family share a suffix (`BetaPrior`, `DirichletPrior`).
- `Literal` choices are lowercase `snake_case`; established acronyms stay uppercase (`"EAP"`,
  `"MAP"`).
- Math symbols are fine where they mirror the formulas: capital symbols inside jit kernels (`X`,
  `W`, `M`, `H`; this is why ruff's `N803`/`N806` are ignored).
- Local closures are named by role (`negative_loglik`, `not_converged`; not `obj` or `tmp`).

## Documentation

The README and the documents in `docs/` exist in English (`*.md`) and Japanese (`*.ja.md`) with the
same content. Update both when you change one.

| Document | Content |
|---|---|
| `README` | Overview, installation, basic usage and a table of features. No details: it links to the site |
| `docs/index` | Home page of the site, with the content of the README |
| `docs/guide` | How to use each feature |
| `docs/examples` | Analyses of the bundled data, with their output |
| `docs/features` | Features and their limits (what cannot be combined yet) |
| `docs/reference` | Arguments and results of the public API |
| `docs/accuracy` | How each feature was checked, and the differences from R |

The files in `docs/` also make up the bilingual site (<https://takuizum.github.io/flexpydcm/>,
Japanese under `/ja/`; MkDocs, `mkdocs.yml`). `.github/workflows/docs.yml` checks the build on every
PR and deploys on a push to `main`, so the site shows the released state. For the deployment the owner
sets Settings → Pages → Source to "GitHub Actions" once.

```bash
uv run --group docs mkdocs serve           # preview
uv run --group docs mkdocs build --strict  # the CI check (fails on broken links and anchors)
```

- Write links between documents as relative links. On the site, links that leave `docs/` point to the
  file on GitHub (`scripts/mkdocs_hooks.py`). The README is also shown on PyPI, so its links are
  absolute.
- The README and the site are for users: no development setup, branch flow or CI details.
- A new public name needs a heading in `docs/reference`. A new document goes into `nav` and
  `nav_translations` in `mkdocs.yml`.
- `tests/test_docs.py` checks that the Python examples run, that both languages have the same code,
  and that `docs/reference` has every public name with the arguments of the implementation.

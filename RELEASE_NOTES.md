# v0.4.2 release notes

Changes since `v0.4.1`:

- Refresh the locked dependency versions and CUDA package set.
- Document the TestPyPI release process for maintainers.

- [pykissembed 0.4.2](https://test.pypi.org/project/pykissembed/0.4.2/)
- [pykissembed-cloud 0.4.2](https://test.pypi.org/project/pykissembed-cloud/0.4.2/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.4.1...v0.4.2)

# v0.4.1 release notes

Changes since `v0.4.0`:

- Fix empty embedding text for definitions whose body shares a line with
  their signature, such as `def __enter__(self) -> Self: ...`. They were
  sent as empty text, or as only their decorator lines, and OpenAI, Voyage
  and OpenRouter rejected the whole batch. A multi-line signature that
  closes on the body's line now keeps that line too. Only these functions
  get new text, so only they are embedded again.
- `pykissembed populate-embeddings` skips a function whose text to embed is
  blank and names it, so one blank input no longer fails the whole batch.
  The function stays missing from the cache, so the run still reports the
  cache as incomplete.
- The similarity checks skip `@overload` stubs, as the Jev audits already
  did, so a stub is no longer flagged as a duplicate of its implementation.

- [pykissembed 0.4.1](https://test.pypi.org/project/pykissembed/0.4.1/)
- [pykissembed-cloud 0.4.1](https://test.pypi.org/project/pykissembed-cloud/0.4.1/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.4.0...v0.4.1)

# v0.4.0 release notes

Changes since `v0.3.14`:

- **Breaking:** `pykissembed` and `pykissembed-cloud` now need Python 3.14
  (`>=3.14,<3.15`). On Python 3.12 or 3.13, stay on 0.3.14.
- **Breaking:** the lint gate runs BasedPyright instead of pyright. Projects
  without a `typeCheckingMode` get BasedPyright's stricter `recommended`
  rules and may see new findings. In the lint report, the `pyright` keys are
  now `basedpyright`.
- **Breaking:** the no-suppressions gate rejects `typing.Any`, and the
  built-in `any` used as a type, as in `x: any`. Calling `any(...)` is still
  allowed. This gate has no baseline, so projects that use `Any` outside
  their tests will start to fail.
- Jev checks retry up to three times after a timeout, a rate limit or a
  server error, then ask a second model once. A pair that still has no grade
  fails with the reason for each model.
- Fix embeddings stored under the wrong function when OpenRouter or Jina
  returned them out of order. A response with too few vectors now fails
  straight away, and permanent errors such as 401 are no longer retried.
- The cloud providers raise `TypeError` when a vector holds anything but
  numbers. Numbers sent as text used to be converted silently.
- The reusable workflow records new baselines only when none of the Python
  gate baselines is committed. It used to replace them all whenever
  `lint_typecheck.json` was missing, which let every gate pass.
- A `similarity.json` that holds a list of pairs is rejected instead of
  merged, and some malformed baselines raise a clearer `TypeError`.

- [pykissembed 0.4.0](https://test.pypi.org/project/pykissembed/0.4.0/)
- [pykissembed-cloud 0.4.0](https://test.pypi.org/project/pykissembed-cloud/0.4.0/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.14...v0.4.0)

# v0.3.14 release notes

Changes since `v0.3.13`:

- Speed up CPU PCA in the similarity checks when embeddings have more
  dimensions than there are functions, the usual case. On this repository's
  own embeddings the combined-provider fit drops from 0.65 s to 0.29 s.
  Component counts are unchanged and similarity scores move by less than
  0.00001. Other shapes still use scikit-learn, and the CUDA path is unchanged.
- Stop recommending CuPy on macOS, where it cannot be installed. PCA runs on
  the CPU there without a warning.
- Fix installing the `gpu` extra on macOS. It now installs nothing there
  instead of failing, so `uv sync --all-extras` works. Linux and Windows still
  get CuPy for CUDA 13.

- [pykissembed 0.3.14](https://test.pypi.org/project/pykissembed/0.3.14/)
- [pykissembed-cloud 0.3.14](https://test.pypi.org/project/pykissembed-cloud/0.3.14/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.13...v0.3.14)

# v0.3.13 release notes

Changes since `v0.3.12`:

- Support Python 3.12, 3.13 and 3.14. `requires-python` is now
  `>=3.12,<3.15` for both `pykissembed` and `pykissembed-cloud`; it was
  `>=3.14`. Every check, the CLI, the cloud providers and the `gpu` extra run
  on all three versions.
- Fix function hashes on Python 3.12. `ast.dump` prints empty-list fields
  before 3.13, so every AST hash differed from 3.13 and 3.14 and would have
  missed the committed `function_hashes.json` and embedding caches. The hash
  input is now normalised so the same source hashes identically on 3.12, 3.13
  and 3.14.
- Replace the 3.14-only `except A, B:` spelling with `except (A, B):` and drop
  3.14-only stdlib arguments, so the package imports on 3.12.
- Run the CI test, package and install jobs on 3.12, 3.13 and 3.14. Live
  provider smoke tests still run once, on 3.14.

- [pykissembed 0.3.13](https://test.pypi.org/project/pykissembed/0.3.13/)
- [pykissembed-cloud 0.3.13](https://test.pypi.org/project/pykissembed-cloud/0.3.13/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.12...v0.3.13)

# v0.3.12 release notes

Changes since `v0.3.11`:

- Add opt-in TypeScript and JavaScript support. Set
  `languages = ["python", "typescript"]` in `[tool.pykissembed]` to measure
  `.ts .tsx .mts .cts .js .jsx .mjs .cjs` files. Python-only projects behave
  as before.
  - The complexity (CC, cognitive, line counts, JSDoc coverage),
    comment-density, similarity and Jev checks read TypeScript through
    tree-sitter. The maintainability index stays Python-only.
  - New `docstring_format` and `lint` gates run a pinned ESLint toolchain that
    pykissembed ships (`eslint-plugin-tsdoc`, `eslint-plugin-jsdoc`,
    typescript-eslint, ESLint Stylistic) plus `tsc --noEmit`. The toolchain
    installs into `~/.cache/pykissembed` on first use and needs Node 22.22.2+
    or 24.15+. Findings ratchet per file, warnings count as errors, and a
    hand-edited `tolerance` map sets a single file's limit.
  - The suppression gate rejects `@ts-ignore`, `@ts-expect-error`,
    `@ts-nocheck`, `eslint-disable`, `biome-ignore`, `as any`,
    `as unknown as T` and `<any>x`.
  - The Jev docstring audit grades TypeScript symbols on a TSDoc content
    rubric. Symbols with no JSDoc are skipped unless
    `jev_require_jsdoc = true`.
- Add the `languages`, `eslint_rules` and `jev_require_jsdoc` settings.
- Add `tree-sitter` and `tree-sitter-typescript` as dependencies.

- [pykissembed 0.3.12](https://test.pypi.org/project/pykissembed/0.3.12/)
- [pykissembed-cloud 0.3.12](https://test.pypi.org/project/pykissembed-cloud/0.3.12/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.11...v0.3.12)

# v0.3.11 release notes

Changes since `v0.3.10`:

- Fix a segfault in the similarity gate when complexity maps are loaded.
  complexipy bundles mimalloc 3.3, which crashes other threads once the thread
  that loaded complexipy has exited
  ([microsoft/mimalloc#1287](https://github.com/microsoft/mimalloc/issues/1287)).
  pykissembed loaded it lazily inside provider worker threads, so the second
  similarity test (`test_combined_similarity`) crashed. complexipy is now
  imported on the main thread when `pykissembed.similarity.complexity` loads.

- [pykissembed 0.3.11](https://test.pypi.org/project/pykissembed/0.3.11/)
- [pykissembed-cloud 0.3.11](https://test.pypi.org/project/pykissembed-cloud/0.3.11/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.10...v0.3.11)

# v0.3.10 release notes

Changes since `v0.3.9`:

- Remove the `cuml.accel` similarity-matrix parity test and its helpers. cuML
  is no longer a dependency; GPU-versus-CPU agreement is covered by the CuPy
  PCA tests in `tests/test_pca.py`.
- Ignore downloaded `.deb` files in git.

No change to the installed package's behavior.

- [pykissembed 0.3.10](https://test.pypi.org/project/pykissembed/0.3.10/)
- [pykissembed-cloud 0.3.10](https://test.pypi.org/project/pykissembed-cloud/0.3.10/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.9...v0.3.10)

# v0.3.9 release notes

Changes since `v0.3.8`:

- The `gpu` extra now uses CuPy (`cupy-cuda13x[ctk]`) instead of cuML. GPU PCA
  is a reduced SVD in CuPy, so it still never builds a features-by-features
  covariance matrix. Results match scikit-learn's PCA up to the sign of each
  component, which doesn't change cosine similarity.
- The NumPy cap from v0.3.8 is gone: the `gpu` extra works with NumPy 2.5.
- The `gpu` extra is much smaller: no cuDF, numba or other RAPIDS libraries,
  and no NVIDIA package index. CUDA libraries come from PyPI, so only the NVIDIA
  driver is needed.
- GPU detection runs a 1x1 SVD first. Without CuPy, a CUDA device, the driver
  or a CUDA library, PCA falls back to scikit-learn and warns.
- README: GPU requirements now say compute capability 7.5 or newer (Turing+),
  since CUDA 13 dropped Maxwell, Pascal and Volta, and no CUDA toolkit is needed.

- [pykissembed 0.3.9](https://test.pypi.org/project/pykissembed/0.3.9/)
- [pykissembed-cloud 0.3.9](https://test.pypi.org/project/pykissembed-cloud/0.3.9/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.8...v0.3.9)

# v0.3.8 release notes

Changes since `v0.3.7`:

- Fix the `gpu` extra: it now caps NumPy below 2.5. In v0.3.7, NumPy 2.5 broke
  `import cuml` (numba-cuda still uses the removed `np.row_stack`), so PCA fell
  back to scikit-learn on the CPU.
- Document the GPU extra's requirements in the README: GPU, OS, minimum NVIDIA
  driver, and WSL2 setup.
- The CPU-fallback warning now says to install `pykissembed[gpu]`, not to
  install cuML with conda.

- [pykissembed 0.3.8](https://test.pypi.org/project/pykissembed/0.3.8/)
- [pykissembed-cloud 0.3.8](https://test.pypi.org/project/pykissembed-cloud/0.3.8/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.7...v0.3.8)

# v0.3.7 release notes

Changes since `v0.3.6`:

- Relax dependency constraints: `numpy>=2.4.6` (was `<2.5`) and
  `cuml-cu13>=26.8` (was `==26.8.*`); lock now resolves numpy 2.5.5 and the
  RAPIDS cu13 stack 26.10.0.

- [pykissembed 0.3.7](https://test.pypi.org/project/pykissembed/0.3.7/)
- [pykissembed-cloud 0.3.7](https://test.pypi.org/project/pykissembed-cloud/0.3.7/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.6...v0.3.7)

# v0.3.6 release notes

Changes since `v0.3.5`:

- `test_cyclomatic_complexity` failures are now grouped into two sections.
  Functions with both CC > 25 and COG > 35 are listed under **MANDATORY
  refactoring**, which tells LLM/AI agents to refactor them with the
  `pykissembed-refactor` skill. All other violations are listed under
  **Refactoring NOT necessary**. A function's group depends on its measured CC
  and COG, so a function over both limits is mandatory even when only one metric
  broke its baseline.
- Refresh locked dependencies.

- [pykissembed 0.3.6](https://test.pypi.org/project/pykissembed/0.3.6/)
- [pykissembed-cloud 0.3.6](https://test.pypi.org/project/pykissembed-cloud/0.3.6/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.5...v0.3.6)

# v0.3.5 release notes

Changes since `v0.3.4`:

- Similarity failures now go through a Jev consolidation review. It scores each
  flagged pair from 0 (keep separate) to 3 (consolidate), and a pair fails at
  `consolidation_fail_score` or above (default `1.0`). Each failure explains the
  decision with the score distribution, the shared-rule, caller-contract and
  flag evidence, and the providers that flagged the pair.
- A graded pair with confidence below `0.35` passes with a warning. A pair stays
  failed when no grade is available, or when it scores below the bar without a
  confidence.
- `test_combined_similarity` uses the same review, and now reports provider
  crashes and skips in the same format as `test_providers_parallel`.
- The Jev comment and docstring audits share one workflow. Their rubrics and
  thresholds are unchanged.
- Fix a `ty` diagnostic in the docstring fixer and refresh locked dependencies.

**Behavior change:** projects that set `OPENROUTER_API_KEY` now send the source
of each flagged function and a few of its call sites to
`perplexity/pplx-decider-v1.3:free`. To keep the review offline, run
`pytest -m "not jev"`, use `--cached-only`, or set `cached_only = true`. Pairs
without a stored decision then stay failed.

- [pykissembed 0.3.5](https://test.pypi.org/project/pykissembed/0.3.5/)
- [pykissembed-cloud 0.3.5](https://test.pypi.org/project/pykissembed-cloud/0.3.5/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.4...v0.3.5)

# v0.3.4 release notes

Changes since `v0.3.3`:

- Jev audits now use `perplexity/pplx-decider-v1.3:free`. The model change
  requires fresh grades for previously cached symbols.
- Comment density excludes blank lines from the denominator.
- Clarify documentation for integer configuration defaults, analyzer
  exception chaining, and embedding cache key mapping.
- Refresh locked dependencies.

- [pykissembed 0.3.4](https://test.pypi.org/project/pykissembed/0.3.4/)
- [pykissembed-cloud 0.3.4](https://test.pypi.org/project/pykissembed-cloud/0.3.4/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.3...v0.3.4)

# v0.3.3 release notes

Changes since `v0.3.2`:

- The Maintainability Index gate skips consumer `tests/` and `test/`
  directories at any depth below the project root, including explicitly
  configured test directories. Baseline updates also omit those files.
- Refresh locked dependencies and update Ruff rule names and test clock
  stubs for compatibility with the current lint checks.

- [pykissembed 0.3.3](https://test.pypi.org/project/pykissembed/0.3.3/)
- [pykissembed-cloud 0.3.3](https://test.pypi.org/project/pykissembed-cloud/0.3.3/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.2...v0.3.3)

# v0.3.2 release notes

Changes since `v0.3.1`:

- Jev audits use `nace-ai/drex-max` (was `typesafe/jev-1.14`), so every symbol
  is graded again once.

- [pykissembed 0.3.2](https://test.pypi.org/project/pykissembed/0.3.2/)
- [pykissembed-cloud 0.3.2](https://test.pypi.org/project/pykissembed-cloud/0.3.2/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.1...v0.3.2)

# v0.3.1 release notes

Changes since `v0.3.0`:

- Populating embeddings skips the Combined rebuild and cache save when no
  vectors were fetched, function hashes are unchanged, and Combined is
  already complete.
- Jina, Codestral and Qwen embedding calls now share one bearer-token
  caller; the Jev audits share their grade parsing, threshold reading and
  reporting helpers.
- Similarity baselines moved to `0.97` (neighbor and pair), with new
  combined thresholds of `0.80` and `0.87`.

- [pykissembed 0.3.1](https://test.pypi.org/project/pykissembed/0.3.1/)
- [pykissembed-cloud 0.3.1](https://test.pypi.org/project/pykissembed-cloud/0.3.1/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.3.0...v0.3.1)

# v0.3.0 release notes

Changes since `v0.2.14`:

- **Breaking:** the Jev docstring audit now reports levels on the API's own
  0-5 scale (was 1-6), so failures read `level 2.79/5`. The default bars
  move down by one to match: `min_score` 3.0 and `test_min_score` 2.5. If
  your `jev_docstring_audit.json` sets them explicitly (e.g. `4.0` / `3.5`),
  subtract 1, or the gate becomes one level stricter. Cached grades stay
  valid.
- Both Jev audits now read the model's confidence. A grade below the bar
  with confidence at or below 0.2 passes with a warning listing it, instead
  of failing the test. Failure lines show the confidence.
- Jev audits use `typesafe/jev-1.14` (was `jev-1.13`), so every symbol is
  graded again once.
- The docstring format gate and the Jev audits skip code under `tests/`
  and `test/` directories.
- `pykissembed init` also adds debug and gate-run configurations to
  `.vscode/launch.json`.

- [pykissembed 0.3.0](https://test.pypi.org/project/pykissembed/0.3.0/)
- [pykissembed-cloud 0.3.0](https://test.pypi.org/project/pykissembed-cloud/0.3.0/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.2.14...v0.3.0)

# v0.2.14 release notes

Changes since `v0.2.13`:

- Fix Gemini embedding requests: `gemini-embedding-2` folded a list of strings
  into a single vector, so populating embeddings failed with
  `zip() argument 2 is shorter than argument 1`. Each text is now sent as its
  own content and gets its own vector.

- [pykissembed 0.2.14](https://test.pypi.org/project/pykissembed/0.2.14/)
- [pykissembed-cloud 0.2.14](https://test.pypi.org/project/pykissembed-cloud/0.2.14/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.2.13...v0.2.14)

# v0.2.13 release notes

Changes since `v0.2.12`:

- Gemini provider now defaults to `gemini-embedding-2` (config and
  similarity constants updated to match).

- [pykissembed 0.2.13](https://test.pypi.org/project/pykissembed/0.2.13/)
- [pykissembed-cloud 0.2.13](https://test.pypi.org/project/pykissembed-cloud/0.2.13/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.2.12...v0.2.13)

# v0.2.12 release notes

Changes since `v0.2.11`:

- Checks in a mixed run now show as passed instead of skipped. 0.2.11
  deselected them, and VS Code's test tree shows deselected tests as skipped.
  They still do not run: no fixtures are set up and no embeddings are
  computed, so a green check from a mixed run is not a real result. Selecting
  only checks, `--pykissembed-all`, `-m <marker>` and ini `testpaths` entries
  that point at the checks still run them for real.

- [pykissembed 0.2.12](https://test.pypi.org/project/pykissembed/0.2.12/)
- [pykissembed-cloud 0.2.12](https://test.pypi.org/project/pykissembed-cloud/0.2.12/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.2.11...v0.2.12)

# v0.2.11 release notes

Changes since `v0.2.10`:

- Running the root of VS Code's test tree no longer runs pykissembed's checks.
  The tree still lists them, so "run all" passed their test IDs along with the
  project's own tests. A run that mixes project tests with checks now skips
  the checks. Selecting only checks (the checks folder or a single check)
  still runs them, and so do `--pykissembed-all`, `-m <marker>` and ini
  `testpaths` entries that point at the checks.

- [pykissembed 0.2.11](https://test.pypi.org/project/pykissembed/0.2.11/)
- [pykissembed-cloud 0.2.11](https://test.pypi.org/project/pykissembed-cloud/0.2.11/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.2.10...v0.2.11)

# v0.2.10 release notes

Changes since `v0.2.9`:

- Stop pykissembed's checks from running with a consumer's `tests` folder in
  VS Code. `pykissembed init` used to set Test Explorer's pytest args to
  `["tests", "--pykissembed-all"]`, so running `tests` also ran the full check
  set. It now writes plain `["tests"]`. The checks still show up in the test
  tree, but they run only when you select them, run `pykissembed check`, or
  pass `--pykissembed-all`. Re-run `pykissembed init` to migrate settings that
  an older version generated; values you edited by hand are left alone.
- Add `pykissembed docfix`, a guarded NumPy docstring fixer. It repairs
  sections and entries deterministically from facts it reads out of the AST,
  without changing code, and writes files atomically. It supports reports,
  diffs, check mode, symbol filters and dirty-tree protection, and can
  optionally draft text through OpenRouter and grade it with Jev.
- Type the locked envelope context managers as generators, and assert that
  malformed or out-of-range Jev scores emit "ungraded" warnings.
- Refresh locked dependencies (google-genai 2.28.0, openai 3.24.0).

- [pykissembed 0.2.10](https://test.pypi.org/project/pykissembed/0.2.10/)
- [pykissembed-cloud 0.2.10](https://test.pypi.org/project/pykissembed-cloud/0.2.10/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.2.9...v0.2.10)

# v0.2.9 release notes

Changes since `v0.2.8`:

- Tolerate start-up noise in tool output. `test_no_lint_or_type_errors` and
  the docstring-format check now decode ruff/pyright JSON starting at the
  first line that begins a valid document. Warnings printed to stdout ahead of
  it (for example `[cuml.accel] Warning: ...` from an environment that loads
  `cuml.accel`) no longer crash the lint gate with `JSONDecodeError`, and no
  longer make the docstring-format gate pass silently by discarding the output.

- [pykissembed 0.2.9](https://test.pypi.org/project/pykissembed/0.2.9/)
- [pykissembed-cloud 0.2.9](https://test.pypi.org/project/pykissembed-cloud/0.2.9/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.2.8...v0.2.9)

# v0.2.8 release notes

Changes since `v0.2.7`:

- Fix GPU PCA under `cuml.accel`. That mode (and
  `cuml.set_global_output_type("numpy")`) makes cuML return host NumPy arrays
  from `transform()` and `explained_variance_ratio_`, which overrides the
  estimator's own `output_type` and broke the CuPy operations that consume
  them (`TypeError: cuML transform() must return a sliceable CuPy array`).
  PCA fit, variance read and transform now pin cuML's output type to CuPy with
  `cuml.using_output_type("cupy")`.
- Refresh locked package versions.

- [pykissembed 0.2.8](https://test.pypi.org/project/pykissembed/0.2.8/)
- [pykissembed-cloud 0.2.8](https://test.pypi.org/project/pykissembed-cloud/0.2.8/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.2.7...v0.2.8)

# v0.2.7 release notes

Changes since `v0.2.6`:

- Fix GPU PCA on wide inputs (more features than samples). cuML
  `IncrementalPCA` reports `explained_variance_ratio_` as a host NumPy array,
  and `cupy.cumsum` rejected it with a `TypeError`. The ratio is now moved to
  the device before the cumulative sum, so it works for both PCA variants.
- When Combined embeddings cannot be built because member caches are
  incomplete, the hint now also names the bulk command
  `uv run pykissembed populate-embeddings --provider all`.

- [pykissembed 0.2.7](https://test.pypi.org/project/pykissembed/0.2.7/)
- [pykissembed-cloud 0.2.7](https://test.pypi.org/project/pykissembed-cloud/0.2.7/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.2.6...v0.2.7)

# v0.2.6 release notes

Changes since `v0.2.5`:

- Add two Jev-backed audits, `jev_docstring_audit` and `jev_comment_audit`.
  They grade docstrings and inline comments through the OpenRouter Decisions
  API (`typesafe/jev-1.14`) and cache valid responses in
  `jev_cache.sqlite3` in the baseline directory. Both run with the other
  consumer checks under the `jev` marker. Without `OPENROUTER_API_KEY` they
  grade cached responses only and skip cache misses.
- Add a `gpu` extra that installs `cuml-cu13==26.8.*` for CUDA 13
  acceleration. cuML is published on `https://pypi.nvidia.com`, so consumers
  must add that index themselves.
- Fix comment density so every docstring line is left out of the code-line
  count. Before this fix, adding a docstring section lowered a file's density.
- Skip hidden directories such as `.claude/` and `.kilo/` worktrees when
  scanning source and when running the no-suppressions check.
- Keep the Gemini client alive between embedding requests. Previously,
  garbage collection closed its HTTP transport and later requests failed.
- Share one classifier for timeout, 429 and 5xx retry decisions between the
  Jev and Voyage transports.

**Behavior change:** projects that set `OPENROUTER_API_KEY` for the cloud
providers will now also send function and class source to the Jev audits on
their next test run. A symbol that scores below the baseline threshold fails
the run. To skip both audits, run `pytest -m "not jev"`.

The core `numpy` requirement changed from `>=1.26` to `<2.5` so that it stays
compatible with cuML.

- [pykissembed 0.2.6](https://test.pypi.org/project/pykissembed/0.2.6/)
- [pykissembed-cloud 0.2.6](https://test.pypi.org/project/pykissembed-cloud/0.2.6/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.2.5...v0.2.6)

# v0.2.5 release notes

Changes since `v0.2.4`:

- **Behavior change:** `cached_only` now defaults to `false`. Similarity
  checks populate missing embeddings through every configured provider's API
  while tests run. Pass `--cached-only` or set `cached_only = true` in
  `[tool.pykissembed]` to keep code-derived data off cloud providers.
- Tighten type safety and error handling across checks, CLI, plugin, and
  embedding/similarity modules.

Projects that relied on the implicit cache-only default and have provider API
keys configured will now make provider calls on their next test run.

- [pykissembed 0.2.5](https://test.pypi.org/project/pykissembed/0.2.5/)
- [pykissembed-cloud 0.2.5](https://test.pypi.org/project/pykissembed-cloud/0.2.5/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.2.4...v0.2.5)

# v0.2.4 release notes

Changes since `v0.2.3`:

- Extend the strict no-suppressions gate to detect checker-specific ignore
  directives for Ruff, Pyright, ty, and mypy.
- Preserve token-aware scanning so directive-like text in strings and
  docstrings remains allowed.
- Report checker-specific violation kinds and clarify the gate's failure
  message and documentation.

The stricter scan can expose existing `# ruff:ignore[...]`,
`# pyright: ignore[...]`, `# ty: ignore[...]`, and
`# mypy: ignore-errors` comments that earlier versions did not report.

- [pykissembed 0.2.4](https://test.pypi.org/project/pykissembed/0.2.4/)
- [pykissembed-cloud 0.2.4](https://test.pypi.org/project/pykissembed-cloud/0.2.4/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.2.3...v0.2.4)

# v0.2.3 release notes

Changes since `v0.2.2`:

- Fix GPU PCA for wide embedding matrices, including the combined provider.
  When samples are fewer than features, use cuML `IncrementalPCA` with a single
  batch containing every sample. Its reduced SVD avoids the feature-by-feature
  covariance allocation while retaining centered PCA, the full variance
  spectrum, and the existing variance-threshold component selection.
- Preserve the existing PCA solver for square and tall GPU inputs and the
  sklearn fallback for CPU inputs.
- Add regression coverage for solver selection, explained variance, cached
  models, unseen embeddings, rank-deficient data, and real GPU execution with
  65,536 features.
- Resolve five test-file Ruff diagnostics and update the README version example.

The wide GPU solver's storage scales with samples times features plus samples
squared. Large datasets still require memory for the input, SVD factors, and
solver workspace, but no feature-squared covariance matrix is constructed.

Validated on a 12 GB RTX 4070 with the full pykissembed combined cache
(364 samples, 37,888 features) and Speechtext combined cache (815 samples,
37,888 features). The 99% variance target selected 321 and 511 components,
respectively, matching an independent float64 CPU Gram-matrix reference.
Maximum cosine differences were below `1e-8`; both cache files were unchanged.
GPU validation used the RAPIDS Python 3.12 environment with only Python 3.14
exception syntax parenthesized in a temporary source copy.

- [pykissembed 0.2.3](https://test.pypi.org/project/pykissembed/0.2.3/)
- [pykissembed-cloud 0.2.3](https://test.pypi.org/project/pykissembed-cloud/0.2.3/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.2.2...v0.2.3)

# v0.2.2 release notes

Published to TestPyPI on 2026-09-10 from commit `b055fe4`.
Changes since `v0.2.1`:

- Add a strict, non-ratcheted no-suppressions gate to the `lint` checks. It
  detects `# type: ignore`, `# noqa`, and calls to `typing.cast` or
  `typing_extensions.cast` in consumer Python source, including standalone
  scripts outside configured source paths. Tests and common environment,
  dependency, build, VCS, and cache directories are excluded.
- Ship `py.typed` markers in both core and cloud distributions so type checkers
  can use their inline annotations. Add isolated-install typing regressions.
- Compute similarity violations using a shared similarity matrix and vectorized
  candidate filtering. Add regression coverage against reference calculations,
  including exclusions, missing embeddings, and degenerate inputs.
- Refactor embedding-cache handling and PCA helpers, and expand type annotations
  and NumPy-style documentation across the codebase.

The new no-suppressions gate can fail existing consumer projects that use the
listed directives or casts, even when their ratcheted lint baseline passes.
Review those findings when upgrading.

Both packages require Python 3.14 or newer:

- [pykissembed 0.2.2](https://test.pypi.org/project/pykissembed/0.2.2/)
- [pykissembed-cloud 0.2.2](https://test.pypi.org/project/pykissembed-cloud/0.2.2/)
- [Full comparison](https://github.com/acoustesh/pykissembed/compare/v0.2.1...v0.2.2)

Release validation passed: 255 core tests, 32 cloud tests, 12 packaging/install
checks, and metadata checks for all four distribution files. One core test was
skipped because cuML was unavailable. Five existing Ruff preview diagnostics in
test files remained at the release tag.

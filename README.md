# pykissembed

Generic Python code-quality test library — a pytest plugin that bundles lint,
type, complexity, docstring, comment density, and embedding-based similarity
checks behind a single config block.

> **Default mode is baseline-and-ratchet**, not strict zero-tolerance. A
> diagnostic at or below the baseline passes; above baseline fails; a missing
> baseline also fails until you seed it. Use `pykissembed ratchet` to lower
> baselines as you fix code.

---

## Quick start

Requires Python 3.14.

```bash
pip install pykissembed
```

Or with `uv`:

```bash
uv add pykissembed
```

Add a single `[tool.pykissembed]` block to your `pyproject.toml`:

```toml
[tool.pykissembed]
paths = ["src", "scripts", "tests"]   # directories to scan
mode = "ratchet"                       # default; alternative: "strict"
```

Then run:

```bash
pytest --pykissembed-all   # run every installed check module
pytest -m lint         # lint + type-check + no-suppressions gates
pytest -m complexity   # CC + COG + MI + line counts + docstrings
pytest -m density      # comment density
pytest -m docstring_format  # NumPy docstring format (ruff D rules)
pytest -m similarity    # embedding-based near-duplicate detection; cache-only by default
```

> **A bare `pytest` with no flag or marker does NOT run pykissembed's
> checks** (as of v0.1.9). This is deliberate: it keeps a focused
> `pytest path/to/test.py::TestFoo::test_bar` invocation from accidentally
> pulling in the whole check battery. See
> ["How check modules are collected"](#how-check-modules-are-collected)
> below for the full policy.

Seed the baselines on a clean tree (so CI doesn't fail before you've fixed
anything):

```bash
pytest --pykissembed-all --update-baselines   # write baselines = current diagnostics
git add tests/baselines && git commit -m "seed pykissembed baselines"
```

### How check modules are collected

pykissembed's pytest plugin can inject the installed `pykissembed/checks/`
directory into pytest's collection paths, so the check modules
(`code_complexity.py`, `code_similarity.py`, `comment_density.py`,
`docstring_format.py`, `lint_typecheck.py`, `no_suppressions.py`) run without
you copying test files or configuring `testpaths`. **This injection is
opt-in**, not automatic — bare `pytest` collects nothing from pykissembed.
Pick one:

- `pytest --pykissembed-all` — collect and run every check module (the
  full battery).
- `pytest -m <marker>` (`lint`, `complexity`, `density`,
  `docstring_format`, `similarity`) — a marker filter also triggers
  injection, scoped by the marker.
- `pytest <path>/pykissembed/checks/docstring_format.py::TestDocstringFormat::test_x`
  — target a specific check NodeId directly (smart-restrict): only that
  file/class/test is injected and collected.
- `pytest --collect-only` (no other filter) — also shows the full battery.
  This is the invocation shape IDE test explorers (e.g. VS Code's Python
  extension) use to populate their test tree, so pykissembed's checks
  appear there without any extra configuration. It never executes
  anything, so this is safe: running an individual discovered test still
  only runs that one test.
- Anything else (bare `pytest`, `-k` alone, `--deselect` alone) injects
  nothing from pykissembed, so your own tests run untouched.

`pykissembed init` configures VS Code's Test Explorer with plain `["tests"]`.
The checks still appear in the tree (discovery uses `--collect-only`), but
running the `tests` folder runs only your own tests. Running the tree's
root does not run them either: in a run that mixes project tests with checks,
the checks report as passed without running, so the tree stays green instead
of showing them as skipped. A green check from such a run is not a real
result. Run the checks by
selecting them in the tree, with `pykissembed check`, or with
`pytest --pykissembed-all`. Older generated values that forced
`--pykissembed-all` are migrated on the next `pykissembed init`; unrelated
custom pytest arguments are left untouched. By default, missing embeddings are
populated for all providers through their APIs while tests run. To keep
code-derived data local, pass `--cached-only` or set `cached_only = true` in
`[tool.pykissembed]`.

The `lint_typecheck.py` check runs Ruff and
[BasedPyright](https://docs.basedpyright.com/) with your project's own
settings, from `[tool.basedpyright]` or an existing `[tool.pyright]`. Use only
one of the two: with both, BasedPyright ignores them and applies its defaults.
Without a `typeCheckingMode`, it applies its `recommended` rules, which are
stricter than pyright's defaults. To keep existing findings out of the gate, run
`basedpyright --writebaseline` and commit `.basedpyright/baseline.json`. The
check reads that file but never changes it.

The `no_suppressions.py` check is a strict, non-ratcheted gate. It scans every
`.py` file below the consumer project root for `# type: ignore`, `# noqa`,
checker-specific ignore directives (`ruff`, `pyright`, `ty`, and `mypy`), calls
to `typing.cast` or `typing_extensions.cast`, and `typing.Any`, including renamed
imports and quoted annotations. It also reports the built-in `any` used as a type,
as in `x: any` or `dict[str, any]`; calling `any(...)` is fine. It excludes
`tests` and common VCS, virtual-environment, dependency, build, and tool-cache
directories.

The plugin's `pytest_collect_file` hook (registered with `tryfirst=True`)
collects these modules before pytest's default `python_files` filter can reject
them.

### Baseline-and-ratchet workflow

pykissembed uses **per-baseline ratcheting** in CI. Baselines are committed
JSON envelopes under `tests/baselines/` and the tests fail only when
diagnostics exceed them. The intended workflow:

```bash
# 1. First time on an existing codebase — seed baselines
pytest --pykissembed-all --update-baselines
git add tests/baselines && git commit -m "seed pykissembed baselines"

# 2. Day-to-day — fix code; tests only fail on REGRESSIONS
pytest --pykissembed-all   # any diagnostic above its baseline fails the build

# 3. Periodic ratchet — lower baselines as you fix issues
pykissembed ratchet  # scans tests/baselines/*.json for ratchetable data

# 4. Discover the JSON schema for a baseline type
pykissembed schema --kind complexity
```

A new file (no baseline yet) always reports as "new violation" until you
either fix the code or seed the baseline for that file. To handle large
existing codebases without breaking the build, seed everything once, then
gradually fix and ratchet downward.

### Excluding Jupyter notebooks

By default, pykissembed does **not** apply ruff, BasedPyright or similarity
checks to `.ipynb` files (notebooks typically contain exploratory code with relaxed
hygiene). To opt in:

```toml
[tool.pykissembed]
include_notebooks = true   # apply ruff, BasedPyright and similarity to .ipynb too
```

The `[tool.pykissembed]` config reference:

| Key | Default | Purpose |
|---|---|---|
| `paths` | `["src"]` | Source directories to scan |
| `mode` | `"ratchet"` | `"ratchet"` (per-baseline) or `"strict"` (zero tolerance) |
| `baseline_dir` | `"tests/baselines"` | Where committed JSON envelopes live |
| `cache_dir` | `"tests/.pykissembed_cache"` | Deprecated compatibility setting; ignored by cloud caches |
| `include_notebooks` | `false` | If true, run ruff, BasedPyright and similarity against `.ipynb` files |
| `cached_only` | `false` | If true, skip similarity checks with missing embeddings instead of calling providers |
| `wrapper_max_call_sites` | `1` | Maximum static call sites allowed for an exact pass-through wrapper |
| `wrapper_exclude` | `[]` | Glob patterns for intentional wrappers (`relative/path.py:QualifiedName`) |
| `wrapper_exempt_decorators` | `[]` | Glob patterns for decorators that mark intentional wrappers |
| `languages` | `["python"]` | Languages to measure: `"python"` and/or `"typescript"` (TypeScript and JavaScript, see below) |
| `eslint_rules` | `{}` | ESLint rule settings merged last over the shipped TSDoc and lint presets |
| `jev_require_jsdoc` | `false` | If true, the Jev docstring audit fails TypeScript/JavaScript symbols that have no JSDoc |

### TypeScript and JavaScript

Opt in with `languages`. Nothing changes for a Python-only project.

```toml
[tool.pykissembed]
paths = ["src"]
languages = ["python", "typescript"]   # .ts .tsx .mts .cts .js .jsx .mjs .cjs
```

The complexity (CC, cognitive, line counts, JSDoc coverage), comment-density,
suppression, similarity and Jev checks then also read those files. The
maintainability index stays Python-only. `.d.ts` files are skipped, and
`__tests__` directories and `*.test.*` / `*.spec.*` files count as test code.
TypeScript and Python functions are never compared with each other.

Two gates run the **pinned ESLint toolchain that pykissembed ships**
(`eslint-plugin-tsdoc`, `eslint-plugin-jsdoc`, typescript-eslint's strict
type-checked rules, ESLint Stylistic, plus `tsc --noEmit`). The project's own
ESLint config is ignored and inline `eslint-disable` comments are not honoured.
They need Node 22.22.2+ (or 24.15+); the first run installs the toolchain into
`~/.cache/pykissembed` with `npm ci --ignore-scripts`. The lint gate also needs a
`tsconfig.json` and installed `node_modules` in the project.

| Marker | Baseline | Checks |
|---|---|---|
| `docstring_format` | `tsdoc_format.json` | TSDoc syntax; JSDoc on every exported function and class |
| `lint` | `ts_lint_typecheck.json` | typescript-eslint, Stylistic and `tsc` findings |

A warning counts as much as an error, as with `eslint --max-warnings 0`. Each
file may not exceed its recorded count. `--update-baselines` rewrites `per_file`
and never touches `tolerance`, which you edit by hand to set one file's limit
above or below its recorded count:

```json
{"schema_version": "1.0", "kind": "tsdoc_format",
 "data": {"per_file": {"src/a.ts": 4}, "tolerance": {"src/legacy.ts": 40}}}
```

Every finding is written to `<kind>_report.json` beside the baseline. Change a
rule for the whole project with `eslint_rules`, for example
`eslint_rules = { "@stylistic/semi" = ["error", "never"] }`.

The suppression gate also rejects `@ts-ignore`, `@ts-expect-error`,
`@ts-nocheck`, `eslint-disable*`, `biome-ignore`, and the casts `as any`,
`as unknown as T` and `<any>x`. It has no baseline.

The Jev docstring audit grades TypeScript symbols on a TSDoc *content* rubric
(summary, `@param` meaning, `@returns`, `@throws`, side effects, accuracy; any
natural language). ESLint owns the tag format. Symbols with no JSDoc are not
audited by default: the docstring-coverage gate (every function and class,
per directory) and the TSDoc gate (exports, per file) ratchet those gaps. Set
`jev_require_jsdoc = true` for Python's rule, where a missing docstring scores
level 0 and fails, with no ratchet.

---

## Complexity tests

The complexity gate (`pytest -m complexity`) enforces:

- **Docstring coverage** — all functions, methods, and classes in configured
  paths must have docstrings. Missing docstrings are counted per-directory
  and fail if they exceed the baseline.
- **File line counts** — per-file line count vs baseline.
- **Cyclomatic complexity (CC)** — per-function CC via `radon`, fails if
  above threshold (default 15) or per-function baseline.
- **Cognitive complexity (COG)** — per-function cognitive complexity via
  `complexipy`, fails if above threshold (default 15) or per-function baseline.
- **Maintainability Index (MI)** — per-file MI via `radon`, fails if below
  threshold (default 13) or per-file baseline. Consumer directories named
  `tests` or `test` are excluded at any depth below the project root,
  including explicitly configured test directories.
- **Wrapper proliferation** — exact one-statement pass-through wrappers fail
  when their project-wide static call count is at or below
  `wrapper_max_call_sites` (default 1). Counts use the terminal call name
  (`wrapper()` and `obj.wrapper()`), so same-named callables can make this
  conservative static check under-report candidates. Exclude intentional
  adapters with `wrapper_exclude` or `wrapper_exempt_decorators`.

Baselines are stored in `tests/baselines/complexity.json` as a versioned
envelope. Update with `pytest --update-baselines`. Override a default by
editing its key directly (`cc_threshold`, `cog_threshold`, `mi_threshold`,
`max_missing_docstrings`) — the first `--update-baselines` run writes all
four with their defaults if they're not already set.

---

## Similarity tests

The similarity gate (`pytest -m similarity`) detects near-duplicate functions
using embedding providers. It supports 13 providers:

| Provider | Model | Hash type | Default pair threshold |
| --- | --- | --- | --- |
| OpenAI-Text | text-embedding-3-large | text_hash | 0.86 |
| OpenAI-AST | text-embedding-3-large | ast_hash | 0.86 |
| Codestral-Text | codestral-embed-2505 | text_hash | 0.97 |
| Codestral-AST | codestral-embed-2505 | ast_hash | 0.97 |
| Voyage-Text | voyage-code-3 | text_hash | 0.95 |
| Voyage-AST | voyage-code-3 | ast_hash | 0.95 |
| Gemini-Text | gemini-embedding-2 | text_hash | 0.90 |
| Gemini-AST | gemini-embedding-2 | ast_hash | 0.90 |
| Qwen-Text | qwen3-embedding-8b | text_hash | 0.90 |
| Qwen-AST | qwen3-embedding-8b | ast_hash | 0.90 |
| Jina-Text | jina-code-embeddings-1.5b (nl2code) | text_hash | 0.90 |
| Jina-AST | jina-code-embeddings-1.5b (code2code) | ast_hash | 0.90 |
| Combined | 14-way concatenation | text_hash | 0.88 |

The two Jina providers use **asymmetric retrieval**: each function is embedded once
as a *query* and once as a *passage*, and the score is symmetrized as
`(cos(Qi,Pj) + cos(Qj,Pi)) / 2` rather than a single-vector cosine. Jina-AST
(`code2code`) measures code-vs-code equivalence; Jina-Text (`nl2code`) measures
whether an implementation satisfies its documented intent (docstring→query,
code→passage). Set `JINA_API_KEY` in the environment or `.env`.

Each provider detects:
- **Pairwise similarity** — finds copy-paste code (similarity ≥ pair threshold)
- **Neighbor clustering** — finds functions with ≥2 similar counterparts
- **Refactor index** — combines complexity + similarity for priority ranking

Pairs flagged by the similarity checks then go to a Jev consolidation
review, which scores them from 0 to 3: keep separate, extract shared logic,
share the core workflow, or consolidate. Thin entry points that already delegate
to the same implementation score 0. A pair fails at or above
`consolidation_fail_score` in `tests/baselines/similarity.json` (default `1.0`),
and the failure explains the decision. A grade with confidence below `0.35`
only warns, at any score. A pair stays failed when Jev gives no grade, or when
it scores below the bar without a confidence, so set `OPENROUTER_API_KEY` to
review new pairs. The report lists a pair without a grade as "Ungraded" and says
why, for example a rate limit, a timeout or an answer without a usable score.

The review sends each flagged function's source and a few call sites to
OpenRouter's `perplexity/pplx-decider-v1.3:free` model. After a timeout, a
dropped connection, a rate limit, a server error or an answer without a usable
score, it asks that model up to three more times. If the model still gives no
grade, it asks `perplexity/pplx-decider-flash-v1.3:free` once. An error that a
retry cannot fix goes straight to the second model. The docstring and comment
audits do the same. A grade from either model is stored and reused. The review
sends nothing when `-m` excludes `jev`, or with `--cached-only` or
`cached_only = true`, and uses only stored decisions instead. Those decisions
live in the git-ignored `tests/baselines/jev_cache.sqlite3`, so CI needs that
cache or a key to clear a flagged pair.

### Prerequisites

Similarity uses committed compressed embeddings when they are available. A
normal test run is cache-only and never calls a provider. Install the cloud
extra and configure only the providers you explicitly intend to populate:

```bash
pip install "pykissembed[cloud]"
export OPENAI_API_KEY=sk-...
export OPENROUTER_API_KEY=sk-or-...
export VOYAGE_API_KEY=pa-...
export GOOGLE_API_KEY=...
export JINA_API_KEY=jina_...

# Explicitly populate only the selected cache
pykissembed populate-embeddings --provider openai-text
pykissembed populate-embeddings --provider openai-ast
# "all" must be requested explicitly
pykissembed populate-embeddings --provider all
```

The canonical similarity routes remain intentionally distinct:

| Variants | Service | Credential |
|---|---|---|
| `openai-*` | Native OpenAI | `OPENAI_API_KEY` |
| `codestral-*`, `qwen-*` | OpenRouter | `OPENROUTER_API_KEY` |
| `gemini-*` | Native Google | `GOOGLE_API_KEY` |
| `voyage-*` | Native Voyage | `VOYAGE_API_KEY` |
| `jina-*` | Native Jina | `JINA_API_KEY` |

Population transmits per-function code-derived data to the selected service.
Text variants send decorators, signatures, docstrings, and comments. AST
variants send the normalized full function/class implementation produced by
`ast.unparse`, including bodies, literals, decorators, and docstrings.
Jina-Text sends the docstring (or signature fallback) as its query and the full
AST-derived implementation as its passage. The retired whole-file JSONL path is
not used, but these representations still contain repository source-derived
content. Calls may incur charges. Review each provider's data-retention and
privacy policy before opting in.

Old whole-file local caches are ignored and never deleted automatically. If
you have verified that you no longer need them, remove them manually with an
interactive command such as:

```bash
rm -i tests/.pykissembed_cache/local-*.jsonl
```

### Running similarity tests

```bash
# Populate missing embeddings for all providers, then run the checks
pytest -m similarity

# Use only cached embeddings — skip if any are missing (no API calls)
pytest -m similarity --cached-only

# Override a `cached_only = true` config and populate missing cloud embeddings
pytest -m similarity --allow-cloud-embeddings

pytest -m similarity --update-baselines
```

Auto-population for all providers is the default. To make cache-only a
persistent project choice, set:

```toml
[tool.pykissembed]
cached_only = true
```

`--cached-only` always prevents provider calls. Passing it together with
`--allow-cloud-embeddings` is an error. In cache-only mode, an absent embedding
skips the affected check with an exact pre-warm command.

### Similarity infrastructure

The `pykissembed.similarity` sub-package provides:

| Module | Purpose |
| --- | --- |
| `types.py` | `FunctionInfo` dataclass, `PCAModel` protocol |
| `constants.py` | Config-driven path resolution |
| `storage.py` | `EmbeddingRegistry`, compressed embedding cache, baselines I/O |
| `ast_helpers.py` | Function extraction from Python AST |
| `complexity.py` | CC/COG complexity map loaders |
| `embeddings.py` | API clients (OpenAI, Codestral, Voyage, Gemini, Qwen, Jina) with retry |
| `pca.py` | PCA dimensionality reduction (GPU/CuPy with a CPU fallback) |
| `refactor_index.py` | Refactor index: `0.25*CC + 0.15*COG + 0.6*similarity_index` |
| `file_split.py` | File split proposal via PCA + k-means clustering |
| `checks.py` | Unified similarity check workflow |
| `populate_embeddings.py` | CLI to fetch missing embeddings from APIs |

---

## Testing

This repo is configured to work out of the box with the **VS Code Testing
panel**. Open the workspace, install the recommended extensions
(`ms-python.pytest`, `ms-python.python`, `charliermarsh.ruff`,
`tamasfe.even-better-toml`), and the test tree appears in the left sidebar.

### Test discovery

| Package | Command |
| --- | --- |
| `pykissembed` (core) | `uv run pytest -m "not live and not slow"` |
| `pykissembed_cloud` | `uv run pytest -m "not live"` |

The panel respects the `[tool.pytest.ini_options]` block in each
`pyproject.toml`. **Live network tests are
skipped by default.** To opt in:

```bash
# Run cloud smoke calls against fixed synthetic strings
uv run pytest -m "live and smoke"
```

### Running / debugging a single test

Right-click any test in the Testing panel → **Run Test** or **Debug
Test**. The debug configurations in `.vscode/launch.json` set the right
`cwd` per package automatically.

### Markers

| Marker | Meaning |
| --- | --- |
| `live` | Network calls — skipped by default. |
| `smoke` | Fast subset of `live`; suitable for CI fast-gate (`-m "live and smoke"`). |
| `lint`, `complexity`, `density`, `docstring_format`, `similarity`, `experimental` | Project-specific gates provided by the pykissembed pytest plugin. |

---

## Install extras

The core package ships lint, type-check, complexity, docstring, comment
density, and the full similarity infrastructure (PCA, refactor index, file
split). Embedding providers and GPU support are opt-in via extras:

| Extras | Command | What you get |
| --- | --- | --- |
| *(none)* | `uv add pykissembed` | Core checks and cached similarity; no provider entry points or cloud clients |
| `cloud` | `uv add "pykissembed[cloud]"` | Adds `openai`, `gemini`, `qwen` (OpenRouter) and `jina` (native) providers |
| `all` | `uv add "pykissembed[all]"` | Compatibility alias for `cloud` |
| `gpu` | `uv add "pykissembed[gpu]"` | Adds CuPy for CUDA 13 GPU PCA |

### GPU extra requirements

The `gpu` extra installs CuPy for CUDA 13 (`cupy-cuda13x[ctk]`), together with
the CUDA libraries it needs from PyPI. You don't need a CUDA toolkit, but you
do need the NVIDIA driver:

- an NVIDIA GPU with compute capability 7.5 or higher (Turing or newer;
  CUDA 13 dropped Maxwell, Pascal and Volta);
- Linux, or Windows 11 through WSL2;
- an NVIDIA driver version 580.65.06 or newer, for CUDA 13;
- on WSL2: the driver on the Windows host only, never a Linux driver inside
  WSL.

If you also install a CUDA toolkit for other work, follow NVIDIA's
[post-installation actions](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/#post-installation-actions);
pykissembed doesn't use it. Check that the GPU path works with:

```bash
uv run python -c "import cupy as cp; cp.linalg.svd(cp.ones((2, 2))); print('GPU PCA ready')"
```

If CuPy is missing or finds no usable CUDA device, PCA falls back to the CPU
and warns at run time. macOS has no CUDA support, so there the `gpu` extra
installs nothing and PCA always runs on the CPU, without the warning.

### CUDA 13 development environment

In this repository's Python 3.14.6 environment, the `gpu` extra is already
declared. Install all dependency groups and extras with:

```bash
uv sync --all-groups --upgrade --all-extras
.venv/bin/python -c "import cupy as cp; cp.linalg.svd(cp.ones((2, 2))); print('GPU PCA ready')"
```

### Installing from TestPyPI (current release channel)

Until `pykissembed` reaches production PyPI, add TestPyPI as an explicit
index in your consumer project's `pyproject.toml`:

```toml
[[tool.uv.index]]
name = "testpypi"
url = "https://test.pypi.org/simple/"
explicit = true

[tool.uv.sources]
pykissembed = { index = "testpypi" }
pykissembed-cloud = { index = "testpypi" }
```

Then:

```bash
uv add "pykissembed[all]"
uv lock --upgrade-package pykissembed --upgrade-package pykissembed-cloud
uv sync
uv run pykissembed --version    # should show 0.4.1
```

After installing, configure a provider and run the suite. Missing embeddings
remain offline by default; population is an explicit pre-warming step:

```bash
# Entry-point openai/gemini/qwen providers use OpenRouter; fixed similarity
# variants preserve their documented native/OpenRouter credentials.
export OPENROUTER_API_KEY=sk-or-...
export JINA_API_KEY=jina_...
# ... or drop the keys into a .env file at the project root

# Explicitly pre-warm canonical text/AST caches
pykissembed populate-embeddings --provider qwen-text
pykissembed populate-embeddings --provider jina-ast
pytest -m similarity
```

---

## CLI

```text
pykissembed check                          # run the same gate pytest runs
pykissembed ratchet                        # lower baselines; refuse to raise
pykissembed providers list                 # show installed embedding providers
pykissembed populate-embeddings --provider NAME
pykissembed type-review --json REPORT.json # iterative type-fix helper
pykissembed init                           # (opt-in) scaffold [tool.pykissembed] and sync .vscode/settings.json
```

---

## Custom providers

Implement the `Provider` Protocol and register via the `pykissembed.providers`
entry-point group — no patching pykissembed required:

```toml
# in your library's pyproject.toml
[project.entry-points.pykissembed.providers]
my_embedder = "my_pkg.providers:MyProvider"
```

```python
# my_pkg/providers.py
from collections.abc import Sequence


class MyProvider:
    name = "my_embedder"
    model_id = "my-model-v1"
    schema_version = "1"
    max_tokens = 512
    batch_size = 32

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def is_configured(self) -> bool:
        return True
```

---

## Design notes

- **Baseline-and-ratchet default** — strict zero-tolerance can't run "out of
  the box" on any real codebase without forcing a "fix every diagnostic" PR.
- **Versioned baseline envelope** — every baseline JSON file is wrapped in
  `{"schema_version": "1.0", "kind": "...", "data": {...}}` and validated
  against `pykissembed/schemas/baselines.v1.json` on load. Concurrent
  `--update-baselines` runs against the same file (e.g. under pytest-xdist's
  `-n auto`, where several check tests can write the same baseline from
  different worker processes) are serialized via a per-file lock
  (`<baseline>.json.lock`, gitignored) so writes don't clobber each other.
- **Embedding cache keys** — `provider.name|model_id|schema_version|content_hash`.
  Mandatory `schema_version` prevents silent cache corruption.
- **Sync provider Protocol** — providers are tiny CPU/IO wrappers.
- **No telemetry.** Core checks and cached similarity run offline. Explicit
  embedding population transmits code-derived inputs to the selected provider.
- **No local model runtime** — core retains NumPy, SciPy/scikit-learn, and
  tiktoken for current similarity/PCA/truncation semantics, while provider
  clients live in the optional `pykissembed-cloud` subpackage. Torch and the
  Hugging Face model stack are not installed.

---

## Releasing to TestPyPI

For maintainers. A release is one annotated git tag. Pushing a `v*.*.*` tag
runs two workflows: `publish-testpypi.yml` publishes `pykissembed` and
`publish-testpypi-cloud.yml` publishes `pykissembed-cloud`. Neither
`pyproject.toml` holds a version: hatch-vcs reads it from the tag, so both
packages always release with the same version.

The workflows upload with the `TESTPYPI_TOKEN` repository secret, in the
`testpypi` and `testpypi-cloud` environments. See the header of
`publish-testpypi.yml` for how to create the token.

1. **Start from a green `main`.** Check that the working tree is clean, that
   `main` matches `origin/main`, and that CI passes on its last commit:

   ```bash
   git switch main && git pull --ff-only
   git status --short                  # should print nothing
   gh run list --branch main --limit 3
   ```

2. **Pick the version.** Follow semantic versioning from the last tag
   (`git describe --tags --abbrev=0`): a patch release for fixes only, a
   minor release for new features or breaking changes while the version is
   below 1.0. A tag such as `v0.5.0-rc1` also publishes, as the pre-release
   `0.5.0rc1`.

3. **Write the release notes.** Add a section at the top of
   `RELEASE_NOTES.md`, in the same shape as the ones below it: a
   `# vX.Y.Z release notes` heading, `` Changes since `vPREVIOUS`: ``, one
   bullet per user-visible change, then links to both TestPyPI pages and
   the GitHub comparison. Also change the `# should show X.Y.Z` comment in
   [Installing from TestPyPI](#installing-from-testpypi-current-release-channel).

4. **Commit and tag.**

   ```bash
   git add RELEASE_NOTES.md README.md
   git commit -m "chore: release vX.Y.Z"
   git tag -a vX.Y.Z -m "vX.Y.Z"
   ```

5. **Build locally (optional).** This confirms that hatch-vcs reads the new
   tag. Every file name should show `X.Y.Z`. A `.dev` version means the tag
   is missing or not on `HEAD`.

   ```bash
   uv build -o /tmp/pykissembed-dist .
   uv build -o /tmp/pykissembed-dist pykissembed_cloud
   ls /tmp/pykissembed-dist
   ```

6. **Push the commit, then the tag.** Pushing the tag starts both publish
   workflows.

   ```bash
   git push origin main
   git push origin vX.Y.Z
   ```

7. **Watch the workflows and check TestPyPI.**

   ```bash
   gh run list --limit 4               # the two publish-testpypi runs
   gh run watch <run-id> --exit-status
   curl -s https://test.pypi.org/pypi/pykissembed/X.Y.Z/json | head -c 300
   curl -s https://test.pypi.org/pypi/pykissembed-cloud/X.Y.Z/json | head -c 300
   ```

   The releases then appear at
   `https://test.pypi.org/project/pykissembed/X.Y.Z/` and
   `https://test.pypi.org/project/pykissembed-cloud/X.Y.Z/`.

**If a publish fails,** fix the cause (often an expired token) and rerun
the workflow on the tag, not on `main`. Once `main` has moved past the tag,
a build from it gets a `.dev` version with a local `+g<hash>` suffix, which
TestPyPI rejects.

```bash
gh workflow run publish-testpypi.yml --ref vX.Y.Z
gh workflow run publish-testpypi-cloud.yml --ref vX.Y.Z
```

TestPyPI never accepts the same file name twice, even after you delete the
release, so an uploaded version cannot be replaced. The workflows use
`skip-existing`, so re-pushing a tag leaves it as it is. To ship a
correction, release the next patch version.

---


## License

MIT.

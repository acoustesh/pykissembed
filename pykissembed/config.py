"""Load ``[tool.pykissembed]`` configuration from ``pyproject.toml``.

pykissembed follows a layered configuration model (per advisor recommendation):

1. ``[tool.pykissembed]`` block in ``pyproject.toml`` (explicit, wins)
2. Auto-detection from common layout conventions
3. Failure: ambiguous or missing → raise so users get a clear error
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from pykissembed._typed_json import is_json_list, is_json_object

# Source suffixes each opt-in language adds to every gate's file discovery.
LANGUAGE_SUFFIXES: dict[str, frozenset[str]] = {
    "python": frozenset({".py"}),
    "typescript": frozenset({".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs"}),
}


@dataclass(frozen=True, slots=True)
class PyqtestConfig:
    """Resolved pykissembed configuration.

    Attributes
    ----------
    paths
        Source directories to scan (relative to ``root``).
    mode
        ``"ratchet"`` (default) or ``"strict"``.
    baseline_dir
        Directory for committed baselines (relative to ``root``). Defaults
        to ``tests/baselines``.
    cache_dir
        Deprecated compatibility setting retained for parsing only. Cloud
        similarity caches use the committed baseline directory instead.
    include_notebooks
        Whether to apply ruff and similarity checks to ``.ipynb`` files.
        Defaults to ``False`` — notebooks are typically exploratory.
    cached_only
        Whether similarity checks should use only cached embeddings. Defaults
        to ``False`` so missing embeddings are populated through every
        configured provider's API; set ``True`` (or pass ``--cached-only``) to
        keep source-derived representations off cloud providers.
    wrapper_max_call_sites
        Maximum project-wide static call-site count allowed for an exact
        pass-through wrapper. Defaults to ``1``.
    wrapper_exclude
        Glob patterns for intentional wrapper identifiers in the form
        ``relative/path.py:QualifiedName``.
    wrapper_exempt_decorators
        Glob patterns for decorator names that mark intentional wrappers.
    languages
        Languages the gates measure: ``"python"`` (default) and/or
        ``"typescript"`` (TypeScript and JavaScript files).
    eslint_rules
        ESLint rule settings merged last over the shipped TSDoc and lint
        presets, e.g. ``{"@stylistic/semi" = ["error", "never"]}``.
    jev_require_jsdoc
        Whether the Jev docstring audit fails TypeScript/JavaScript symbols
        that have no JSDoc, as it does for Python symbols without a
        docstring. Defaults to ``False``: the audit grades only the JSDoc
        that exists, and the docstring-coverage and TSDoc gates ratchet
        the gaps.
    root
        Project root (parent directory of ``pyproject.toml``).
    """

    paths: list[str] = field(default_factory=lambda: ["src"])
    mode: str = "ratchet"
    baseline_dir: str = "tests/baselines"
    cache_dir: str = "tests/.pykissembed_cache"
    include_notebooks: bool = False
    cached_only: bool = False
    wrapper_max_call_sites: int = 1
    wrapper_exclude: list[str] = field(default_factory=list)
    wrapper_exempt_decorators: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=lambda: ["python"])
    eslint_rules: dict[str, object] = field(default_factory=dict)
    jev_require_jsdoc: bool = False
    root: Path = field(default_factory=Path.cwd)

    @property
    def source_suffixes(self) -> frozenset[str]:
        """File suffixes of every configured language.

        Returns
        -------
        frozenset[str]
            Union of :data:`LANGUAGE_SUFFIXES` over ``self.languages``.
        """
        return frozenset[str]().union(*(LANGUAGE_SUFFIXES[language] for language in self.languages))

    @property
    def baseline_path(self) -> Path:
        """Absolute path to the committed baselines directory.

        Returns
        -------
        Path
            Absolute path to the committed baselines directory.
        """
        return self.root / self.baseline_dir

    @property
    def cache_path(self) -> Path:
        """Deprecated compatibility cache path.

        The path is no longer used by the cloud similarity pipeline, but the
        property remains available for consumers written against v0.1.

        Returns
        -------
        Path
            Deprecated compatibility cache path.
        """
        return self.root / self.cache_dir

    def resolved_paths(self) -> list[Path]:
        """Return ``self.paths`` as absolute Path objects.

        Returns
        -------
        list[Path]
            Each entry in ``self.paths`` joined onto ``self.root``.
        """
        return [self.root / p for p in self.paths]


def _read_toml(path: Path) -> dict[str, object]:
    """Read a TOML file and return its contents as a dict.

    Parameters
    ----------
    path : Path
        TOML file to read.

    Returns
    -------
    dict[str, object]
        Parsed TOML contents, or an empty dict if the file is missing.
    """
    if not path.exists():
        return {}
    with path.open("rb") as f:
        return dict[str, object](tomllib.load(f))


def _coerce_str_list(value: object, *, key: str) -> list[str]:
    """Coerce a TOML value into a ``list[str]``.

    Parameters
    ----------
    value : object
        Raw TOML value to coerce.
    key : str
        Config key name used in error messages.

    Returns
    -------
    list[str]
        ``value`` if already a list of strings, ``[value]`` if a single
        string, ``[]`` otherwise.

    Raises
    ------
    TypeError
        If ``value`` is a list containing non-string items.
    """
    if isinstance(value, str):
        return [value]
    if is_json_list(value):
        result: list[str] = []
        for item in value:
            if not isinstance(item, str):
                msg = f"[tool.pykissembed] {key!r} must be list[str], got list containing {type(item).__name__}"
                raise TypeError(msg)
            result.append(item)
        return result
    return []


def _require_str_list(value: object, *, key: str) -> list[str]:
    """Validate a TOML list containing only strings.

    Parameters
    ----------
    value : object
        Raw TOML value to validate.
    key : str
        Config key name used in error messages.

    Returns
    -------
    list[str]
        A copy of *value* when it is a list of strings.

    Raises
    ------
    TypeError
        If *value* is not a list of strings.
    """
    if not is_json_list(value):
        msg = f"[tool.pykissembed] {key!r} must be list[str]"
        raise TypeError(msg)
    return _coerce_str_list(value, key=key)


def _require_nonnegative_int(value: object, *, key: str) -> int:
    """Validate a non-negative integer TOML value.

    Parameters
    ----------
    value : object
        Raw TOML value to validate; booleans are rejected.
    key : str
        Config key name used in error messages.

    Returns
    -------
    int
        The validated integer.

    Raises
    ------
    TypeError
        If *value* is not a non-negative integer.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = f"[tool.pykissembed] {key!r} must be a non-negative integer"
        raise TypeError(msg)
    return value


def _require_bool(value: object, *, key: str) -> bool:
    """Validate an explicit TOML boolean.

    Parameters
    ----------
    value : object
        Raw TOML value to validate.
    key : str
        Config key name used in error messages.

    Returns
    -------
    bool
        The validated boolean.

    Raises
    ------
    TypeError
        If *value* is not a boolean.
    """
    if not isinstance(value, bool):
        msg = f"[tool.pykissembed] {key!r} must be a boolean"
        raise TypeError(msg)
    return value


def _require_languages(value: object) -> list[str]:
    """Validate the ``languages`` setting against the supported languages.

    Parameters
    ----------
    value : object
        Raw TOML value.

    Returns
    -------
    list[str]
        The configured languages.

    Raises
    ------
    ValueError
        If a language is unknown or none is given. A typo must not silently
        switch a language's gates off.
    """
    languages = _require_str_list(value, key="languages")
    unknown = sorted(set(languages) - LANGUAGE_SUFFIXES.keys())
    if unknown or not languages:
        msg = (
            f"[tool.pykissembed] 'languages' must be a non-empty subset of "
            f"{sorted(LANGUAGE_SUFFIXES)}; unknown: {unknown}"
        )
        raise ValueError(msg)
    return languages


def _require_table(value: object, *, key: str) -> dict[str, object]:
    """Validate a TOML table with string keys.

    Parameters
    ----------
    value : object
        Raw TOML value.
    key : str
        Config key name used in error messages.

    Returns
    -------
    dict[str, object]
        A copy of *value*.

    Raises
    ------
    TypeError
        If *value* is not a table.
    """
    if not is_json_object(value):
        msg = f"[tool.pykissembed] {key!r} must be a table"
        raise TypeError(msg)
    return dict(value)


def load_config(start: Path | None = None) -> PyqtestConfig:
    """Resolve pykissembed configuration.

    Walks up from ``start`` (default: cwd) looking for a ``pyproject.toml``
    that contains a ``[tool.pykissembed]`` block. Falls back to auto-detection
    of a ``src/`` directory if no block is found.

    Parameters
    ----------
    start
        Directory to start the upward search from. Defaults to ``Path.cwd()``.

    Returns
    -------
    PyqtestConfig
        Frozen configuration dataclass.

    Notes
    -----
    If no ``pyproject.toml`` is found and auto-detection fails, the lookup
    raises ``FileNotFoundError``.
    """
    cursor = (start or Path.cwd()).resolve()
    root = cursor
    pyproject: Path | None = None
    while True:
        candidate = cursor / "pyproject.toml"
        if candidate.is_file():
            pyproject = candidate
            root = cursor
            break
        # `Path("/").parent == Path("/")` (and likewise for a Windows drive
        # root) — this is the portable way to detect "walked past the
        # filesystem root" without special-casing POSIX vs. Windows roots.
        if cursor.parent == cursor:
            break
        cursor = cursor.parent

    if pyproject is None:
        # No pyproject.toml — try auto-detection in cwd
        return _auto_detect(Path.cwd())

    data = _read_toml(pyproject)
    tools = data.get("tool")
    raw_section = tools.get("pykissembed") if is_json_object(tools) else None
    section: dict[str, object] = raw_section if is_json_object(raw_section) else {}

    paths = _coerce_str_list(section.get("paths", ["src"]), key="paths")
    mode_raw = section.get("mode", "ratchet")
    mode = str(mode_raw) if isinstance(mode_raw, str) else "ratchet"
    # Deliberate exception to this module's stated "ambiguous/missing
    # config raises" policy: an invalid `mode` value (e.g. a typo) falls
    # back to the safer "ratchet" default instead of raising, so a
    # config typo degrades to a slightly-too-lenient gate rather than
    # breaking every consumer's CI outright.
    if mode not in {"ratchet", "strict"}:
        mode = "ratchet"
    baseline_dir = str(section.get("baseline_dir", "tests/baselines"))
    cache_dir = str(section.get("cache_dir", "tests/.pykissembed_cache"))
    include_notebooks_raw = section.get("include_notebooks", False)
    include_notebooks = bool(include_notebooks_raw)
    cached_only = _require_bool(section.get("cached_only", False), key="cached_only")
    wrapper_max_call_sites = _require_nonnegative_int(
        section.get("wrapper_max_call_sites", 1),
        key="wrapper_max_call_sites",
    )
    wrapper_exclude = _require_str_list(
        section.get("wrapper_exclude", []),
        key="wrapper_exclude",
    )
    wrapper_exempt_decorators = _require_str_list(
        section.get("wrapper_exempt_decorators", []),
        key="wrapper_exempt_decorators",
    )

    languages = _require_languages(section.get("languages", ["python"]))
    eslint_rules = _require_table(section.get("eslint_rules", {}), key="eslint_rules")
    jev_require_jsdoc = _require_bool(
        section.get("jev_require_jsdoc", False), key="jev_require_jsdoc"
    )

    return PyqtestConfig(
        paths=paths or ["src"],
        mode=mode,
        baseline_dir=baseline_dir,
        cache_dir=cache_dir,
        include_notebooks=include_notebooks,
        cached_only=cached_only,
        wrapper_max_call_sites=wrapper_max_call_sites,
        wrapper_exclude=wrapper_exclude,
        wrapper_exempt_decorators=wrapper_exempt_decorators,
        languages=languages,
        eslint_rules=eslint_rules,
        jev_require_jsdoc=jev_require_jsdoc,
        root=root,
    )


def _auto_detect(root: Path) -> PyqtestConfig:
    """Auto-detect a project layout when no ``pyproject.toml`` is present.

    Parameters
    ----------
    root : Path
        Project root to auto-detect a layout for.

    Returns
    -------
    PyqtestConfig
        A default config whose ``paths`` is ``["src"]`` if ``src/`` exists,
        else ``["scripts"]`` if ``scripts/`` exists, else ``["."]`` if *root*
        holds any top-level ``.py`` file, else ``["src"]``. ``mode`` comes
        from ``PYKISSEMBED_MODE`` (default ``"ratchet"``).
    """
    if (root / "src").is_dir():
        paths = ["src"]
    elif (root / "scripts").is_dir():
        paths = ["scripts"]
    elif any(root.glob("*.py")):
        paths = ["."]
    else:
        paths = ["src"]
    return PyqtestConfig(
        paths=paths,
        mode=os.environ.get("PYKISSEMBED_MODE", "ratchet"),
        baseline_dir="tests/baselines",
        cache_dir="tests/.pykissembed_cache",
        include_notebooks=False,
        cached_only=False,
        root=root,
    )


# Keyed by cwd, not a single value: tests chdir into fixture repos and each
# needs its own cached config, or one fixture's [tool.pykissembed] settings
# leak into the next test that runs from a different directory.
_CONFIG_CACHE: dict[str, PyqtestConfig] = {}


def get_config() -> PyqtestConfig:
    """Return the cached pykissembed configuration.

    Uses :func:`load_config` on first call and caches the result in
    ``_CONFIG_CACHE`` for subsequent calls within the same process.

    Returns
    -------
    PyqtestConfig
        The configuration for the current working directory, loaded
        fresh on first call per cwd and cached thereafter.
    """
    # Keyed by cwd (not a single module-level singleton) because tests that
    # chdir into fixture repos need their own independent cached config —
    # a single shared cache would leak one fixture's [tool.pykissembed]
    # settings into the next test that runs from a different directory.
    key = str(Path.cwd())
    if key not in _CONFIG_CACHE:
        _CONFIG_CACHE[key] = load_config()
    return _CONFIG_CACHE[key]


def reset_config_cache() -> None:
    """Clear the per-cwd config cache (used by tests)."""
    _CONFIG_CACHE.clear()

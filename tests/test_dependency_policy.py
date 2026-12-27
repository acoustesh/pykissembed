"""Dependency-policy tests for cloud embeddings and optional GPU support."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path
from typing import NotRequired, Required, TypedDict, TypeGuard

import pytest

from pykissembed._typed_json import is_json_list, is_json_object

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = (
    REPO_ROOT / "pyproject.toml",
    REPO_ROOT / "pykissembed_cloud" / "pyproject.toml",
)
LOCKFILES = (
    REPO_ROOT / "uv.lock",
    REPO_ROOT / "pykissembed_cloud" / "uv.lock",
)
PRODUCTION_ROOTS = (
    REPO_ROOT / "pykissembed",
    REPO_ROOT / "pykissembed_cloud" / "pykissembed_cloud",
)
FORBIDDEN_PACKAGES = frozenset(
    {
        "hf-xet",
        "huggingface-hub",
        "pandas",
        "safetensors",
        "sentence-transformers",
        "tokenizers",
        "torch",
        "transformers",
        "triton",
        "voyageai",
    },
)
FORBIDDEN_PREFIXES = ("cuda-", "nvidia-")


class _Requirement(TypedDict):
    """One dependency entry of a locked package."""

    name: str
    extra: NotRequired[list[str]]


# The functional form is needed for the hyphenated uv.lock keys.
_LockedPackage = TypedDict(
    "_LockedPackage",
    {
        "name": Required[str],
        "dependencies": list[_Requirement],
        "optional-dependencies": dict[str, list[_Requirement]],
        "dev-dependencies": dict[str, list[_Requirement]],
    },
    total=False,
)


def _is_string_list(value: object) -> TypeGuard[list[str]]:
    return is_json_list(value) and all(isinstance(item, str) for item in value)


def _is_requirement_list(value: object) -> TypeGuard[list[_Requirement]]:
    return is_json_list(value) and all(
        is_json_object(item)
        and isinstance(item.get("name"), str)
        and _is_string_list(item.get("extra", []))
        for item in value
    )


def _is_locked_package(value: object) -> TypeGuard[_LockedPackage]:
    if not is_json_object(value):
        return False
    groups = [value.get(key, {}) for key in ("optional-dependencies", "dev-dependencies")]
    return (
        isinstance(value.get("name"), str)
        and _is_requirement_list(value.get("dependencies", []))
        and all(
            is_json_object(group) and all(map(_is_requirement_list, group.values()))
            for group in groups
        )
    )


def _string_lists(table: object) -> list[str]:
    """Join the string lists that are the values of a TOML *table*.

    Returns
    -------
    list[str]
        Every string, in table order.
    """
    assert is_json_object(table)
    strings: list[str] = []
    for values in table.values():
        assert _is_string_list(values)
        strings.extend(values)
    return strings


def _canonical_dependency_name(requirement: str) -> str:
    """Return the normalized distribution name at the start of *requirement*.

    Returns
    -------
    str
        Canonical lowercase distribution name.

    Raises
    ------
    ValueError
        If *requirement* does not start with a distribution name.
    """
    match = re.match(r"[A-Za-z0-9_.-]+", requirement)
    if match is None:  # pragma: no cover - manifests contain valid requirements
        msg = f"Invalid dependency requirement: {requirement!r}"
        raise ValueError(msg)
    return match.group().lower().replace("_", "-")


def _assert_allowed(
    names: set[str], *, source: Path, gpu_dependencies: set[str] | None = None
) -> None:
    """Reject retired packages and GPU packages outside the optional GPU graph."""
    gpu_dependencies = gpu_dependencies or set()
    forbidden = sorted(
        name
        for name in names
        if (name in FORBIDDEN_PACKAGES and name != "pandas")
        or (
            (name == "pandas" or name.startswith(FORBIDDEN_PREFIXES))
            and name not in gpu_dependencies
        )
    )
    assert not forbidden, f"{source.relative_to(REPO_ROOT)} contains {forbidden!r}"


def _locked_dependencies(
    packages: dict[str, _LockedPackage], roots: list[_Requirement]
) -> set[str]:
    """Return distributions reachable from *roots* in a uv lock.

    Returns
    -------
    set[str]
        Distribution names, including requested dependency extras.
    """
    pending = [
        (requirement["name"], extra)
        for requirement in roots
        for extra in (None, *requirement.get("extra", []))
    ]
    visited: set[tuple[str, str | None]] = set()
    while pending:
        name, extra = pending.pop()
        if (name, extra) in visited:
            continue
        visited.add((name, extra))
        package = packages[name]
        dependencies = [*package.get("dependencies", [])]
        if extra is not None:
            dependencies.extend(package.get("optional-dependencies", {}).get(extra, []))
        for dependency in dependencies:
            pending.append((dependency["name"], None))
            pending.extend((dependency["name"], item) for item in dependency.get("extra", []))
    return {name for name, _ in visited}


@pytest.mark.parametrize("manifest", MANIFESTS)
def test_manifests_have_no_forbidden_dependencies(manifest: Path) -> None:
    """Manifests keep retired and native GPU packages out of direct requirements."""
    data: object = tomllib.loads(manifest.read_text(encoding="utf-8"))
    assert is_json_object(data)
    project = data.get("project", {})
    assert is_json_object(project)
    dependencies = project.get("dependencies", [])
    assert _is_string_list(dependencies)
    requirements = [
        *dependencies,
        *_string_lists(project.get("optional-dependencies", {})),
        *_string_lists(data.get("dependency-groups", {})),
    ]
    names = {_canonical_dependency_name(item) for item in requirements}
    _assert_allowed(names, source=manifest)


@pytest.mark.parametrize("lockfile", LOCKFILES)
def test_locks_have_no_forbidden_distributions(lockfile: Path) -> None:
    """Lockfiles permit GPU dependencies only through the optional CuPy graph."""
    data: object = tomllib.loads(lockfile.read_text(encoding="utf-8"))
    assert is_json_object(data)
    locked = data["package"]
    assert is_json_list(locked)
    packages: dict[str, _LockedPackage] = {}
    for package in locked:
        assert _is_locked_package(package), package
        packages[package["name"].lower().replace("_", "-")] = package
    gpu_dependencies: set[str] = set()
    if lockfile == LOCKFILES[0]:
        root = packages["pykissembed"]
        optional = root.get("optional-dependencies", {})
        gpu_roots = [item for item in optional.get("gpu", []) if item["name"] == "cupy-cuda13x"]
        if gpu_roots:
            other_roots = [
                *root.get("dependencies", []),
                *(item for extra, items in optional.items() if extra != "gpu" for item in items),
                *(item for items in root.get("dev-dependencies", {}).values() for item in items),
            ]
            gpu_dependencies = _locked_dependencies(packages, gpu_roots) - _locked_dependencies(
                packages, other_roots
            )
    _assert_allowed(set(packages), source=lockfile, gpu_dependencies=gpu_dependencies)


def test_production_code_has_no_forbidden_imports() -> None:
    """Runtime modules never import the retired SDK or local-model graph."""
    forbidden_modules = {name.replace("-", "_") for name in FORBIDDEN_PACKAGES}
    violations: list[str] = []
    for root in PRODUCTION_ROOTS:
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name.partition(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module.partition(".")[0]]
                else:
                    continue
                for name in names:
                    if name in forbidden_modules:
                        relative = path.relative_to(REPO_ROOT)
                        violations.append(f"{relative}:{node.lineno}: import {name}")
    assert violations == []

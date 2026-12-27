"""Install and run the Node-based TypeScript tools pykissembed ships.

ESLint (with the TSDoc, JSDoc, typescript-eslint and Stylistic plugins) and
``tsc`` play the roles ruff and basedpyright play for Python. Their versions are
pinned by the lockfile in ``pykissembed/eslint/`` and installed once into the
user cache, so the gates never depend on, nor can be weakened by, a
consumer's own ESLint setup. The consumer only needs Node.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import override

from filelock import FileLock

from pykissembed._typed_json import is_json_list, is_json_object

_PACKAGE = Path(__file__).parent / "eslint"
_PACKAGE_FILES = ("package.json", "package-lock.json", "run.mjs")
# eslint-plugin-jsdoc's engines field: ^22.22.2 || >=24.15.0.
_NODE_22_FLOOR = (22, 22, 2)
_NODE_FLOOR = (24, 15, 0)
_TIMEOUT_SECONDS = 1800
_TSC_LOCATED = re.compile(
    r"^(?P<file>.+?)\((?P<line>\d+),(?P<column>\d+)\): (?:error|warning) (?P<code>TS\d+): (?P<message>.*)$"
)
_TSC_GLOBAL = re.compile(r"^(?:error|warning) (?P<code>TS\d+): (?P<message>.*)$")


class ToolchainError(RuntimeError):
    """Node, npm, or the shipped ESLint/tsc toolchain could not run."""


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """One finding from a lint or type-check tool."""

    file: str
    line: int
    column: int
    code: str
    message: str

    @override
    def __str__(self) -> str:
        """Format the finding as a single report line.

        Returns
        -------
        str
            ``file:line:column code message``.
        """
        return f"{self.file}:{self.line}:{self.column} {self.code} {self.message}"


def _executable(name: str) -> str:
    """Return the resolved path of a Node executable.

    Parameters
    ----------
    name : str
        ``"node"`` or ``"npm"``.

    Returns
    -------
    str
        Absolute path to the executable.

    Raises
    ------
    ToolchainError
        If it is not on ``PATH``.
    """
    found = shutil.which(name)
    if found is None:
        msg = (
            f"pykissembed's TypeScript gates need Node.js >= 22.22.2 ({name!r} not found on PATH)."
        )
        raise ToolchainError(msg)
    return found


def _check_node_version(node: str) -> None:
    """Fail unless *node* satisfies the toolchain's engines range.

    Parameters
    ----------
    node : str
        Resolved ``node`` executable.

    Raises
    ------
    ToolchainError
        If the version is older than 22.22.2, or a 23.x/24.x before 24.15.
    """
    raw = subprocess.run([node, "--version"], capture_output=True, text=True, check=False).stdout
    # `node --version` prints e.g. "v24.22.1"; compare its first three numbers.
    version = tuple(int(part[0]) for part in islice(re.finditer(r"\d+", raw), 3))
    supported = version >= _NODE_FLOOR or (version[:1] == (22,) and version >= _NODE_22_FLOOR)
    if not supported:
        msg = f"pykissembed's TypeScript gates need Node.js ^22.22.2 or >=24.15.0; found {raw.strip()}."
        raise ToolchainError(msg)


def _cache_root() -> Path:
    """Return the per-user cache directory for installed toolchains.

    Returns
    -------
    Path
        ``$XDG_CACHE_HOME/pykissembed``, else ``~/.cache/pykissembed``.
    """
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "pykissembed"


def toolchain_dir() -> Path:
    """Return the installed toolchain, installing it on first use.

    The directory name hashes every shipped file, so upgrading pykissembed
    installs the new pins beside the old ones instead of mixing them.
    ``npm ci`` verifies each package against the lockfile's integrity hash and
    runs no install scripts.

    Returns
    -------
    Path
        Directory holding ``run.mjs`` and its ``node_modules``.

    Raises
    ------
    ToolchainError
        If Node is missing or too old, or ``npm ci`` fails.
    """
    digest = hashlib.sha256(b"".join((_PACKAGE / name).read_bytes() for name in _PACKAGE_FILES))
    target = _cache_root() / f"eslint-{digest.hexdigest()[:12]}"
    marker = target / ".installed"
    if marker.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    # The lock keeps parallel pytest-xdist workers from installing over each
    # other; the second check lets the waiters reuse the winner's install.
    with FileLock(f"{target}.lock"):
        if marker.exists():
            return target
        _check_node_version(_executable("node"))
        target.mkdir(exist_ok=True)
        # npm ci needs package.json and its lockfile side by side, and run.mjs
        # resolves the plugins from the node_modules installed next to it.
        for name in _PACKAGE_FILES:
            _ = shutil.copyfile(_PACKAGE / name, target / name)
        result = subprocess.run(
            [_executable("npm"), "ci", "--ignore-scripts", "--no-audit", "--no-fund"],
            cwd=target,
            capture_output=True,
            text=True,
            check=False,
            timeout=_TIMEOUT_SECONDS,
        )
        if result.returncode != 0:
            msg = f"Installing pykissembed's ESLint toolchain failed:\n{result.stderr.strip()[-2000:]}"
            raise ToolchainError(msg)
        # Touched last: an interrupted install leaves no marker and is redone.
        marker.touch()
    return target


def _relative(path: str, root: Path) -> str:
    """Return *path* relative to *root* in POSIX form, when it is inside it.

    Parameters
    ----------
    path : str
        Absolute or *root*-relative path reported by a tool.
    root : Path
        Project root.

    Returns
    -------
    str
        The project-relative path, or *path* unchanged when outside *root*.
    """
    # tsc reports paths relative to its cwd and ESLint absolute ones; joining
    # onto root handles both, since an absolute path replaces the prefix.
    resolved = (root / path).resolve()
    return (
        resolved.relative_to(root.resolve()).as_posix()
        if resolved.is_relative_to(root.resolve())
        else path
    )


def typescript_project(base_dir: Path, root: Path) -> Path:
    """Return the ``tsconfig.json`` governing *base_dir*, ready for typed checks.

    Parameters
    ----------
    base_dir : Path
        A configured source directory.
    root : Path
        Project root; the search does not go above it.

    Returns
    -------
    Path
        The nearest ``tsconfig.json`` at or above *base_dir*.

    Raises
    ------
    ToolchainError
        If there is none, or its dependencies are not installed: without
        ``node_modules`` every import would type as an error.
    """
    for directory in (base_dir, *base_dir.parents):
        tsconfig = directory / "tsconfig.json"
        if tsconfig.is_file():
            # A workspace may hoist dependencies above the tsconfig, so any
            # ancestor's node_modules counts.
            if not any((d / "node_modules").is_dir() for d in (directory, *directory.parents)):
                msg = f"{directory} has no node_modules: run `npm ci` there before the TypeScript gates."
                raise ToolchainError(msg)
            return tsconfig
        if directory == root:
            break
    msg = f"No tsconfig.json at or above {base_dir} (searched up to {root})."
    raise ToolchainError(msg)


def _position(value: object) -> int:
    """Return a line or column number from ESLint's decoded findings.

    Parameters
    ----------
    value : object
        Decoded JSON value.

    Returns
    -------
    int
        The position, converted by ``int``.

    Raises
    ------
    TypeError
        If *value* is neither a number nor a string.
    """
    if not isinstance(value, int | float | str):
        msg = f"ESLint reported {value!r} as a line or column number"
        raise TypeError(msg)
    return int(value)


def run_eslint(
    preset: str, files: list[Path], *, root: Path, rules: dict[str, object]
) -> list[Diagnostic]:
    """Lint *files* with one of the shipped presets.

    Parameters
    ----------
    preset : str
        ``"tsdoc"`` (TSDoc/JSDoc format) or ``"lint"`` (typed lint and style).
    files : list[Path]
        Files to lint.
    root : Path
        Project root: ESLint's working directory and the base of reported paths.
    rules : dict[str, object]
        Consumer rule settings merged over the preset.

    Returns
    -------
    list[Diagnostic]
        Every finding; warnings and errors alike, as ``--max-warnings 0`` would.

    Raises
    ------
    ToolchainError
        If ESLint itself fails or prints something other than its findings.
    """
    if not files:
        return []
    # Files go through stdin: a large project's paths would overflow argv.
    payload = json.dumps({"files": [str(path) for path in files], "rules": rules})
    result = subprocess.run(
        [_executable("node"), str(toolchain_dir() / "run.mjs"), preset, str(root)],
        input=payload,
        capture_output=True,
        text=True,
        check=False,
        timeout=_TIMEOUT_SECONDS,
    )
    try:
        # ESLint's API never exits non-zero for findings, so any other exit
        # code means run.mjs crashed and its stdout is not a result.
        findings: object = json.loads(result.stdout) if result.returncode == 0 else None
    except json.JSONDecodeError:
        findings = None
    if not is_json_list(findings):
        msg = f"ESLint ({preset}) failed:\n{(result.stderr or result.stdout).strip()[-2000:]}"
        raise ToolchainError(msg)
    return [
        Diagnostic(
            _relative(str(item["file"]), root),
            _position(item["line"]),
            _position(item["column"]),
            str(item["rule"]),
            str(item["message"]),
        )
        for item in findings
        if is_json_object(item)
    ]


def parse_tsc_output(output: str, *, cwd: Path, root: Path, tsconfig: Path) -> list[Diagnostic]:
    """Parse ``tsc --pretty false`` output into diagnostics.

    Parameters
    ----------
    output : str
        tsc's stdout.
    cwd : Path
        Directory tsc ran in; reported file paths are relative to it.
    root : Path
        Project root for the returned paths.
    tsconfig : Path
        Project file, blamed for errors that name no file.

    Returns
    -------
    list[Diagnostic]
        One per error; indented continuation lines (elaborations of a type
        mismatch) are folded into the message they follow.
    """
    diagnostics: list[Diagnostic] = []
    for line in output.splitlines():
        located = _TSC_LOCATED.match(line)
        global_error = _TSC_GLOBAL.match(line)
        if located:
            file = _relative(str(cwd / located["file"]), root)
            diagnostics.append(
                Diagnostic(
                    file,
                    int(located["line"]),
                    int(located["column"]),
                    located["code"],
                    located["message"],
                )
            )
        elif global_error:
            file = _relative(str(tsconfig), root)
            diagnostics.append(
                Diagnostic(file, 0, 0, global_error["code"], global_error["message"])
            )
        # tsc indents the elaboration chain of a type mismatch under its error.
        elif line.startswith(" ") and diagnostics:
            last = diagnostics[-1]
            diagnostics[-1] = Diagnostic(
                last.file, last.line, last.column, last.code, f"{last.message} {line.strip()}"
            )
    return diagnostics


def run_tsc(tsconfig: Path, *, root: Path) -> list[Diagnostic]:
    """Type-check one TypeScript project with the shipped ``tsc``.

    Parameters
    ----------
    tsconfig : Path
        The project's ``tsconfig.json``.
    root : Path
        Project root for reported paths.

    Returns
    -------
    list[Diagnostic]
        Every type error ``tsc --noEmit`` reports.

    Raises
    ------
    ToolchainError
        If tsc fails without reporting any parsable error.
    """
    # ponytail: plain `-p`; a solution-style tsconfig ("files": [] plus
    # references) checks nothing this way and would need `tsc -b`.
    tsc = toolchain_dir() / "node_modules" / "typescript" / "bin" / "tsc"
    result = subprocess.run(
        [_executable("node"), str(tsc), "--noEmit", "--pretty", "false", "-p", str(tsconfig)],
        cwd=tsconfig.parent,
        capture_output=True,
        text=True,
        check=False,
        timeout=_TIMEOUT_SECONDS,
    )
    diagnostics = parse_tsc_output(result.stdout, cwd=tsconfig.parent, root=root, tsconfig=tsconfig)
    # tsc exits 2 whenever it reports errors, so only a silent failure is fatal.
    if result.returncode != 0 and not diagnostics:
        msg = f"tsc failed on {tsconfig}:\n{(result.stderr or result.stdout).strip()[-2000:]}"
        raise ToolchainError(msg)
    return diagnostics

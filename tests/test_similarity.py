"""Tests for the similarity sub-package.

These tests verify the core functionality of the ported similarity
modules: AST helpers, storage, embeddings, refactor index, and the
check workflow.
"""

from __future__ import annotations

import ast
import importlib
import math
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import numpy.typing as npt
import pytest

from pykissembed.checks import code_similarity
from pykissembed.plugin import (
    _CHECK_STEMS,
    _checks_dir,
    _excludes_jev,
)
from pykissembed.similarity import checks as similarity_checks
from pykissembed.similarity import complexity as similarity_complexity
from pykissembed.similarity import refactor_index
from pykissembed.similarity.ast_helpers import (
    compute_content_hash,
    extract_function_infos_from_directories,
    extract_function_infos_from_file,
    normalize_ast_tokens,
)
from pykissembed.similarity.checks import OPENAI_TEXT_PROVIDER
from pykissembed.similarity.embeddings import (
    compute_combined_embedding,
    compute_cosine_similarity,
    is_float_embedding,
    is_str_object_dict,
    jina_combined_members,
    load_api_key_from_env,
)
from pykissembed.similarity.exclusions import is_excluded_pair
from pykissembed.similarity.jina_similarity import build_symmetrized_matrix
from pykissembed.similarity.populate_embeddings import (
    _JINA_TEXT_CFG,
    _NETWORK_PROVIDERS,
    _PROVIDER_MAP,
    PopulationError,
    _get_embedding_cache,
    _jina_texts,
    _JinaCfg,
    _populate_all,
    _populate_combined,
    _populate_combined_scoped,
    _ProviderCfg,
    _resolve_scan_directories,
    _scoped_text_hashes,
    _synchronize_scanned_function_hashes,
    cli_provider_name,
    populate_provider_embeddings,
)
from pykissembed.similarity.refactor_index import (
    compute_max_similarities,
    compute_refactor_indices,
    compute_similarity_indices,
    compute_similarity_matrix,
    get_refactor_priority_message,
)
from pykissembed.similarity.storage import (
    REGISTRY,
    HashType,
    ProviderEntry,
    get_content_hash,
    get_valid_hashes,
    merge_embedding_caches,
    save_baselines,
)
from pykissembed.similarity.types import FlaggedEdge, FunctionInfo

if TYPE_CHECKING:
    from collections.abc import Callable


def _stub[T](result: T) -> Callable[..., T]:
    """Build a stand-in that ignores its arguments and returns *result*.

    Returns
    -------
    Callable[..., T]
        A function that accepts any call.
    """

    def stub(*_args: object, **_kwargs: object) -> T:
        return result

    return stub


def _positional_stub[T](result: T) -> Callable[..., T]:
    """Build a stand-in that returns *result* and rejects keyword arguments.

    Returns
    -------
    Callable[..., T]
        A function that accepts any positional call.
    """

    def stub(*_args: object) -> T:
        return result

    return stub


def _scan_stub(function: FunctionInfo) -> Callable[..., list[FunctionInfo]]:
    """Build an ``extract_all_function_infos`` stand-in that finds only *function*.

    Returns
    -------
    Callable[..., list[FunctionInfo]]
        A function that, like the real one, accepts keyword arguments only.
    """

    def scan(**_kwargs: object) -> list[FunctionInfo]:
        return [function]

    return scan


class TestComputeContentHash:
    """Tests for compute_content_hash."""

    @staticmethod
    def test_deterministic() -> None:
        """Same input produces same hash."""
        h1 = compute_content_hash("hello")
        h2 = compute_content_hash("hello")
        assert h1 == h2

    @staticmethod
    def test_different_input() -> None:
        """Different inputs produce different hashes."""
        assert compute_content_hash("hello") != compute_content_hash("world")

    @staticmethod
    def test_returns_hex_string() -> None:
        """Hash is a 64-character hex string (SHA-256)."""
        h = compute_content_hash("test")
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)


class TestNormalizeAstTokens:
    """Tests for normalize_ast_tokens."""

    @staticmethod
    def test_dump_is_identical_across_python_versions() -> None:
        """The cache-key string matches the Python 3.13+ ``ast.dump`` format everywhere."""
        func = ast.parse("def f(x): return x").body[0]
        assert isinstance(func, ast.FunctionDef)
        assert normalize_ast_tokens(func) == (
            "FunctionDef(name='f', args=arguments(args=[arg(arg='x')]), "
            "body=[Return(value=Name(id='x', ctx=Load()))])"
        )

    @staticmethod
    def test_does_not_mutate_the_node() -> None:
        """Callers keep the original node, including its empty-list fields."""
        func = ast.parse("def f(x): return x").body[0]
        assert isinstance(func, ast.FunctionDef)
        _ = normalize_ast_tokens(func)
        assert func.decorator_list == []


class TestSharedTypeGuards:
    """Tests for shared runtime type guards."""

    @staticmethod
    def test_is_str_object_dict() -> None:
        """Only dictionaries with string keys satisfy the shared guard."""
        assert is_str_object_dict({"key": object()})
        assert is_str_object_dict({})
        assert not is_str_object_dict({1: "value"})
        assert not is_str_object_dict([("key", "value")])

    @staticmethod
    def test_is_float_embedding() -> None:
        """Only lists containing floats satisfy the shared embedding guard."""
        assert is_float_embedding([0.1, 2.0])
        assert is_float_embedding([])
        assert not is_float_embedding([0.1, 2])
        assert not is_float_embedding((0.1, 2.0))


class TestSimilarityProximityExclusions:
    """Tests for structurally related class/function exclusions."""

    @staticmethod
    def test_class_function_proximity_ignores_blank_and_comment_lines(tmp_path: Path) -> None:
        """A nearby class/function pair is excluded using executable-line distance."""
        source_file = tmp_path / "nearby.py"
        _ = source_file.write_text(
            "class TestCase:\n    pass\n\n# separating comment\ndef test_case():\n    pass\n",
            encoding="utf-8",
        )
        test_class = FunctionInfo(
            name="TestCase",
            file=str(source_file),
            start_line=1,
            end_line=2,
            loc=2,
            hash="class-hash",
            text="class TestCase:\n    pass",
        )
        test_function = FunctionInfo(
            name="test_case",
            file=str(source_file),
            start_line=5,
            end_line=6,
            loc=2,
            hash="function-hash",
            text="def test_case():\n    pass",
        )

        assert is_excluded_pair(
            test_class,
            test_function,
            [],
            [],
            class_function_proximity=0,
        )

    @staticmethod
    def test_nested_class_method_pair_is_excluded() -> None:
        """A method inside its class has zero source distance and is excluded."""
        test_class = FunctionInfo(
            name="TestCase",
            file="module.py",
            start_line=1,
            end_line=10,
            loc=4,
            hash="class-hash",
            text="class TestCase:\n    def test_case(self): ...",
        )
        test_method = FunctionInfo(
            name="test_case",
            file="module.py",
            start_line=2,
            end_line=3,
            loc=2,
            hash="method-hash",
            text="def test_case(self):\n    pass",
        )

        assert is_excluded_pair(
            test_class,
            test_method,
            [],
            [],
            class_function_proximity=1,
        )
        test_class.embedding = [1.0, 0.0]
        test_method.embedding = [1.0, 0.0]
        pair = [test_class, test_method]
        assert similarity_checks._find_matrix_violations(  # ruff:ignore[private-member-access]
            pair,
            compute_similarity_matrix(pair),
            threshold_pair=0.9,
            threshold_neighbor=0.8,
            class_function_proximity=1,
        ) == ([], [])

    @staticmethod
    def test_nested_pair_excluded_from_refactor_priority() -> None:
        """A nested class/method pair no longer drives the refactor recommendation."""
        test_class = FunctionInfo(
            name="TestCase",
            file="module.py",
            start_line=1,
            end_line=10,
            loc=4,
            hash="class-hash",
            text="class TestCase:\n    def test_case(self): ...",
        )
        test_method = FunctionInfo(
            name="test_case",
            file="module.py",
            start_line=2,
            end_line=3,
            loc=2,
            hash="method-hash",
            text="def test_case(self):\n    pass",
        )
        test_class.embedding = [1.0, 0.0]
        test_method.embedding = [1.0, 0.0]
        functions = [test_class, test_method]

        # Negative proximity disables the containment exclusion, so the
        # identical embeddings still drive a recommendation.
        assert (
            get_refactor_priority_message(
                functions,
                {},
                {},
                threshold=1.0,
                class_function_proximity=-1,
            )
            is not None
        )
        # With the exclusion active the nested pair is ignored and nothing is
        # recommended from its structural similarity alone.
        assert (
            get_refactor_priority_message(
                functions,
                {},
                {},
                threshold=1.0,
                class_function_proximity=1,
            )
            is None
        )


class TestApiKeyLoading:
    """Tests for shared API-key validation."""

    @staticmethod
    def test_api_key_validation_options(monkeypatch: pytest.MonkeyPatch) -> None:
        """Invalid prefixes and minimum length apply to environment keys."""
        env_var = "PYKISSEMBED_TEST_API_KEY"
        monkeypatch.setenv(env_var, "valid-api-key")
        assert load_api_key_from_env(env_var, min_length=10) == "valid-api-key"
        assert load_api_key_from_env(env_var, invalid_prefixes=("valid-",)) is None
        assert load_api_key_from_env(env_var, min_length=20) is None


class TestExtractFunctionInfosFromFile:
    """Tests for extract_function_infos_from_file."""

    @staticmethod
    def test_extracts_functions(tmp_path: Path) -> None:
        """Functions are extracted from a Python file."""
        f = tmp_path / "example.py"
        _ = f.write_text(
            dedent(
                '''
                def foo(x):
                    """Docstring."""
                    return x + 1

                def bar(y):
                    """Another docstring."""
                    return y * 2
                ''',
            ),
            encoding="utf-8",
        )
        funcs = extract_function_infos_from_file(f, min_loc=1)
        names = [fn.name for fn in funcs]
        assert "foo" in names
        assert "bar" in names

    @staticmethod
    def test_skips_init(tmp_path: Path) -> None:
        """__init__ methods are skipped."""
        f = tmp_path / "example.py"
        _ = f.write_text(
            dedent(
                '''
                class MyClass:
                    def __init__(self):
                        pass

                    def real_method(self):
                        """Doc."""
                        return 42
                ''',
            ),
            encoding="utf-8",
        )
        funcs = extract_function_infos_from_file(f, min_loc=1)
        names = [fn.name for fn in funcs]
        assert "__init__" not in names
        assert "real_method" in names

    @staticmethod
    def test_min_loc_filter(tmp_path: Path) -> None:
        """Functions below min_loc are excluded."""
        f = tmp_path / "example.py"
        _ = f.write_text(
            dedent(
                '''\
                def tiny():
                    """Tiny."""
                    return 1

                def big():
                    """Big function.

                    Parameters
                    ----------
                    None.

                    Returns
                    -------
                    int
                        A number.

                    """
                    x = 1
                    y = 2
                    z = 3
                    return x + y + z
                ''',
            ),
            encoding="utf-8",
        )
        funcs = extract_function_infos_from_file(f, min_loc=5)
        names = [fn.name for fn in funcs]
        assert "tiny" not in names
        assert "big" in names

    @staticmethod
    def test_function_info_fields(tmp_path: Path) -> None:
        """FunctionInfo has all expected fields populated."""
        f = tmp_path / "example.py"
        _ = f.write_text(
            dedent(
                '''
                def my_func(x):
                    """Docstring.

                    Parameters
                    ----------
                    x : int
                        Input.

                    Returns
                    -------
                    int
                        Output.

                    """
                    return x + 1
                ''',
            ),
            encoding="utf-8",
        )
        funcs = extract_function_infos_from_file(f, min_loc=1)
        assert len(funcs) == 1
        func = funcs[0]
        assert func.name == "my_func"
        assert func.start_line > 0
        assert func.end_line >= func.start_line
        assert func.loc > 0
        assert len(func.hash) == 64
        assert len(func.text_hash) == 64
        assert "def my_func" in func.text
        assert func.text_for_embedding  # non-empty
        assert func.ast_text  # non-empty
        assert func.embedding is None

    @staticmethod
    def test_one_line_definitions_keep_their_signature(tmp_path: Path) -> None:
        """A def whose body shares its line keeps that whole line in its embedding text.

        ``text_for_embedding`` here is the decorator line, if any, followed by
        the whole ``def`` line, body included. It must not come out empty, nor
        as the decorator line alone: some providers reject a whole batch
        holding one empty input, so ``_populate_provider`` drops a blank text
        and that function would never get a text embedding.
        """
        f = tmp_path / "example.py"
        _ = f.write_text(
            dedent(
                """\
                class Record:
                    def __enter__(self) -> Record: ...

                    @property
                    def size(self) -> int: return 1
                """,
            ),
            encoding="utf-8",
        )
        funcs = {fn.name: fn for fn in extract_function_infos_from_file(f, min_loc=1)}
        assert funcs["__enter__"].text_for_embedding == "    def __enter__(self) -> Record: ..."
        assert funcs["size"].text_for_embedding == (
            "    @property\n    def size(self) -> int: return 1"
        )

    @staticmethod
    def test_signature_closing_on_the_body_line_keeps_that_line(tmp_path: Path) -> None:
        """A multi-line signature whose last line holds the body keeps that line.

        The non-ASCII parameter name puts multi-byte characters on that line,
        where the body statement's ``col_offset`` counts UTF-8 bytes.
        """
        f = tmp_path / "example.py"
        _ = f.write_text(
            dedent(
                """\
                def scale(
                    größe: int,
                ) -> int: return größe * 2
                """,
            ),
            encoding="utf-8",
        )
        (func,) = extract_function_infos_from_file(f, min_loc=1)
        assert func.text_for_embedding == (
            "def scale(\n    größe: int,\n) -> int: return größe * 2"
        )

    @staticmethod
    def test_multi_line_signature_text_is_unchanged(tmp_path: Path) -> None:
        """A signature spanning several lines still ends before the body.

        The whole text is pinned, docstring and comment included, because
        cached text embeddings are keyed by its hash: keeping one-line
        definitions whole must not change the text of multi-line ones.
        """
        f = tmp_path / "example.py"
        _ = f.write_text(
            dedent(
                '''\
                @staticmethod
                def combine(
                    left: int,
                    right: int,
                ) -> int:
                    """Add two numbers."""
                    # Plain addition keeps the example small.
                    return left + right
                ''',
            ),
            encoding="utf-8",
        )
        (func,) = extract_function_infos_from_file(f, min_loc=1)
        assert func.text_for_embedding == (
            "@staticmethod\n"
            "def combine(\n"
            "    left: int,\n"
            "    right: int,\n"
            ") -> int:\n"
            '"""Add two numbers."""\n'
            "    # Plain addition keeps the example small."
        )

    @staticmethod
    def test_overload_stubs_are_skipped(tmp_path: Path) -> None:
        """Only the implementation of an overloaded function is extracted.

        A stub restates part of its implementation's signature, so keeping it
        would flag the pair as a duplicate.
        """
        f = tmp_path / "example.py"
        _ = f.write_text(
            dedent(
                """\
                import typing
                from typing import overload

                @overload
                def parse(value: int) -> int: ...
                @typing.overload
                async def parse(value: str) -> str: ...
                def parse(value: int | str) -> int | str:
                    return value

                class Reader:
                    @overload
                    def read(self, size: int) -> bytes: ...
                    def read(self, size: int | None = None) -> bytes:
                        return b""
                """,
            ),
            encoding="utf-8",
        )
        funcs = extract_function_infos_from_file(f, min_loc=1)
        assert sorted((fn.name, fn.start_line) for fn in funcs) == [
            ("Reader", 11),
            ("parse", 8),
            ("read", 14),
        ]

    @staticmethod
    def test_explicit_directories_can_be_outside_project(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Explicit population paths replace configured paths and may be external."""
        project = tmp_path / "project"
        external = tmp_path / "external"
        project.mkdir()
        external.mkdir()
        _ = (project / "pyproject.toml").write_text(
            '[tool.pykissembed]\npaths = ["src"]\n',
            encoding="utf-8",
        )
        (project / "src").mkdir()
        _ = (external / "module.py").write_text("def external():\n    return 1\n", encoding="utf-8")
        monkeypatch.chdir(project)

        functions = extract_function_infos_from_directories([external], min_loc=1)

        assert [function.name for function in functions] == ["external"]
        assert functions[0].file == f"{external}/module.py"

    @staticmethod
    def test_explicit_parent_and_child_use_one_project_relative_identity(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Scan-root choice cannot change cache identity or duplicate egress."""
        package = tmp_path / "pkg"
        package.mkdir()
        _ = (tmp_path / "pyproject.toml").write_text(
            '[tool.pykissembed]\npaths = ["pkg"]\n',
            encoding="utf-8",
        )
        _ = (package / "module.py").write_text("def target():\n    return 1\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)

        from_child = extract_function_infos_from_directories([package], min_loc=1)
        from_parent = extract_function_infos_from_directories([tmp_path], min_loc=1)
        overlapping = extract_function_infos_from_directories([tmp_path, package], min_loc=1)

        assert [function.file for function in from_child] == ["pkg/module.py"]
        assert [function.file for function in from_parent] == ["pkg/module.py"]
        assert [(function.file, function.hash) for function in overlapping] == [
            ("pkg/module.py", from_child[0].hash),
        ]


class TestComputeCosineSimilarity:
    """Tests for compute_cosine_similarity."""

    @staticmethod
    def test_identical_vectors() -> None:
        """Identical vectors have similarity 1.0."""
        v = [1.0, 2.0, 3.0]
        assert compute_cosine_similarity(v, v) == pytest.approx(1.0)

    @staticmethod
    def test_orthogonal_vectors() -> None:
        """Orthogonal vectors have similarity 0.0."""
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert compute_cosine_similarity(a, b) == pytest.approx(0.0)

    @staticmethod
    def test_zero_vector() -> None:
        """Zero vector returns 0.0."""
        assert compute_cosine_similarity([0.0, 0.0], [1.0, 2.0]) == pytest.approx(0.0)

    @staticmethod
    def test_opposite_vectors() -> None:
        """Opposite vectors have similarity -1.0."""
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        assert compute_cosine_similarity(a, b) == pytest.approx(-1.0)


class TestComputeCombinedEmbedding:
    """Tests for compute_combined_embedding."""

    @staticmethod
    def test_length_is_sum_of_inputs() -> None:
        """Combined embedding length equals sum of all 14 member lengths."""
        inputs = [[1.0] for _ in range(14)]
        combined = compute_combined_embedding(*inputs)
        assert len(combined) == 14

    @staticmethod
    def test_is_normalized() -> None:
        """Combined embedding is L2-normalized."""
        inputs = [[3.0, 0.0], [4.0, 0.0]] + [[0.0, 0.0] for _ in range(12)]
        combined = compute_combined_embedding(*inputs)
        norm = math.sqrt(sum(c**2 for c in combined))
        assert norm == pytest.approx(1.0)

    @staticmethod
    def test_jina_members_occupy_final_four_segments() -> None:
        """The four Jina members occupy the final four segments of the concat."""
        inputs = [[0.0] for _ in range(10)] + [[3.0], [4.0], [6.0], [8.0]]
        combined = compute_combined_embedding(*inputs)
        # Whole vector is L2-normalized: only the last four entries are non-zero,
        # with magnitude sqrt(9+16+36+64) = sqrt(125).
        norm = math.sqrt(125.0)
        expected = [0.0] * 10 + [3.0 / norm, 4.0 / norm, 6.0 / norm, 8.0 / norm]
        assert combined == pytest.approx(expected)


class TestGetContentHash:
    """Tests for ``get_content_hash``."""

    @staticmethod
    def test_reads_the_named_hash() -> None:
        """Each field gives its own hash, and an unknown one is an error."""
        func = FunctionInfo("f", "m.py", 1, 1, 1, "ast-hash", "", text_hash="text-hash")
        assert get_content_hash(func, "hash") == "ast-hash"
        assert get_content_hash(func, "text_hash") == "text-hash"
        with pytest.raises(AttributeError, match="no content hash named 'name'"):
            _ = get_content_hash(func, "name")


class TestGetValidHashes:
    """Tests for get_valid_hashes."""

    @staticmethod
    def test_empty_baselines() -> None:
        """Empty baselines produce empty sets."""
        text, ast, mapping = get_valid_hashes({})
        assert text == set()
        assert ast == set()
        assert mapping == {}

    @staticmethod
    def test_dict_entries() -> None:
        """Dict entries with hash and text_hash are extracted."""
        baselines: dict[str, object] = {
            "function_hashes": {
                "func1": {"hash": "ast123", "text_hash": "text456"},
            },
        }
        text, ast, mapping = get_valid_hashes(baselines)
        assert "text456" in text
        assert "ast123" in ast
        assert mapping["text456"] == "ast123"

    @staticmethod
    def test_legacy_string_entries() -> None:
        """Legacy string entries are treated as AST hashes."""
        baselines: dict[str, object] = {
            "function_hashes": {
                "func1": "legacy_hash",
            },
        }
        _, ast, _ = get_valid_hashes(baselines)
        assert "legacy_hash" in ast

    @staticmethod
    def test_invalid_entry_raises() -> None:
        """Non-str, non-dict entries raise TypeError."""
        baselines: dict[str, object] = {
            "function_hashes": {
                "func1": 42,
            },
        }
        with pytest.raises(TypeError):
            _ = get_valid_hashes(baselines)


class TestProviderEntry:
    """Tests for ProviderEntry properties."""

    @staticmethod
    def test_hash_field_text() -> None:
        """Text provider uses text_hash field."""
        entry = ProviderEntry(
            name="test_text",
            label="Test-Text",
            cache_key="test_text_embeddings",
            file_path=Path("test.json.zlib"),  # never read; dataclass field placeholder
            hash_type=HashType.TEXT,
        )
        assert entry.hash_field == "text_hash"

    @staticmethod
    def test_hash_field_ast() -> None:
        """AST provider uses hash field."""
        entry = ProviderEntry(
            name="test_ast",
            label="Test-AST",
            cache_key="test_ast_embeddings",
            file_path=Path("test.json.zlib"),  # never read; dataclass field placeholder
            hash_type=HashType.AST,
        )
        assert entry.hash_field == "hash"

    @staticmethod
    def test_threshold_keys() -> None:
        """Threshold keys are derived from name."""
        entry = ProviderEntry(
            name="openai_text",
            label="OpenAI-Text",
            cache_key="openai_text_embeddings",
            file_path=Path("test.json.zlib"),  # never read; dataclass field placeholder
            hash_type=HashType.TEXT,
        )
        assert entry.threshold_pair_key == "openai_text_similarity_threshold_pair"
        assert entry.threshold_neighbor_key == "openai_text_similarity_threshold_neighbor"
        assert entry.pca_variance_key == "openai_text_pca_variance_threshold"


class TestEmbeddingRegistry:
    """Tests for the built-in similarity provider registry."""

    @staticmethod
    def test_qwen_variants_participate_in_combined_embeddings() -> None:
        """Both Qwen cache variants are base-provider dependencies."""
        assert REGISTRY.by_cache_key("qwen_text_embeddings").hash_type is HashType.TEXT
        assert REGISTRY.by_cache_key("qwen_ast_embeddings").hash_type is HashType.AST
        assert REGISTRY.combined_dependencies[-2:] == [
            "qwen_text_embeddings",
            "qwen_ast_embeddings",
        ]
        assert len(REGISTRY.base_providers) == 10

    @staticmethod
    def test_jina_raw_caches_are_standalone_not_cosine_base() -> None:
        """The four Jina query/passage caches are standalone, excluded from cosine base."""
        expected = [
            "jina_text_query_embeddings",
            "jina_text_passage_embeddings",
            "jina_ast_query_embeddings",
            "jina_ast_passage_embeddings",
        ]
        assert REGISTRY.standalone_dependencies == expected
        for key in expected:
            entry = REGISTRY.by_cache_key(key)
            assert entry.standalone is True
            assert key in REGISTRY.files  # still persisted round-trip
        # Standalone caches do not inflate the cosine base / combined concat.
        assert len(REGISTRY.base_providers) == 10
        assert all(key not in REGISTRY.combined_dependencies for key in expected)
        assert REGISTRY.by_cache_key("jina_text_query_embeddings").hash_type is HashType.TEXT
        assert REGISTRY.by_cache_key("jina_ast_query_embeddings").hash_type is HashType.AST


class TestComplexityMapScopes:
    """Single-directory and aggregate complexity loading remain distinct."""

    @staticmethod
    def test_explicit_directory_does_not_resolve_configured_paths(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An explicit directory performs exactly one shallow scan."""
        calls: list[tuple[Path, str, bool]] = []
        expected = ({"function": 1}, {"function": 2})

        def fake_scan(
            directory: Path,
            prefix: str = "",
            *,
            recursive: bool = False,
        ) -> tuple[dict[str, int], dict[str, int]]:
            calls.append((directory, prefix, recursive))
            return expected

        monkeypatch.setattr(
            similarity_complexity,
            "resolve_paths",
            lambda: pytest.fail("explicit scan resolved configured paths"),
        )
        monkeypatch.setattr(similarity_complexity, "_scan_complexity_directory", fake_scan)

        assert similarity_complexity.load_complexity_maps(tmp_path) == expected
        assert calls == [(tmp_path, "", False)]

    @staticmethod
    def test_default_directory_uses_only_first_configured_path(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The compatibility loader never aggregates later configured roots."""
        first = tmp_path / "first"
        second = tmp_path / "second"
        calls: list[Path] = []

        def fake_scan(
            directory: Path,
            **_kwargs: object,
        ) -> tuple[dict[str, int], dict[str, int]]:
            calls.append(directory)
            return {}, {}

        monkeypatch.setattr(similarity_complexity, "resolve_paths", lambda: [first, second])
        monkeypatch.setattr(similarity_complexity, "_scan_complexity_directory", fake_scan)

        assert similarity_complexity.load_complexity_maps() == ({}, {})
        assert calls == [first]


class TestSaveBaselines:
    """Tests for persistence of shared baseline state."""

    @staticmethod
    def test_save_keeps_embedding_caches_in_memory(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Saving does not temporarily remove caches used by parallel workers."""
        baselines: dict[str, object] = {
            "config": {"similarity_threshold_pair": 0.86},
            "function_hashes": {"function": "hash"},
            "openai_text_embeddings": {"hash": [1.0, 0.0]},
        }
        writes: list[dict[str, object]] = []

        def fake_write(data: dict[str, object], *_args: object, **_kwargs: object) -> None:
            writes.append(data)

        monkeypatch.setattr(
            "pykissembed.similarity.storage._atomic_json_write",
            fake_write,
        )
        monkeypatch.setattr(
            "pykissembed.similarity.storage._save_compressed_embeddings",
            _stub(None),
        )

        save_baselines(baselines)

        assert baselines["openai_text_embeddings"] == {"hash": [1.0, 0.0]}
        assert "openai_text_embeddings" not in writes[0]
        assert writes[0]["config"] == {"similarity_threshold_pair": 0.86}

    @staticmethod
    def test_merge_embedding_caches_updates_shared_state() -> None:
        """Provider updates are merged into the cache held by baselines."""
        baselines: dict[str, object] = {"openai_text_embeddings": {"old": [0.0]}}

        merge_embedding_caches(
            baselines,
            {"openai_text_embeddings": {"new": [1.0]}},
        )

        assert baselines["openai_text_embeddings"] == {"old": [0.0], "new": [1.0]}

    @staticmethod
    def test_merge_embedding_caches_coerces_in_place() -> None:
        """Whole-number components become floats without replacing the shared dict."""
        cache = {"old": [1, 0]}
        baselines: dict[str, object] = {"openai_text_embeddings": cache}

        merge_embedding_caches(baselines, {"openai_text_embeddings": {"new": [0.5, 0.5]}})

        assert baselines["openai_text_embeddings"] is cache
        assert cache == {"old": [1.0, 0.0], "new": [0.5, 0.5]}
        assert all(isinstance(value, float) for vector in cache.values() for value in vector)

    @staticmethod
    @pytest.mark.parametrize("cache", [["not a dict"], {1: [0.5]}])
    def test_merge_embedding_caches_rejects_malformed_cache(cache: object) -> None:
        """A cache that is not keyed by string names the offending entry."""
        baselines: dict[str, object] = {"openai_text_embeddings": cache}
        with pytest.raises(TypeError, match=r"openai_text_embeddings must be a dict\["):
            merge_embedding_caches(baselines, {"openai_text_embeddings": {"new": [0.5]}})

    @staticmethod
    def test_missing_embedding_cache_is_created() -> None:
        """A missing provider cache is initialized in shared baselines."""
        baselines: dict[str, object] = {}

        cache = _get_embedding_cache(baselines, "jina_text_query_embeddings")

        assert cache == {}
        assert baselines["jina_text_query_embeddings"] is cache


def _jina_func(content_hash: str) -> FunctionInfo:
    """Build a minimal FunctionInfo keyed by *content_hash* for Jina matrix tests.

    Returns
    -------
    FunctionInfo
        A minimal function whose ``hash`` field equals *content_hash*.
    """
    return FunctionInfo(
        name=content_hash,
        file="f.py",
        start_line=1,
        end_line=2,
        loc=1,
        hash=content_hash,
        text="x",
    )


class TestJinaCombinedMembers:
    """Tests for jina_combined_members (Combined representation of a Jina variant)."""

    @staticmethod
    def test_returns_two_unit_norm_orderings() -> None:
        """Both members are unit-norm and are the (Q,P)/(P,Q) orderings of each other."""
        qp, pq = jina_combined_members([1.0, 0.0], [0.0, 1.0])
        assert len(qp) == len(pq) == 4
        assert sum(c**2 for c in qp) ** 0.5 == pytest.approx(1.0)
        assert sum(c**2 for c in pq) ** 0.5 == pytest.approx(1.0)
        inv = 1.0 / math.sqrt(2.0)
        assert qp == pytest.approx([inv, 0.0, 0.0, inv])
        assert pq == pytest.approx([0.0, inv, inv, 0.0])

    @staticmethod
    def test_zero_vectors_returned_unnormalized() -> None:
        """A zero concat is returned unchanged (no divide-by-zero)."""
        qp, pq = jina_combined_members([0.0, 0.0], [0.0, 0.0])
        assert qp == [0.0, 0.0, 0.0, 0.0]
        assert pq == [0.0, 0.0, 0.0, 0.0]


class TestBuildSymmetrizedMatrix:
    """Tests for the Jina symmetrized query/passage similarity matrix."""

    @staticmethod
    def test_symmetric_zero_diagonal_and_cross_score() -> None:
        """S is symmetric, zero-diagonal, and equals (cos(Qi,Pj)+cos(Qj,Pi))/2."""
        functions = [_jina_func("a"), _jina_func("b")]
        query_cache = {"a": [1.0, 0.0], "b": [1.0, 0.0]}
        passage_cache = {"a": [1.0, 0.0], "b": [0.0, 1.0]}
        matrix = build_symmetrized_matrix(functions, query_cache, passage_cache, "hash")
        assert matrix.shape == (2, 2)
        assert matrix[0, 0] == pytest.approx(0.0)
        assert matrix[1, 1] == pytest.approx(0.0)
        # cos(Qa,Pb)=0, cos(Qb,Pa)=1 -> 0.5
        assert matrix[0, 1] == pytest.approx(0.5)
        assert matrix[1, 0] == pytest.approx(matrix.item(0, 1))

    @staticmethod
    def test_missing_vectors_contribute_zero() -> None:
        """A function absent from either cache contributes zero similarity."""
        functions = [_jina_func("a"), _jina_func("b")]
        matrix = build_symmetrized_matrix(functions, {"a": [1.0, 0.0]}, {"a": [1.0, 0.0]}, "hash")
        assert matrix[0, 1] == pytest.approx(0.0)


class TestJinaTexts:
    """Tests for the Jina nl2code query/passage input-text selection."""

    @staticmethod
    def test_nl2code_uses_docstring_with_signature_fallback() -> None:
        """nl2code query is the docstring, falling back to the signature text."""
        documented = FunctionInfo(
            name="a",
            file="f.py",
            start_line=1,
            end_line=2,
            loc=1,
            hash="a",
            text="x",
            text_for_embedding="def a(): ...",
            ast_text="def a():\n    return 1",
            docstring="Do the thing.",
        )
        undocumented = FunctionInfo(
            name="b",
            file="f.py",
            start_line=1,
            end_line=2,
            loc=1,
            hash="b",
            text="x",
            text_for_embedding="def b(): ...",
            ast_text="def b():\n    return 2",
            docstring="",
        )
        query_texts, passage_texts = _jina_texts([documented, undocumented], _JINA_TEXT_CFG)
        assert query_texts == ["Do the thing.", "def b(): ..."]
        assert passage_texts == [documented.ast_text, undocumented.ast_text]


def _combined_member_func(text_hash: str, ast_hash: str) -> FunctionInfo:
    """Build a minimal FunctionInfo carrying both combined-member hash keys.

    Returns
    -------
    FunctionInfo
        A minimal function keyed by *text_hash* and *ast_hash*.
    """
    return FunctionInfo(
        name="f",
        file="f.py",
        start_line=1,
        end_line=2,
        loc=1,
        hash=ast_hash,
        text="x",
        text_hash=text_hash,
    )


def _complete_member_baselines(text_hash: str, ast_hash: str) -> dict[str, object]:
    """Build baselines where every combined member cache covers one function.

    Returns
    -------
    dict[str, object]
        Baselines with empty ``function_hashes`` and all 14 member caches
        holding a vector under the hash matching each member's hash type.
    """
    baselines: dict[str, object] = {"function_hashes": {}}
    for cache_key in REGISTRY.combined_dependencies + REGISTRY.standalone_dependencies:
        entry = REGISTRY.by_cache_key(cache_key)
        content_hash = text_hash if entry.hash_type is HashType.TEXT else ast_hash
        baselines[cache_key] = {content_hash: [1.0, 0.0]}
    return baselines


class TestPopulateCombined:
    """Tests for the combined populate step (also used by test auto-population)."""

    @staticmethod
    def test_builds_from_live_functions_without_prior_function_hashes() -> None:
        """Combined embeddings are built for the passed functions even when function_hashes starts empty."""
        baselines = _complete_member_baselines("text1", "ast1")
        built = _populate_combined(baselines, [_combined_member_func("text1", "ast1")])
        assert built == 1
        combined = _get_embedding_cache(baselines, REGISTRY.combined.cache_key)
        assert "text1" in combined

    @staticmethod
    def test_records_function_hashes_for_live_functions() -> None:
        """The live functions' hash pairs are recorded so save_baselines persists them."""
        baselines = _complete_member_baselines("text1", "ast1")
        _ = _populate_combined(baselines, [_combined_member_func("text1", "ast1")])
        assert baselines["function_hashes"] == {
            "f.py:f:1": {"hash": "ast1", "text_hash": "text1"},
        }

    @staticmethod
    def test_requires_member_coverage_for_every_scanned_function() -> None:
        """A nonempty but incomplete member cache blocks Combined rebuild."""
        baselines = _complete_member_baselines("text1", "ast1")
        functions = [
            _combined_member_func("text1", "ast1"),
            _combined_member_func("text2", "ast2"),
        ]

        with pytest.raises(pytest.skip.Exception, match="every member cache"):
            _ = _populate_combined(baselines, functions)

    @staticmethod
    def test_partial_rebuild_preserves_unrelated_combined_vectors() -> None:
        """A scoped rebuild must not discard a vector belonging to another path."""
        baselines = _complete_member_baselines("text1", "ast1")
        baselines["function_hashes"] = {
            "other.py:other:1": {"hash": "ast-old", "text_hash": "text-old"},
        }
        baselines[REGISTRY.combined.cache_key] = {"text-old": [0.0, 1.0]}

        built = _populate_combined_scoped(
            baselines,
            [_combined_member_func("text1", "ast1")],
            replace_text_hashes={"text1"},
        )

        combined = _get_embedding_cache(baselines, REGISTRY.combined.cache_key)
        assert set(combined) == {"text-old", "text1"}
        assert combined["text-old"] == [0.0, 1.0]
        assert built == 2

    @staticmethod
    def test_partial_rebuild_removes_replaced_stale_combined_vector() -> None:
        """A stale vector inside the selected scope is not preserved."""
        baselines = _complete_member_baselines("text1", "ast1")
        baselines["function_hashes"] = {
            "selected.py:deleted:1": {"hash": "ast-old", "text_hash": "text-old"},
        }
        baselines[REGISTRY.combined.cache_key] = {"text-old": [0.0, 1.0]}

        _ = _populate_combined_scoped(
            baselines,
            [_combined_member_func("text1", "ast1")],
            replace_text_hashes={"text-old", "text1"},
        )

        combined = _get_embedding_cache(baselines, REGISTRY.combined.cache_key)
        assert set(combined) == {"text1"}


class TestPopulateEmbeddingsCommand:
    """Tests for the canonical per-function population orchestrator."""

    @staticmethod
    def test_cached_only_inspects_without_mutation_or_write(
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Inspection reads coverage but never updates hashes or saves caches."""
        function = _combined_member_func("text1", "ast1")
        function_hashes: dict[str, object] = {
            "old.py:f:1": {"hash": "old-a", "text_hash": "old-t"},
        }
        baselines: dict[str, object] = {
            "function_hashes": function_hashes,
            "openai_text_embeddings": {},
        }
        original_hashes = dict(function_hashes)
        monkeypatch.setattr(
            "pykissembed.similarity.populate_embeddings.load_baselines",
            lambda: baselines,
        )
        monkeypatch.setattr(
            "pykissembed.similarity.populate_embeddings.extract_all_function_infos",
            _scan_stub(function),
        )

        def fail_save(_baselines: dict[str, object]) -> None:
            pytest.fail("cached-only inspection must not write")

        def fail_fetch(*_args: object) -> int:
            pytest.fail("cached-only inspection reached a provider")

        monkeypatch.setattr(
            "pykissembed.similarity.populate_embeddings.save_baselines",
            fail_save,
        )
        monkeypatch.setitem(_PROVIDER_MAP, "openai-text", fail_fetch)

        populate_provider_embeddings("openai-text", cached_only=True)

        assert baselines["function_hashes"] == original_hashes
        assert "1 of 1 scanned functions missing" in capsys.readouterr().out

    @staticmethod
    def test_selected_unconfigured_provider_fails_without_write(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A missing provider credential is an actionable command failure."""
        function = _combined_member_func("text1", "ast1")
        baselines: dict[str, object] = {"function_hashes": {}, "openai_text_embeddings": {}}

        def fail_save(_baselines: dict[str, object]) -> None:
            pytest.fail("failed population must not write")

        monkeypatch.setattr(
            "pykissembed.similarity.populate_embeddings.load_baselines",
            lambda: baselines,
        )
        monkeypatch.setattr(
            "pykissembed.similarity.populate_embeddings.extract_all_function_infos",
            _scan_stub(function),
        )
        monkeypatch.setattr(
            "pykissembed.similarity.populate_embeddings.load_api_key_from_env",
            _stub(None),
        )
        monkeypatch.setattr(
            "pykissembed.similarity.populate_embeddings.save_baselines",
            fail_save,
        )

        with pytest.raises(PopulationError, match="OPENAI_API_KEY"):
            populate_provider_embeddings("openai-text")

    @staticmethod
    def test_scan_path_validation_and_overlap_collapse(tmp_path: Path) -> None:
        """Missing roots fail and selected parent roots subsume their children."""
        parent = tmp_path / "src"
        child = parent / "pkg"
        other = tmp_path / "other"
        child.mkdir(parents=True)
        other.mkdir()

        with pytest.raises(PopulationError, match="existing directories"):
            _ = _resolve_scan_directories([tmp_path / "missing"])

        source_file = parent / "module.py"
        _ = source_file.write_text("def f():\n    return 1\n", encoding="utf-8")
        with pytest.raises(PopulationError, match=r"module\.py"):
            _ = _resolve_scan_directories([parent, source_file])
        with pytest.raises(PopulationError, match="missing-child"):
            _ = _resolve_scan_directories([parent, parent / "missing-child"])

        assert _resolve_scan_directories([child, parent, other, child]) == [parent, other]

    @staticmethod
    def test_hash_sync_prunes_only_selected_scope(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Partial population removes stale in-scope identities, never unrelated ones."""
        source = tmp_path / "src"
        other = tmp_path / "other"
        source.mkdir()
        other.mkdir()
        _ = (tmp_path / "pyproject.toml").write_text(
            '[tool.pykissembed]\npaths = ["src"]\n',
            encoding="utf-8",
        )
        _ = (source / "module.py").write_text("def current():\n    return 1\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        functions = extract_function_infos_from_directories([source], min_loc=1)
        current_key = "src/module.py:current:1"
        baselines: dict[str, object] = {
            "function_hashes": {
                current_key: {"hash": "old", "text_hash": "old"},
                "src/module.py:deleted:20": {"hash": "stale", "text_hash": "stale"},
                "./src/module.py:legacy:30": {"hash": "legacy", "text_hash": "legacy"},
                "other/keep.py:keep:1": {"hash": "keep", "text_hash": "keep"},
            },
        }

        _synchronize_scanned_function_hashes(baselines, functions, [source])

        hashes = baselines["function_hashes"]
        assert is_str_object_dict(hashes)
        assert set(hashes) == {current_key, "other/keep.py:keep:1"}
        assert hashes[current_key] == {
            "hash": functions[0].hash,
            "text_hash": functions[0].text_hash,
        }

    @staticmethod
    def test_scoped_combined_replacement_retains_hash_used_outside_scope(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A duplicate text hash remains protected while an unscanned function uses it."""
        source = tmp_path / "src"
        source.mkdir()
        _ = (tmp_path / "pyproject.toml").write_text(
            '[tool.pykissembed]\npaths = ["src"]\n',
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)
        baselines: dict[str, object] = {
            "function_hashes": {
                "src/deleted.py:old:1": {"hash": "a-old", "text_hash": "shared"},
                "other/still_used.py:dup:1": {"hash": "a-other", "text_hash": "shared"},
                "src/only.py:old:1": {"hash": "a-only", "text_hash": "selected-only"},
            },
        }

        assert _scoped_text_hashes(baselines, [source]) == {"selected-only"}

    @staticmethod
    def test_all_fails_when_every_incomplete_route_is_unavailable(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """`all` cannot report success when no incomplete cache can advance."""
        module = importlib.import_module("pykissembed.similarity.populate_embeddings")

        def attempt(
            provider: str,
            _baselines: dict[str, object],
            _functions: list[FunctionInfo],
        ) -> tuple[int, str | None]:
            return 0, f"{provider}: credential unavailable"

        monkeypatch.setattr(module, "_attempt_network_provider", attempt)
        monkeypatch.setattr(module, "_combined_member_gaps", _positional_stub({"openai-text": 1}))
        monkeypatch.setattr(module, "_missing_for_provider", _positional_stub(1))

        with pytest.raises(PopulationError, match="No requested cache work"):
            _ = _populate_all({}, [_combined_member_func("text", "ast")])

    @staticmethod
    def test_all_keeps_successful_provider_work_when_other_routes_fail(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A successful route is retained while unavailable routes are reported."""
        module = importlib.import_module("pykissembed.similarity.populate_embeddings")
        calls = 0

        def attempt(
            provider: str,
            _baselines: dict[str, object],
            _functions: list[FunctionInfo],
        ) -> tuple[int, str | None]:
            nonlocal calls
            calls += 1
            if calls == 1:
                return 1, None
            return 0, f"{provider}: unavailable"

        monkeypatch.setattr(module, "_attempt_network_provider", attempt)
        monkeypatch.setattr(module, "_combined_member_gaps", _positional_stub({"openai-text": 1}))
        monkeypatch.setattr(module, "_missing_for_provider", _positional_stub(1))

        fetched, rebuilt, performed = _populate_all({}, [_combined_member_func("text", "ast")])

        assert (fetched, rebuilt, performed) == (1, 0, True)

    @staticmethod
    def _stub_population(
        monkeypatch: pytest.MonkeyPatch,
        *,
        fetched: int = 0,
        combined_missing: int = 0,
        sync_changes_hashes: bool = False,
    ) -> dict[str, int]:
        """Stub the population flow and return rebuild/save call counters.

        Returns
        -------
        dict[str, int]
            Mutable counters for Combined rebuilds and baseline saves.
        """
        module = importlib.import_module("pykissembed.similarity.populate_embeddings")
        calls = {"rebuild": 0, "save": 0}
        baselines: dict[str, object] = {"function_hashes": {}}

        def sync(*_args: object) -> None:
            if sync_changes_hashes:
                baselines["function_hashes"] = {"f.py:f:1": {"hash": "a", "text_hash": "t"}}

        def attempt(_provider: str, *_args: object) -> tuple[int, str | None]:
            return fetched, None

        def member_gaps(*_args: object) -> dict[str, int]:
            return {}

        def missing(_baselines: object, _functions: object, provider: str) -> int:
            return combined_missing if provider == "combined" else 0

        def rebuild(*_args: object, **_kwargs: object) -> int:
            calls["rebuild"] += 1
            return 7

        def save(_baselines: object) -> None:
            calls["save"] += 1

        monkeypatch.setattr(module, "load_baselines", lambda: baselines)
        monkeypatch.setattr(
            module,
            "extract_all_function_infos",
            _scan_stub(_combined_member_func("text", "ast")),
        )
        monkeypatch.setattr(module, "_synchronize_scanned_function_hashes", sync)
        monkeypatch.setattr(module, "_attempt_network_provider", attempt)
        monkeypatch.setattr(module, "_combined_member_gaps", member_gaps)
        monkeypatch.setattr(module, "_missing_for_provider", missing)
        monkeypatch.setattr(module, "_populate_combined_scoped", rebuild)
        monkeypatch.setattr(module, "save_baselines", save)
        return calls

    @staticmethod
    def test_all_is_noop_when_everything_is_cached(
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Complete caches and unchanged hashes skip the rebuild and the save."""
        calls = TestPopulateEmbeddingsCommand._stub_population(monkeypatch)

        populate_provider_embeddings("all")

        out = capsys.readouterr().out
        assert calls == {"rebuild": 0, "save": 0}
        assert "combined: all scanned functions already cached" in out
        assert "No cache changes to save." in out

    @staticmethod
    def test_all_rebuilds_when_combined_is_incomplete(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A Combined cache missing a scanned function is rebuilt and saved."""
        calls = TestPopulateEmbeddingsCommand._stub_population(monkeypatch, combined_missing=1)

        populate_provider_embeddings("all")

        assert calls == {"rebuild": 1, "save": 1}

    @staticmethod
    def test_all_rebuilds_when_function_hashes_change(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A changed function-hash map forces the rebuild and the save."""
        calls = TestPopulateEmbeddingsCommand._stub_population(monkeypatch, sync_changes_hashes=True)

        populate_provider_embeddings("all")

        assert calls == {"rebuild": 1, "save": 1}

    @staticmethod
    def test_all_reports_fetched_vectors_not_combined_size(
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Newly fetched vectors force the rebuild and are counted separately."""
        calls = TestPopulateEmbeddingsCommand._stub_population(monkeypatch, fetched=2)

        populate_provider_embeddings("all")

        assert calls == {"rebuild": 1, "save": 1}
        fetched = 2 * len(_NETWORK_PROVIDERS)
        assert f"Saving cache state ({fetched} fetched, 7 combined rebuilt)" in (
            capsys.readouterr().out
        )

    @staticmethod
    def test_combined_provider_always_rebuilds(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An explicit `combined` request rebuilds even when caches are complete."""
        calls = TestPopulateEmbeddingsCommand._stub_population(monkeypatch)

        populate_provider_embeddings("combined")

        assert calls == {"rebuild": 1, "save": 1}

    @staticmethod
    def test_all_canonical_variants_retain_expected_transport_families(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Every text/AST CLI variant delegates to its locked provider family."""
        module = importlib.import_module("pykissembed.similarity.populate_embeddings")
        captured: list[str] = []

        def capture_provider(
            _baselines: dict[str, object],
            _functions: list[FunctionInfo],
            cfg: _ProviderCfg,
        ) -> int:
            captured.append(cfg.provider)
            return 0

        def capture_jina(
            _baselines: dict[str, object],
            _functions: list[FunctionInfo],
            _cfg: _JinaCfg,
        ) -> int:
            captured.append("jina")
            return 0

        monkeypatch.setattr(module, "_populate_provider", capture_provider)
        monkeypatch.setattr(module, "_populate_jina", capture_jina)
        expected = {
            "openai-text": "openai",
            "openai-ast": "openai",
            "codestral-text": "codestral",
            "codestral-ast": "codestral",
            "voyage-text": "voyage",
            "voyage-ast": "voyage",
            "gemini-text": "gemini",
            "gemini-ast": "gemini",
            "qwen-text": "qwen",
            "qwen-ast": "qwen",
            "jina-text": "jina",
            "jina-ast": "jina",
        }

        for name, family in expected.items():
            captured.clear()
            _ = _PROVIDER_MAP[name]({}, [])
            assert captured == [family]


def _text_func(name: str, start_line: int, text_for_embedding: str) -> FunctionInfo:
    """Build a one-line FunctionInfo in ``pkg/record.py`` with hashes derived from *name*.

    Returns
    -------
    FunctionInfo
        A function named *name* on line *start_line* whose text to embed is
        *text_for_embedding*, with ``text_hash`` ``t-<name>`` (the text cache
        key) and ``hash`` ``a-<name>``.
    """
    return FunctionInfo(
        name=name,
        file="pkg/record.py",
        start_line=start_line,
        end_line=start_line,
        loc=1,
        hash=f"a-{name}",
        text="x",
        text_for_embedding=text_for_embedding,
        text_hash=f"t-{name}",
    )


class TestPopulateProviderBlankText:
    """A blank text is named and kept out of the provider request."""

    @staticmethod
    def test_blank_text_is_named_and_the_rest_cached(
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A whitespace-only text is skipped with a notice naming it, and the rest of the batch is still embedded.

        Only the non-blank text is sent, in one request, and only its vector
        is cached.
        """
        sent: list[list[str]] = []

        def fake_batch(texts: list[str], **_kwargs: object) -> list[list[float]]:
            sent.append(texts)
            return [[1.0, 0.0] for _ in texts]

        monkeypatch.setattr(
            "pykissembed.similarity.populate_embeddings.load_api_key_from_env",
            _stub("sk-" + "x" * 32),
        )
        monkeypatch.setattr(
            "pykissembed.similarity.populate_embeddings.get_embeddings_batch",
            fake_batch,
        )
        baselines: dict[str, object] = {"openai_text_embeddings": {}}
        functions = [
            _text_func("__enter__", 7, " \n"),
            _text_func("size", 9, "def size(self) -> int: return 1"),
        ]

        assert _PROVIDER_MAP["openai-text"](baselines, functions) == 1

        assert sent == [["def size(self) -> int: return 1"]]
        assert baselines["openai_text_embeddings"] == {"t-size": [1.0, 0.0]}
        out = capsys.readouterr().out
        assert "OpenAI-Text: skipping pkg/record.py:7 __enter__ — its text is empty" in out
        assert "fetching embeddings for 1 functions" in out

    @staticmethod
    def test_only_blank_texts_make_no_request(
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """With nothing left to send, the provider is not called at all."""

        def fail_batch(*_args: object, **_kwargs: object) -> list[list[float]]:
            pytest.fail("a batch of only blank texts reached the provider")

        monkeypatch.setattr(
            "pykissembed.similarity.populate_embeddings.load_api_key_from_env",
            _stub("sk-" + "x" * 32),
        )
        monkeypatch.setattr(
            "pykissembed.similarity.populate_embeddings.get_embeddings_batch",
            fail_batch,
        )
        baselines: dict[str, object] = {"openai_text_embeddings": {}}

        assert _PROVIDER_MAP["openai-text"](baselines, [_text_func("size", 4, "")]) == 0

        assert baselines["openai_text_embeddings"] == {}
        assert "skipping pkg/record.py:4 size — its text is empty" in capsys.readouterr().out


class TestCliProviderName:
    """Tests for the cache-key to CLI provider-name mapping."""

    @staticmethod
    def test_maps_cosine_and_raw_jina_cache_keys() -> None:
        """Cosine keys drop the suffix; raw Jina keys fold onto their variant."""
        assert cli_provider_name("qwen_text_embeddings") == "qwen-text"
        assert cli_provider_name("jina_text_query_embeddings") == "jina-text"
        assert cli_provider_name("jina_ast_passage_embeddings") == "jina-ast"
        assert cli_provider_name("combined_embeddings") == "combined"


class TestSkipMissingEmbeddings:
    """Tests for the missing-embeddings skip diagnosis."""

    @staticmethod
    def _skip_message(
        baselines: dict[str, object],
        uncached: list[FunctionInfo],
        provider: ProviderEntry,
        total: int,
    ) -> str:
        """Run the skip helper and capture its message.

        Returns
        -------
        str
            The pytest.skip message raised by the helper.
        """
        with pytest.raises(pytest.skip.Exception) as excinfo:
            similarity_checks._skip_missing_embeddings(  # ruff:ignore[private-member-access]
                baselines,
                uncached,
                provider,
                total=total,
            )
        return str(excinfo.value)

    def test_all_functions_missing_omits_function_list(self) -> None:
        """When every function is uncached, say so instead of listing names."""
        uncached = [_combined_member_func(f"t{i}", f"a{i}") for i in range(2)]
        message = self._skip_message({}, uncached, OPENAI_TEXT_PROVIDER, total=2)
        assert "All 2 functions lack cached OpenAI-Text embeddings" in message
        assert "f.py" not in message
        assert "populate-embeddings --provider openai-text" in message

    def test_partial_missing_lists_functions(self) -> None:
        """A partial gap names the affected functions."""
        uncached = [_combined_member_func("t1", "a1")]
        message = self._skip_message({}, uncached, OPENAI_TEXT_PROVIDER, total=5)
        assert "1 of 5 functions lack cached OpenAI-Text embeddings" in message
        assert "f.py:f" in message

    def test_member_gaps_name_the_providers_to_populate(self) -> None:
        """Combined skips point at the member providers that are missing."""
        baselines = _complete_member_baselines("t1", "a1")
        baselines["qwen_text_embeddings"] = {}
        baselines["jina_ast_query_embeddings"] = {}
        uncached = [_combined_member_func("t1", "a1")]
        message = self._skip_message(
            baselines,
            uncached,
            similarity_checks.COMBINED_PROVIDER,
            total=5,
        )
        assert "qwen-text: 1" in message
        assert "jina-ast: 1" in message
        assert "populate-embeddings --provider <name>" in message

    def test_complete_members_suggest_rerun_without_cached_only(self) -> None:
        """With all members cached, the skip explains combined rebuilds locally."""
        baselines = _complete_member_baselines("t1", "a1")
        uncached = [_combined_member_func("t1", "a1")]
        message = self._skip_message(
            baselines,
            uncached,
            similarity_checks.COMBINED_PROVIDER,
            total=5,
        )
        assert "--cached-only" in message


class TestAutoPopulateMissingEmbeddings:
    """Tests for automatic population when cache-only mode is disabled."""

    @staticmethod
    def test_provider_workflow_populates_missing_embeddings(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A non-Jina provider populates missing cache entries by default."""
        functions = [
            FunctionInfo(
                name=f"function_{index}",
                file="module.py",
                start_line=index + 1,
                end_line=index + 1,
                loc=1,
                hash=f"ast-{index}",
                text="pass",
                text_hash=f"text-{index}",
            )
            for index in range(2)
        ]
        baselines: dict[str, object] = {OPENAI_TEXT_PROVIDER.cache_key: {}}
        requested_providers: list[str] = []
        populated_counts: list[int] = []
        saved: list[dict[str, object]] = []

        def fake_populate(
            target_baselines: dict[str, object],
            target_functions: list[FunctionInfo],
        ) -> int:
            populated_counts.append(len(target_functions))
            target_baselines[OPENAI_TEXT_PROVIDER.cache_key] = {
                function.text_hash: [float(index), float(1 - index)]
                for index, function in enumerate(target_functions)
            }
            return len(target_functions)

        def fake_get_provider_populator(name: str):
            requested_providers.append(name)
            return fake_populate

        monkeypatch.setattr(similarity_checks, "load_provider_embeddings", _positional_stub(None))
        monkeypatch.setattr(
            similarity_checks,
            "get_provider_populator",
            fake_get_provider_populator,
        )
        monkeypatch.setattr(similarity_checks, "save_baselines", saved.append)
        monkeypatch.setattr(
            similarity_checks,
            "fit_pca",
            _stub((None, 0, False)),
        )

        similarity_checks.run_provider_similarity_checks(
            baselines=baselines,
            functions=functions,
            update_baselines=False,
            cached_only=False,
            provider=OPENAI_TEXT_PROVIDER,
            threshold_pair=1.1,
            threshold_neighbor=1.1,
            load_complexity_maps_fn=lambda: ({}, {}),
        )

        assert requested_providers == ["openai-text"]
        assert populated_counts == [2]
        assert saved == [baselines]
        assert all(function.embedding is not None for function in functions)

    @staticmethod
    def test_jina_workflow_populates_missing_embeddings(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A Jina provider populates both missing raw caches by default."""
        provider = similarity_checks.JINA_TEXT_PROVIDER
        query_key = f"{provider.name}_query_embeddings"
        passage_key = f"{provider.name}_passage_embeddings"
        functions = [
            FunctionInfo(
                name=f"function_{index}",
                file="module.py",
                start_line=index + 1,
                end_line=index + 1,
                loc=1,
                hash=f"ast-{index}",
                text="pass",
                text_hash=f"text-{index}",
            )
            for index in range(2)
        ]
        baselines: dict[str, object] = {query_key: {}, passage_key: {}}
        requested_providers: list[str] = []
        populated_counts: list[int] = []
        saved: list[dict[str, object]] = []

        def fake_populate(
            target_baselines: dict[str, object],
            target_functions: list[FunctionInfo],
        ) -> int:
            populated_counts.append(len(target_functions))
            target_baselines[query_key] = {
                function.text_hash: [float(index), float(1 - index)]
                for index, function in enumerate(target_functions)
            }
            target_baselines[passage_key] = {
                function.text_hash: [float(index), float(1 - index)]
                for index, function in enumerate(target_functions)
            }
            return len(target_functions)

        def fake_get_provider_populator(name: str):
            requested_providers.append(name)
            return fake_populate

        monkeypatch.setattr(similarity_checks, "load_provider_embeddings", _positional_stub(None))
        monkeypatch.setattr(
            similarity_checks,
            "get_provider_populator",
            fake_get_provider_populator,
        )
        monkeypatch.setattr(similarity_checks, "save_baselines", saved.append)

        similarity_checks.run_jina_similarity_checks(
            baselines=baselines,
            functions=functions,
            update_baselines=False,
            cached_only=False,
            provider=provider,
            threshold_pair=1.1,
            threshold_neighbor=1.1,
            load_complexity_maps_fn=lambda: ({}, {}),
        )

        assert requested_providers == ["jina-text"]
        assert populated_counts == [2]
        assert saved == [baselines]


class TestRefactorIndex:
    """Tests for refactor index computation."""

    @staticmethod
    def test_similarity_matrix_shape() -> None:
        """Similarity matrix is square with zero diagonal."""
        funcs = [
            FunctionInfo(
                name=f"f{i}",
                file=f"file{i}.py",
                start_line=1,
                end_line=10,
                loc=5,
                hash=f"hash{i}",
                text="text",
                embedding=[1.0, 0.0, 0.0],
            )
            for i in range(3)
        ]
        matrix = compute_similarity_matrix(funcs)
        assert matrix.shape == (3, 3)
        # Diagonal should be zero
        for i in range(3):
            assert matrix[i, i] == pytest.approx(0.0)

    @staticmethod
    def test_max_similarities() -> None:
        """Max similarities returns per-row max."""
        matrix = np.array([[0.0, 0.5, 0.8], [0.5, 0.0, 0.3], [0.8, 0.3, 0.0]], dtype=np.float32)
        max_sims = compute_max_similarities(matrix)
        assert max_sims[0] == pytest.approx(0.8)
        assert max_sims[1] == pytest.approx(0.5)
        assert max_sims[2] == pytest.approx(0.8)

    @staticmethod
    def test_similarity_indices_formula() -> None:
        """Similarity index = 25.403 * max_sim^5."""
        max_sims = np.array([1.0, 0.5], dtype=np.float64)
        indices = compute_similarity_indices(max_sims)
        assert indices[0] == pytest.approx(25.403)
        assert indices[1] == pytest.approx(25.403 * 0.5**5)

    @staticmethod
    def test_refactor_indices_formula() -> None:
        """Refactor index = 0.25*CC + 0.15*COG + 0.6*similarity_index."""
        cc = np.array([10.0], dtype=np.float32)
        cog = np.array([5.0], dtype=np.float32)
        sim_idx = np.array([20.0], dtype=np.float64)
        result = compute_refactor_indices(cc, cog, sim_idx)
        expected = 0.25 * 10.0 + 0.15 * 5.0 + 0.6 * 20.0
        assert result[0] == pytest.approx(expected)


class TestMaxSimilaritiesExcluding:
    """``_max_similarities_excluding`` must equal zeroing every excluded cell.

    The check walks each row from its top score instead of testing all N^2/2
    pairs; these tests pin it to the exhaustive version it replaced.
    """

    @staticmethod
    def zero_then_max(
        matrix: npt.NDArray[np.float32],
        functions: list[FunctionInfo],
        excluded_file_pairs: list[list[str]],
        excluded_function_pairs: list[list[str]],
        proximity: int,
    ) -> npt.NDArray[np.float64]:
        """Zero every excluded cell, then take each row's maximum.

        Parameters
        ----------
        matrix : npt.NDArray[np.float32]
            Similarity matrix; copied rather than modified.
        functions : list[FunctionInfo]
            Functions indexing the matrix.
        excluded_file_pairs : list[list[str]]
            File pairs whose similarities are zeroed.
        excluded_function_pairs : list[list[str]]
            Function pairs whose similarities are zeroed.
        proximity : int
            Max source lines between a class and a nearby function.

        Returns
        -------
        npt.NDArray[np.float64]
            Per-function maximum similarity.
        """
        zeroed = matrix.copy()
        for i, func_a in enumerate(functions):
            for j in range(i + 1, len(functions)):
                if is_excluded_pair(
                    func_a,
                    functions[j],
                    excluded_file_pairs,
                    excluded_function_pairs,
                    proximity,
                ):
                    zeroed[i, j] = np.float32(0.0)
                    zeroed[j, i] = np.float32(0.0)
        return compute_max_similarities(zeroed)

    @staticmethod
    def make(count: int, seed: int) -> list[FunctionInfo]:
        """Build same-file class/method neighbours with duplicated embeddings.

        Every other function is a class and shares its predecessor's vector, so
        a row's highest-scoring pairs are the excluded ones — the case that
        forces the row walk to iterate rather than stop immediately.

        Parameters
        ----------
        count : int
            Number of functions to build.
        seed : int
            Seed for the random generator.

        Returns
        -------
        list[FunctionInfo]
            The generated functions.
        """
        rng = np.random.default_rng(seed)
        funcs: list[FunctionInfo] = []
        for i in range(count):
            previous = funcs[-1].embedding if funcs else None
            vec = (
                previous
                if i % 3 == 0 and previous is not None
                else [rng.standard_normal() for _ in range(24)]
            )
            funcs.append(
                FunctionInfo(
                    name=f"f{i}",
                    file=f"m{i % 3}.py",
                    start_line=i * 6,
                    end_line=i * 6 + 4,
                    loc=4,
                    hash=f"h{i}",
                    text="class C:\n    pass" if i % 2 else "def f():\n    pass",
                    embedding=vec,
                )
            )
        return funcs

    @staticmethod
    @pytest.mark.parametrize(
        ("excluded_file_pairs", "excluded_function_pairs", "proximity"),
        [
            ([], [], 0),
            ([], [], 2),
            ([["m0", "m1"]], [], 0),
            ([], [["f1", "f2"]], 0),
            ([["m0", "m2"]], [["f3", "f4"]], 2),
        ],
    )
    def test_matches_exhaustive_zeroing(
        excluded_file_pairs: list[list[str]],
        excluded_function_pairs: list[list[str]],
        proximity: int,
    ) -> None:
        """Row walk and exhaustive zeroing give identical maxima."""
        cls = TestMaxSimilaritiesExcluding
        funcs = cls.make(60, seed=13)
        matrix = compute_similarity_matrix(funcs)
        expected = cls.zero_then_max(
            matrix, funcs, excluded_file_pairs, excluded_function_pairs, proximity
        )
        actual = refactor_index._max_similarities_excluding(  # ruff:ignore[private-member-access]
            matrix, funcs, excluded_file_pairs, excluded_function_pairs, proximity
        )
        assert np.array_equal(actual, expected)

    @staticmethod
    def test_does_not_mutate_the_matrix() -> None:
        """The similarity matrix is read, never zeroed in place."""
        cls = TestMaxSimilaritiesExcluding
        funcs = cls.make(20, seed=4)
        matrix = compute_similarity_matrix(funcs)
        before = matrix.copy()
        _ = refactor_index._max_similarities_excluding(  # ruff:ignore[private-member-access]
            matrix, funcs, [], [], 2
        )
        assert np.array_equal(matrix, before)


class TestFindViolationsMatchesPerPairCosine:
    """``_find_matrix_violations`` must agree with a naive per-pair cosine sweep.

    The check runs on one normalise-and-matmul instead of ~N^2/2 calls to
    ``compute_cosine_similarity``; these tests pin the two to the same output.
    """

    @staticmethod
    def make(count: int, dim: int, seed: int, *, missing: bool = False) -> list[FunctionInfo]:
        """Build functions with random embeddings and planted near-duplicates.

        Parameters
        ----------
        count : int
            Number of functions to build.
        dim : int
            Embedding width.
        seed : int
            Seed for the random generator.
        missing : bool
            When True, every fifth function is left without an embedding.

        Returns
        -------
        list[FunctionInfo]
            The generated functions.
        """
        rng = np.random.default_rng(seed)
        funcs: list[FunctionInfo] = []
        for i in range(count):
            vec = [rng.standard_normal() for _ in range(dim)]
            previous = funcs[-1].embedding if funcs else None
            if i % 4 == 3 and previous is not None:
                # A planted near-duplicate, so the thresholds actually fire.
                noise = [rng.standard_normal() * 0.01 for _ in range(dim)]
                vec = [v + n for v, n in zip(previous, noise, strict=True)]
            funcs.append(
                FunctionInfo(
                    name=f"f{i}",
                    file=f"mod{i % 3}.py",
                    start_line=i * 10,
                    end_line=i * 10 + 8,
                    loc=8,
                    hash=f"h{i}",
                    text="class C:" if i % 5 == 0 else "def f():",
                    embedding=None if missing and i % 5 == 4 else vec,
                )
            )
        return funcs

    @staticmethod
    def reference(
        functions: list[FunctionInfo],
        threshold_pair: float,
        threshold_neighbor: float,
        proximity: int,
    ) -> tuple[list[str], list[str]]:
        """Score every pair one at a time, the way the check used to.

        Parameters
        ----------
        functions : list[FunctionInfo]
            Functions under comparison.
        threshold_pair : float
            Similarity at or above which a pair violation is recorded.
        threshold_neighbor : float
            Similarity at or above which a function counts as a neighbor.
        proximity : int
            Max source lines between a class and a nearby function.

        Returns
        -------
        tuple[list[str], list[str]]
            Tuple of (pair violation messages, neighbor violation messages).
        """
        pair_violations: list[str] = []
        neighbor_violations: list[str] = []
        for i, func_a in enumerate(functions):
            if func_a.embedding is None:
                continue
            entries: list[tuple[str, str, int, float]] = []
            for j, func_b in enumerate(functions):
                if i >= j or func_b.embedding is None:
                    continue
                if is_excluded_pair(func_a, func_b, [], [], proximity):
                    continue
                score = compute_cosine_similarity(func_a.embedding, func_b.embedding)
                if score >= threshold_pair:
                    pair_violations.append(
                        similarity_checks._format_pair_violation(  # ruff:ignore[private-member-access]
                            func_a, func_b, score
                        )
                    )
                if score >= threshold_neighbor:
                    entries.append((func_b.file, func_b.name, func_b.start_line, score))
            if len(entries) >= 2:
                neighbor_violations.append(
                    similarity_checks._format_neighbor_violation(  # ruff:ignore[private-member-access]
                        func_a, entries
                    )
                )
        return pair_violations, neighbor_violations

    @staticmethod
    @pytest.mark.parametrize("missing", [False, True])
    @pytest.mark.parametrize(("threshold_pair", "threshold_neighbor"), [(0.9, 0.8), (0.3, 0.2)])
    @pytest.mark.parametrize("proximity", [0, 1])
    def test_matches_reference(
        *,
        missing: bool,
        threshold_pair: float,
        threshold_neighbor: float,
        proximity: int,
    ) -> None:
        """Matrix path and per-pair sweep produce identical violations."""
        cls = TestFindViolationsMatchesPerPairCosine
        funcs = cls.make(40, 16, seed=7, missing=missing)
        expected = cls.reference(funcs, threshold_pair, threshold_neighbor, proximity)
        actual = similarity_checks._find_matrix_violations(  # ruff:ignore[private-member-access]
            funcs,
            compute_similarity_matrix(funcs),
            threshold_pair,
            threshold_neighbor,
            class_function_proximity=proximity,
        )
        assert actual == expected

    @staticmethod
    @pytest.mark.parametrize("count", [0, 1])
    def test_degenerate_inputs(count: int) -> None:
        """Zero or one function yields no violations and no exception."""
        cls = TestFindViolationsMatchesPerPairCosine
        funcs = cls.make(count, 8, seed=3)
        assert similarity_checks._find_matrix_violations(  # ruff:ignore[private-member-access]
            funcs, compute_similarity_matrix(funcs), 0.1, 0.1
        ) == ([], [])

    @staticmethod
    def test_pca_width_embeddings_with_a_missing_one() -> None:
        """A missing embedding pads to the real width, not a fixed 3072."""
        cls = TestFindViolationsMatchesPerPairCosine
        funcs = cls.make(6, 5, seed=11, missing=True)
        assert any(f.embedding is None for f in funcs)
        matrix = compute_similarity_matrix(funcs)
        assert matrix.shape == (6, 6)


class TestFlaggedEdges:
    """Tests for the structured pairs recorded alongside violation messages."""

    @staticmethod
    @pytest.mark.parametrize(
        ("cos_ab", "cos_ac", "expected"),
        [
            (0.95, 0.1, [("a", "b")]),
            (0.85, 0.85, [("a", "b"), ("a", "c")]),
            (0.95, 0.85, [("a", "b"), ("a", "c")]),
            (0.85, 0.1, []),
        ],
        ids=["pair", "neighbors", "pair-inside-neighbors-once", "single-neighbor"],
    )
    def test_records_each_violating_edge_once(
        monkeypatch: pytest.MonkeyPatch,
        cos_ab: float,
        cos_ac: float,
        expected: list[tuple[str, str]],
    ) -> None:
        """Pair edges and clustered neighbor edges are recorded without repeats."""
        # b and c sit on opposite sides of a, so they are never similar themselves.
        vectors = {
            "a": [1.0, 0.0],
            "b": [cos_ab, math.sqrt(1 - cos_ab**2)],
            "c": [cos_ac, -math.sqrt(1 - cos_ac**2)],
        }
        functions = [
            FunctionInfo(
                name=name,
                file=f"{name}.py",
                start_line=1,
                end_line=2,
                loc=2,
                hash=f"hash-{name}",
                text="pass",
                text_hash=f"text-{name}",
            )
            for name in vectors
        ]
        baselines: dict[str, object] = {
            "config": {},
            OPENAI_TEXT_PROVIDER.cache_key: {
                f"text-{name}": vector for name, vector in vectors.items()
            },
        }
        monkeypatch.setattr(similarity_checks, "load_provider_embeddings", _positional_stub(None))
        monkeypatch.setattr(similarity_checks, "fit_pca", _stub((None, 0, False)))
        monkeypatch.setattr(similarity_checks, "_report_violations", _stub(None))
        flagged: list[FlaggedEdge] = []

        similarity_checks.run_provider_similarity_checks(
            baselines=baselines,
            functions=functions,
            update_baselines=False,
            cached_only=True,
            provider=OPENAI_TEXT_PROVIDER,
            threshold_pair=0.9,
            threshold_neighbor=0.8,
            load_complexity_maps_fn=lambda: ({}, {}),
            flagged=flagged,
        )

        assert [(first.name, second.name) for first, second, _ in flagged] == expected


class TestProviderConsolidationReview:
    """Tests for routing provider failures through the Jev review."""

    FUNCTION: ClassVar[FunctionInfo] = FunctionInfo(
        name="alpha",
        file="alpha.py",
        start_line=1,
        end_line=2,
        loc=2,
        hash="hash-alpha",
        text="pass",
    )

    @classmethod
    def install_providers(
        cls,
        monkeypatch: pytest.MonkeyPatch,
        *,
        record_edge: bool = True,
        crash: bool = False,
    ) -> None:
        """Make OpenAI-Text fail on a pair and optionally crash Voyage-Text."""

        def fake_run(
            provider: ProviderEntry,
            *_: object,
            flagged: list[FlaggedEdge] | None = None,
            **_kwargs: object,
        ) -> None:
            if crash and provider.label == "Voyage-Text":
                message = "voyage exploded"
                raise RuntimeError(message)
            if provider.label == "OpenAI-Text":
                if record_edge and flagged is not None:
                    flagged.append((cls.FUNCTION, cls.FUNCTION, 0.99))
                pytest.fail("embedding detail with refactor priority", pytrace=False)

        monkeypatch.setattr(code_similarity, "_run_similarity_test", fake_run)

    @classmethod
    def run_gate(cls, baselines: dict[str, object] | None = None) -> None:
        """Call the parallel provider test directly."""
        code_similarity.test_providers_parallel(
            {"config": {}} if baselines is None else baselines,
            [cls.FUNCTION],
            {},
            [],
            update_baselines=False,
            cached_only=True,
            jev_review_cached_only=True,
        )

    @staticmethod
    @pytest.mark.parametrize(
        ("expression", "excluded"),
        [
            ("", False),
            ("not live and not slow", False),
            ("similarity", False),
            ("not jev", True),
            ("similarity and not jev", True),
            ("not (jev or lint)", True),
        ],
    )
    def test_marker_expression_detects_jev_opt_out(expression: str, *, excluded: bool) -> None:
        """Only an expression that rejects ``jev`` opts this test out of Jev."""
        assert _excludes_jev(expression, {"similarity"}) is excluded

    @classmethod
    def test_jev_opt_out_keeps_review_offline(cls, monkeypatch: pytest.MonkeyPatch) -> None:
        """Embedding population can stay on while the review makes no requests."""
        cls.install_providers(monkeypatch)
        modes: list[bool] = []

        def fake_triage(*_: object, cached_only: bool, **_kwargs: object) -> None:
            modes.append(cached_only)

        monkeypatch.setattr(code_similarity, "triage_flagged_pairs", fake_triage)

        code_similarity.test_providers_parallel(
            {"config": {}},
            [cls.FUNCTION],
            {},
            [],
            update_baselines=False,
            cached_only=False,
            jev_review_cached_only=True,
        )

        assert modes == [True]

    @classmethod
    def test_cleared_pairs_pass_the_gate(cls, monkeypatch: pytest.MonkeyPatch) -> None:
        """A provider failure disappears when every flagged pair clears."""
        cls.install_providers(monkeypatch)
        monkeypatch.setattr(code_similarity, "triage_flagged_pairs", _stub(None))

        cls.run_gate()

    @classmethod
    def test_confirmed_pair_fails_with_report(cls, monkeypatch: pytest.MonkeyPatch) -> None:
        """A confirmed pair shows the review and the original provider detail."""
        cls.install_providers(monkeypatch)
        monkeypatch.setattr(code_similarity, "triage_flagged_pairs", _stub("REVIEW REPORT"))

        with pytest.raises(pytest.fail.Exception) as failure:
            cls.run_gate()

        assert "REVIEW REPORT" in str(failure.value)
        assert "embedding detail with refactor priority" in str(failure.value)

    @classmethod
    def test_configured_fail_score_reaches_the_review(
        cls, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The bar comes from the similarity config and is clamped to the rubric."""
        cls.install_providers(monkeypatch)
        scores: list[float] = []

        def fake_triage(*_: object, fail_score: float, **_kwargs: object) -> None:
            scores.append(fail_score)

        monkeypatch.setattr(code_similarity, "triage_flagged_pairs", fake_triage)

        cls.run_gate({"config": {"consolidation_fail_score": 2.5}})
        cls.run_gate({"config": {"consolidation_fail_score": 9}})
        cls.run_gate({"config": {}})

        assert scores == [2.5, 3.0, 1.0]

    @classmethod
    def test_provider_crash_survives_cleared_pairs(
        cls, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A crashed provider still fails the gate after pairs clear."""
        cls.install_providers(monkeypatch, crash=True)
        monkeypatch.setattr(code_similarity, "triage_flagged_pairs", _stub(None))

        with pytest.raises(pytest.fail.Exception, match="Provider failures") as failure:
            cls.run_gate()

        assert "voyage exploded" in str(failure.value)

    @classmethod
    def test_failure_without_edges_is_a_provider_error(
        cls, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failure with no recorded pair cannot be cleared by the review."""
        cls.install_providers(monkeypatch, record_edge=False)
        monkeypatch.setattr(code_similarity, "triage_flagged_pairs", _stub(None))

        with pytest.raises(pytest.fail.Exception, match="Provider failures"):
            cls.run_gate()

    @classmethod
    def install_combined(
        cls, monkeypatch: pytest.MonkeyPatch, *, record_edge: bool = True
    ) -> None:
        """Make the combined provider fail, optionally with a flagged pair."""

        def fake_run(
            *_: object,
            flagged: list[FlaggedEdge] | None = None,
            **_kwargs: object,
        ) -> None:
            if record_edge and flagged is not None:
                flagged.append((cls.FUNCTION, cls.FUNCTION, 0.99))
            pytest.fail("combined detail", pytrace=False)

        monkeypatch.setattr(code_similarity, "_run_similarity_test", fake_run)

    @classmethod
    def run_combined(cls, *, jev_review_cached_only: bool = True) -> None:
        """Call the combined similarity test directly."""
        code_similarity.test_combined_similarity(
            {"config": {}},
            [cls.FUNCTION],
            {},
            [],
            update_baselines=False,
            cached_only=False,
            jev_review_cached_only=jev_review_cached_only,
        )

    @classmethod
    def test_combined_cleared_pairs_pass(cls, monkeypatch: pytest.MonkeyPatch) -> None:
        """A combined failure disappears when every flagged pair clears."""
        cls.install_combined(monkeypatch)
        monkeypatch.setattr(code_similarity, "triage_flagged_pairs", _stub(None))

        cls.run_combined()

    @classmethod
    def test_combined_confirmed_pair_fails_with_report(
        cls, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A confirmed combined pair shows the review and the original detail."""
        cls.install_combined(monkeypatch)
        monkeypatch.setattr(code_similarity, "triage_flagged_pairs", _stub("REVIEW REPORT"))

        with pytest.raises(pytest.fail.Exception) as failure:
            cls.run_combined()

        assert "REVIEW REPORT" in str(failure.value)
        assert "combined detail" in str(failure.value)

    @classmethod
    def test_combined_failure_without_edges_is_kept(
        cls, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A combined failure with no recorded pair cannot be cleared."""
        cls.install_combined(monkeypatch, record_edge=False)
        monkeypatch.setattr(code_similarity, "triage_flagged_pairs", _stub(None))

        with pytest.raises(pytest.fail.Exception, match="combined detail"):
            cls.run_combined()

    @classmethod
    def test_combined_crash_is_reported_as_provider_failure(
        cls, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The combined check reports a crash the same way as the other providers."""

        def crash(*_: object, **_kwargs: object) -> None:
            message = "combined exploded"
            raise RuntimeError(message)

        monkeypatch.setattr(code_similarity, "_run_similarity_test", crash)

        with pytest.raises(pytest.fail.Exception, match="Provider failures") as failure:
            cls.run_combined()

        assert "Combined: combined exploded" in str(failure.value)

    @classmethod
    def test_combined_skip_keeps_its_reason(cls, monkeypatch: pytest.MonkeyPatch) -> None:
        """A skipped combined provider skips the test and names why."""

        def skip(*_: object, **_kwargs: object) -> None:
            pytest.skip("combined embeddings missing")

        monkeypatch.setattr(code_similarity, "_run_similarity_test", skip)

        with pytest.raises(pytest.skip.Exception, match="combined embeddings missing") as outcome:
            cls.run_combined()

        assert "All providers skipped" in str(outcome.value)

    @classmethod
    @pytest.mark.parametrize("offline", [True, False])
    def test_combined_review_honors_jev_opt_out(
        cls, monkeypatch: pytest.MonkeyPatch, *, offline: bool
    ) -> None:
        """The combined review follows the Jev opt-out, not the embedding setting."""
        cls.install_combined(monkeypatch)
        modes: list[bool] = []

        def fake_triage(*_: object, cached_only: bool, **_kwargs: object) -> None:
            modes.append(cached_only)

        monkeypatch.setattr(code_similarity, "triage_flagged_pairs", fake_triage)

        cls.run_combined(jev_review_cached_only=offline)

        assert modes == [offline]


class TestSimilarityConfiguration:
    """Tests for plumbing ``similarity.json`` configuration through checks."""

    @staticmethod
    def test_similarity_violations_suppress_the_test_traceback(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Similarity failures report violations without displaying check implementation code."""
        captured: dict[str, object] = {}

        def fake_fail(message: str, *, pytrace: bool = True) -> None:
            captured["message"] = message
            captured["pytrace"] = pytrace

        monkeypatch.setattr(pytest, "fail", fake_fail)

        similarity_checks._report_violations(  # ruff:ignore[private-member-access]
            ["module.py:1 duplicated() vs other.py:1 copy() - similarity: 100.0%"],
            [],
            threshold_pair=0.98,
            threshold_neighbor=0.8,
            functions=[],
            load_complexity_maps_fn=lambda: ({}, {}),
            refactor_index_threshold=10.0,
            refactor_index_top_n=10,
        )

        assert captured["pytrace"] is False
        assert "High similarity pairs" in str(captured["message"])

    @staticmethod
    def test_provider_checks_use_generic_pca_and_refactor_settings(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Generic settings affect the parallel-provider failure workflow."""
        captured: dict[str, object] = {}

        monkeypatch.setattr(similarity_checks, "load_provider_embeddings", _positional_stub(None))

        def fake_fit_pca(
            embeddings_cache: dict[str, list[float]],
            pca_variance: float,
            **_: object,
        ) -> tuple[None, int, bool]:
            captured["pca_variance"] = pca_variance
            assert embeddings_cache
            return None, 0, False

        def fake_report_violations(
            *_: object,
            refactor_index_threshold: float,
            refactor_index_top_n: int,
        ) -> None:
            captured["refactor_index_threshold"] = refactor_index_threshold
            captured["refactor_index_top_n"] = refactor_index_top_n

        def fake_find_violations(*_: object) -> tuple[list[str], list[str]]:
            return ["pair"], []

        monkeypatch.setattr(similarity_checks, "fit_pca", fake_fit_pca)
        monkeypatch.setattr(similarity_checks, "_find_matrix_violations", fake_find_violations)
        monkeypatch.setattr(similarity_checks, "_report_violations", fake_report_violations)

        functions = [
            FunctionInfo(
                name=f"function_{index}",
                file="module.py",
                start_line=index + 1,
                end_line=index + 1,
                loc=1,
                hash=f"ast-{index}",
                text="pass",
                text_hash=f"text-{index}",
            )
            for index in range(2)
        ]
        baselines: dict[str, object] = {
            "config": {
                "pca_variance_threshold": 0.75,
                "refactor_index_threshold": 12.0,
                "refactor_index_top_n": 3,
            },
            OPENAI_TEXT_PROVIDER.cache_key: {
                "text-0": [1.0, 0.0],
                "text-1": [0.0, 1.0],
            },
        }

        similarity_checks.run_provider_similarity_checks(
            baselines=baselines,
            functions=functions,
            update_baselines=False,
            cached_only=True,
            provider=OPENAI_TEXT_PROVIDER,
            threshold_pair=0.98,
            threshold_neighbor=0.8,
            load_complexity_maps_fn=lambda: ({}, {}),
        )

        assert captured == {
            "pca_variance": 0.75,
            "refactor_index_threshold": 12.0,
            "refactor_index_top_n": 3,
        }

    @staticmethod
    def test_provider_specific_pca_setting_overrides_generic_setting() -> None:
        """Provider-specific PCA configuration has precedence over the generic key."""
        config: dict[str, object] = {
            "pca_variance_threshold": 0.75,
            OPENAI_TEXT_PROVIDER.pca_variance_key: 0.9,
        }

        assert similarity_checks._extract_pca_variance(  # ruff:ignore[private-member-access]
            config,
            OPENAI_TEXT_PROVIDER,
        ) == pytest.approx(0.9)


class TestPluginCollection:
    """Tests that the pytest plugin collects check modules."""

    @staticmethod
    def test_check_modules_collected() -> None:
        """The plugin's pytest_collect_file hook collects check modules.

        We verify this by checking that the check module stems are in
        the _CHECK_STEMS set, and that the _checks_dir() function returns
        a valid directory.
        """
        assert "code_complexity" in _CHECK_STEMS
        assert "code_similarity" in _CHECK_STEMS
        assert "comment_density" in _CHECK_STEMS
        assert "docstring_format" in _CHECK_STEMS
        assert "lint_typecheck" in _CHECK_STEMS
        assert "no_suppressions" in _CHECK_STEMS

        checks = _checks_dir()
        assert checks is not None
        assert checks.is_dir()
        # The directory should contain the check modules
        for stem in _CHECK_STEMS:
            assert (checks / f"{stem}.py").exists()

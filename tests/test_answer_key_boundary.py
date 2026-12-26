"""The answer key must never reach the code that builds the graph or answers questions.

If it did, the benchmark would be scoring the system on its own answers. See
docs/DESIGN.md, "Rules against fooling ourselves".
"""

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).parents[1] / "src" / "counselrag"
FORBIDDEN_TEXT = ("answer_key", "answerkey", "sealed", "counselrag.evals")


def imported_names(node: ast.AST, package: str) -> list[str]:
    """Absolute dotted names a statement imports, with relative imports resolved."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        base = node.module or ""
        if node.level:
            parents = package.split(".")
            parents = parents[: len(parents) - node.level + 1]
            base = ".".join([*parents, base] if base else parents)
        return [base, *(f"{base}.{alias.name}" for alias in node.names)]
    return []


def mentioned_text(node: ast.AST) -> list[str]:
    """Strings, variable names and attribute names used by a node."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        if node.attr == "evals" and isinstance(node.value, ast.Name):
            return [f"{node.value.id}.evals"]
        return [node.attr]
    return []


def violations(source: str, package: str) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(source)):
        for text in [*imported_names(node, package), *mentioned_text(node)]:
            normalised = text.lower().replace("-", "_")
            for forbidden in FORBIDDEN_TEXT:
                if forbidden in normalised:
                    found.append(f"line {node.lineno}: uses {text!r}")
    return found


def modules_outside_evals() -> list[Path]:
    return [p for p in PACKAGE.rglob("*.py") if p.relative_to(PACKAGE).parts[0] != "evals"]


def test_there_are_modules_to_check():
    assert len(modules_outside_evals()) >= 6


@pytest.mark.parametrize("path", modules_outside_evals(), ids=lambda p: str(p.relative_to(PACKAGE)))
def test_module_does_not_touch_the_answer_key(path: Path):
    package = ".".join(["counselrag", *path.relative_to(PACKAGE).parent.parts])
    assert violations(path.read_text(encoding="utf-8"), package) == []


@pytest.mark.parametrize("path", modules_outside_evals(), ids=lambda p: str(p.relative_to(PACKAGE)))
def test_only_the_demo_reads_the_official_table(path: Path):
    """The benchmark's answers start from this table, so the graph may not be built with it."""
    if path.relative_to(PACKAGE).parts[0] != "demo" and path.name != "official_table.py":
        assert "official_table" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "source",
    [
        "import counselrag.evals",
        "import counselrag.evals.keys as k",
        "from counselrag import evals",
        "from counselrag.evals import keys",
        "from .. import evals",
        "from ..evals.keys import load",
        "open('data/answer_key.csv')",
        "path = 'Sealed/test.json'",
        "open('data/answerkey.parquet')",
        "open(root / 'answer-key.csv')",
        "importlib.import_module('counselrag.evals.keys')",
        "import counselrag\ncounselrag.evals.keys.load()",
        "from config import ANSWER_KEY_PATH",
        "path = settings.answer_key_path",
    ],
)
def test_checker_catches(source: str):
    assert violations(source, "counselrag.graph")


@pytest.mark.parametrize(
    "source",
    [
        "import json",
        "from . import store",
        "from ..ingest import cases",
        "from counselrag import graph",
    ],
)
def test_checker_allows(source: str):
    assert violations(source, "counselrag.graph") == []

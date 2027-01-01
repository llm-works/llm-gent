# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""What a package of llm_gent may import: nothing of a layer above its own."""

import ast
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

import pytest

import llm_gent


pytestmark = pytest.mark.integration

ROOT = Path(llm_gent.__file__).parent

ABOVE_CORE = {"agents", "cli", "hub", "platform", "runtime", "server"}


def _imports(path: Path) -> Iterator[str]:
    """Every module that the one at ``path`` imports, also inside a function or for types only."""
    package = ".".join(path.relative_to(ROOT.parent).parent.parts)
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            yield from (f"{module}.{alias.name}" for alias in node.names)


@pytest.mark.parametrize("package", ["core", "bus", "mailbox"])
def test_core_and_what_it_builds_on_import_nothing_above_it(package):
    modules = sorted((ROOT / package).rglob("*.py"))
    assert modules

    upward = {
        f"{path.relative_to(ROOT)}: {name}"
        for path in modules
        for name in _imports(path)
        if name.startswith("llm_gent.") and name.split(".")[1] in ABOVE_CORE
    }

    assert upward == set()

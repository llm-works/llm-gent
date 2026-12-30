# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A plain function as a tool: what its model is told about it, and what a call returns."""

import sys
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import pytest

from llm_gent.core.tools import FunctionTool, Tool, ToolResult


pytestmark = pytest.mark.unit


def list_files(folder: str, depth: int = 1, kind: Literal["py", "md"] = "py") -> str:
    """List the files in a folder."""
    return f"{folder} {depth!r} {kind}"


@dataclass
class _Place:
    """What a tool may return: more than text."""

    path: str
    line: int


class TestDescription:
    def test_the_function_describes_the_tool(self) -> None:
        tool = FunctionTool(list_files)

        assert isinstance(tool, Tool)
        assert (tool.name, tool.description) == ("list_files", "List the files in a folder.")

    def test_its_type_hints_are_the_parameters(self) -> None:
        parameters = FunctionTool(list_files).parameters

        kinds = {name: p.get("type") for name, p in parameters["properties"].items()}
        assert kinds == {"folder": "string", "depth": "integer", "kind": "string"}
        assert parameters["properties"]["kind"]["enum"] == ["py", "md"]
        assert parameters["required"] == ["folder"]

    def test_one_without_a_docstring_is_refused(self) -> None:
        def nameless(folder: str) -> str:
            return folder

        with pytest.raises(ValueError, match="docstring"):
            FunctionTool(nameless)

    def test_one_that_takes_any_arguments_is_refused(self) -> None:
        def by_name(**kwargs: str) -> str:
            """Do anything."""
            return ""

        def more_by_name(item: str, **more: str) -> str:
            """Do anything with an item."""
            return ""

        def by_position(item: str, *args: str) -> str:
            """Do anything with an item."""
            return ""

        for function in (by_name, more_by_name, by_position):
            with pytest.raises(ValueError, match=f"{function.__name__} .*names its arguments"):
                FunctionTool(function)

    def test_one_that_takes_an_object_the_model_cannot_give_is_refused(self) -> None:
        def register(tool: FunctionTool) -> str:
            """Register a tool."""
            return tool.name

        with pytest.raises(ValueError, match="register"):
            FunctionTool(register)

    def test_one_whose_arguments_have_no_names_is_refused(self) -> None:
        def double(number: int, /) -> int:
            """Double a number."""
            return 2 * number

        with pytest.raises(ValueError, match="double .*names its arguments"):
            FunctionTool(double)

    def test_one_with_a_type_hint_that_is_not_found_is_refused(self) -> None:
        def pay(amount: "Amount") -> str:  # type: ignore[name-defined]  # noqa: F821
            """Pay an amount."""
            return "paid"

        with pytest.raises(ValueError, match="pay .*'Amount'"):
            FunctionTool(pay)

    @pytest.mark.skipif(sys.version_info < (3, 14), reason="Python refuses the def before 3.14")
    def test_one_with_an_unquoted_type_hint_that_is_not_found_is_refused(self) -> None:
        def pay(amount: Amount) -> str:  # type: ignore[name-defined]  # noqa: F821
            """Pay an amount."""
            return "paid"

        with pytest.raises(ValueError, match="pay .*'Amount'"):
            FunctionTool(pay)

    def test_a_partial_is_refused(self) -> None:
        """The model would be offered the argument it fixes, and could change it."""
        with pytest.raises(ValueError, match="list_files.*fixed"):
            FunctionTool(partial(list_files, folder="src"))


class TestExecute:
    def test_it_calls_the_function(self) -> None:
        assert FunctionTool(list_files).execute(folder="src") == ToolResult(
            success=True, output="src 1 py"
        )

    def test_the_models_arguments_are_converted(self) -> None:
        assert FunctionTool(list_files).execute(folder="src", depth="2").output == "src 2 py"

    def test_arguments_that_do_not_fit_are_refused(self) -> None:
        with pytest.raises(ValueError, match="kind"):
            FunctionTool(list_files).execute(folder="src", kind="cpp")

    @pytest.mark.parametrize(
        ("value", "output"),
        [
            (["a.py", "b.py"], '["a.py","b.py"]'),
            (_Place("a.py", 3), '{"path":"a.py","line":3}'),
            (None, "null"),
        ],
    )
    def test_what_is_not_text_goes_to_the_model_as_json(self, value: Any, output: str) -> None:
        def find() -> Any:
            """Find it."""
            return value

        assert FunctionTool(find).execute().output == output

    async def test_a_coroutine_function_is_awaited_by_who_executes_it(self) -> None:
        async def look_up(name: str) -> str:
            """Look a name up."""
            return f"found {name}"

        result = await FunctionTool(look_up).execute(name="login")

        assert result == ToolResult(success=True, output="found login")

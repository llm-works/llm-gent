# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A plain function as a tool."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import TypeAdapter, validate_call
from pydantic.errors import PydanticUserError
from pydantic_core import to_json

from .base import BaseTool, ToolResult


class FunctionTool(BaseTool):
    """A function the model can call: its name, docstring and type hints tell the model how.

    The arguments are converted to the types of the hints. What is not text goes to the model
    as JSON.

    Raises:
        ValueError: The function has no docstring, or takes what a model cannot give: ``*args``,
            ``**kwargs``, positional-only arguments or an object with no JSON form. Or a type
            hint is not found, or it is a ``functools.partial``.
    """

    def __init__(self, function: Callable[..., Any]) -> None:
        """The tool that calls ``function``, which may be a coroutine function."""
        if isinstance(function, functools.partial):
            # its schema has the fixed arguments too, as defaults that the model can change
            raise ValueError(
                f"{function} cannot be a tool: write a function that passes the fixed arguments"
            )
        self.name = getattr(function, "__name__", type(function).__name__)
        self.description = inspect.getdoc(function) or ""
        if not self.description:
            raise ValueError(
                f"{self.name} needs a docstring: it tells the model what the tool does"
            )
        self.parameters = _schema(self.name, function)
        self._is_coroutine = inspect.iscoroutinefunction(function)
        self._call = validate_call(function)

    def execute(self, **kwargs: Any) -> ToolResult | Awaitable[ToolResult]:
        """Call the function; a coroutine function's result is to be awaited."""
        returned = self._call(**kwargs)
        return _awaited(returned) if self._is_coroutine else _result(returned)


def _schema(name: str, function: Callable[..., Any]) -> dict[str, Any]:
    """The JSON schema of the function's arguments, an object with their names."""
    try:
        kinds = {p.kind for p in inspect.signature(function).parameters.values()}
        if not kinds <= {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}:
            raise ValueError(
                f"{name} cannot be a tool: a model names its arguments, so it cannot give "
                "*args, **kwargs or positional-only ones"
            )
        # pydantic takes functions here, which its type hints do not say
        return TypeAdapter(function).json_schema()  # type: ignore[arg-type]
    except (PydanticUserError, NameError) as e:  # the latter for a type hint that is not found
        raise ValueError(f"{name} cannot be a tool: {e}") from e


async def _awaited(returned: Awaitable[Any]) -> ToolResult:
    """The result once the function's coroutine has returned."""
    return _result(await returned)


def _result(value: Any) -> ToolResult:
    """What the function returned, as the model reads it."""
    return ToolResult(
        success=True, output=value if isinstance(value, str) else to_json(value).decode()
    )

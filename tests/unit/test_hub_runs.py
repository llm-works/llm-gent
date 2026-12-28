# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for how the hub follows the runs of its own agents."""

import contextlib
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest
from appinfra.runtime import Promise, StoppedError, TaskDone

from llm_gent.hub.registry import AgentType, Registry
from llm_gent.hub.runs import follow


pytestmark = pytest.mark.unit


class _Ended:
    """The task of a run that has ended."""

    def __init__(self, error: BaseException | None = None, *, cancelled: bool = False) -> None:
        self._done = TaskDone(1, "a", None, error, cancelled=cancelled)

    @contextlib.contextmanager
    def ended(self) -> Iterator[Promise[TaskDone]]:
        """As a Task's."""
        end: Promise[TaskDone] = Promise()
        end.settle(self._done)
        yield end


async def _inline(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """``asyncio.to_thread`` without the thread: runs ``fn`` on the caller's."""
    return fn(*args, **kwargs)


class TestFollow:
    """An agent is followed from run to run; its entry says how the last one ended."""

    @pytest.fixture(autouse=True)
    def no_threads(self):
        with patch("asyncio.to_thread", _inline):
            yield

    @pytest.fixture
    def registry(self):
        return Registry()

    @pytest.fixture
    def entry(self, registry):
        return registry.register("a", AgentType.INJECTED)

    async def test_the_last_runs_error_counts(self, registry, entry):
        first, last = _Ended(RuntimeError("first")), _Ended(ValueError("last"))
        services = MagicMock()
        services.current.side_effect = [last, None]

        await follow(first, entry, registry, services)

        assert entry.error == "ValueError: last"
        assert services.current.call_args_list == [call("a", after=first), call("a", after=last)]

    async def test_an_agent_that_was_stopped_has_no_error(self, registry, entry):
        services = MagicMock()
        services.current.return_value = None

        await follow(_Ended(StoppedError(), cancelled=True), entry, registry, services)

        assert entry.error is None

    async def test_another_agent_of_its_name_is_not_followed(self, registry, entry):
        services = MagicMock()
        services.current.return_value = _Ended(RuntimeError("the other's"))
        registry.unregister("a")
        other = registry.register("a", AgentType.INJECTED)

        await follow(_Ended(cancelled=True), entry, registry, services)

        services.current.assert_called_once()
        assert (entry.error, other.error) == (None, None)

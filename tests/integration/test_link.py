# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The hub asks an agent of its own on a real runtime."""

import threading
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from appinfra.runtime import Runtime, Target

from llm_gent.bus.protocol import AskRequest
from llm_gent.runtime.link import Run


# A deadlock fails its test, by ending the test process: a stuck thread could not be ended
pytestmark = [pytest.mark.integration, pytest.mark.timeout(60, method="thread")]

#: Seconds until an ask that hangs fails its test.
LIMIT = 10.0


class _CancelsAtOnce:
    """Spawns on a runtime whose event loop is held until the task spawned has been cancelled."""

    def __init__(self, runtime: Runtime) -> None:
        self._runtime = runtime

    def spawn(self, *call: Any, **options: Any) -> Any:
        held, release = threading.Event(), threading.Event()

        async def hold() -> None:
            held.set()
            release.wait(LIMIT)

        self._runtime.spawn(hold, target=Target.LOCAL)
        assert held.wait(LIMIT)
        try:
            task = self._runtime.spawn(*call, **options)
            task.cancel()
        finally:
            release.set()
        return task


def test_an_ask_cancelled_before_its_first_step_fails(test_logger):
    """As a stop of the hub may do it: the ask's own code never runs, and cannot end the reply."""
    client = MagicMock(ask=AsyncMock())
    with Runtime(test_logger) as runtime:
        run = Run("a", client, _CancelsAtOnce(runtime))

        [last] = run.stream(AskRequest(question="what?"), LIMIT)

    client.ask.assert_not_called()
    assert (last.success, last.error) == (False, "agent a has stopped")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for how a request reaches an agent's mailbox, and its reply the one who asked."""

import asyncio
import contextlib
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from appinfra.runtime import Chan, ChanClosedError

from llm_gent.bus.delivery import Delivery, deliver, new_reply
from llm_gent.bus.protocol import AskProgress, AskRequest, AskResponse, Response
from llm_gent.mailbox import FailedError, FullError, GoneError
from llm_gent.runtime.link import Run


pytestmark = pytest.mark.unit

REQUEST = AskRequest(question="what?")


async def _read(reply: Chan[Response]) -> list[Response]:
    """The chunks of a reply that has ended; TimeoutError, at once, if it has not."""
    chunks = []
    with contextlib.suppress(ChanClosedError):
        while True:
            chunks.append(await reply.arecv(0))
    return chunks


class TestDeliver:
    """deliver(): the steps come before the response, which says why if there is no answer."""

    async def test_the_reply_ends_with_the_response(self):
        step, last = AskProgress(id="1", name="thinking"), AskResponse(id="1", response="that")
        reply = new_reply()

        async def ask(delivery: Delivery) -> Response:
            assert delivery.request is REQUEST
            await delivery.reply.asend(step)
            return last

        await deliver("a", ask, REQUEST, reply)

        assert await _read(reply) == [step, last]

    @pytest.mark.parametrize(
        ("raised", "error"),
        [
            (GoneError("closed"), "agent a has stopped"),
            (FullError("no more"), "agent a is busy: no more"),
            (FailedError("oops"), "agent a did not answer: oops"),
            (TimeoutError("not accepted"), "agent a did not answer: not accepted"),
        ],
    )
    async def test_no_answer_is_a_failed_response(self, raised, error):
        reply = new_reply()

        await deliver("a", AsyncMock(side_effect=raised), REQUEST, reply)

        [last] = await _read(reply)
        assert (last.id, last.success, last.error) == (REQUEST.id, False, error)

    async def test_a_reader_that_has_left_misses_the_response(self):
        reply = new_reply()
        reply.close()

        await deliver("a", AsyncMock(return_value=Response(id="1")), REQUEST, reply)

    async def test_cancelled_it_ends_the_reply(self):
        """Its reader would wait for more."""
        reply = new_reply()

        with pytest.raises(asyncio.CancelledError):
            await deliver("a", AsyncMock(side_effect=asyncio.CancelledError), REQUEST, reply)

        assert await _read(reply) == []


class TestRun:
    """The hub asks an agent of its own in a task of the hub's runtime, and reads the reply."""

    @pytest.fixture
    def asking(self):
        """The task that asks."""
        return MagicMock()

    @pytest.fixture
    def runtime(self, asking):
        """A runtime whose tasks have run by the time they are spawned."""

        def spawn(fn: Any, *args: Any, **_: Any) -> Any:
            asyncio.run(fn(*args))
            return asking

        return MagicMock(spawn=spawn)

    def test_a_failure_is_the_last_of_the_reply(self, runtime):
        client = MagicMock(ask=AsyncMock(side_effect=GoneError("closed")))

        [last] = Run("a", client, runtime).stream(REQUEST, 5.0)

        assert (last.id, last.success, last.error) == (REQUEST.id, False, "agent a has stopped")

    def test_a_reader_that_leaves_ends_the_asking(self, runtime, asking):
        client = MagicMock(ask=AsyncMock(return_value=AskProgress(id="1", name="thinking")))
        chunks = Run("a", client, runtime).stream(REQUEST, 5.0)
        next(chunks)
        asking.cancel.assert_not_called()

        chunks.close()

        asking.cancel.assert_called_once_with()

    def test_one_the_hubs_stop_has_ended_fails(self, asking):
        """The hub's runtime cancels the asking, which closes the reply."""

        def cancelled(*call: Any, **_: Any) -> Any:
            call[-1].close()  # the reply
            return asking

        [last] = Run("a", MagicMock(), MagicMock(spawn=cancelled)).stream(REQUEST, 5.0)

        assert last.error == "agent a has stopped"

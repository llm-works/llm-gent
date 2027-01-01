# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for how a request reaches an agent's mailbox, and its reply the one who asked."""

import asyncio
import contextlib
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from appinfra.runtime import Chan, ChanClosedError, Promise, StoppedError, StopSignal

from llm_gent.bus.client import Call
from llm_gent.bus.delivery import Delivery, deliver, new_reply
from llm_gent.bus.protocol import (
    AgentBusy,
    AskProgress,
    AskRequest,
    AskResponse,
    RequestReceived,
    Response,
)
from llm_gent.bus.transport import _from_agent
from llm_gent.mailbox import Config, FailedError, FullError, GoneError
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
        ("raised", "error", "timed_out"),
        [
            (GoneError("closed"), "agent a has stopped", False),
            (FailedError("oops"), "agent a did not answer: oops", False),
            (TimeoutError("not accepted"), "agent a did not answer: not accepted", True),
        ],
    )
    async def test_no_answer_is_a_failed_response(self, raised, error, timed_out):
        reply = new_reply()

        await deliver("a", AsyncMock(side_effect=raised), REQUEST, reply)

        [last] = await _read(reply)
        assert (last.id, last.success, last.error) == (REQUEST.id, False, error)
        assert last.timed_out is timed_out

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


class _Mailbox:
    """An agent's mailbox client; the answer to a request comes once it is ``ready``."""

    def __init__(self) -> None:
        self.ready = asyncio.Event()

    @contextlib.asynccontextmanager
    async def asking(self, delivery: Delivery) -> Any:
        async def answer() -> Response:
            await self.ready.wait()
            return AskResponse(id=delivery.request.id, response="that")

        yield answer


class TestFromAgent:
    """The reply of an agent of this program, as its bus sends it on."""

    async def test_it_says_that_the_agent_has_the_request_until_it_answers(self):
        mailbox, gone = _Mailbox(), StopSignal()
        asked = MagicMock(call=Call("b", "a", REQUEST), gone=gone, lost_after=0.005)
        chunks = _from_agent(MagicMock(mailbox=mailbox), asked)

        said = [await anext(chunks) for _ in range(3)]
        mailbox.ready.set()
        rest = [chunk async for chunk in chunks]

        assert said == [RequestReceived(id=REQUEST.id)] * 3
        assert rest[-1] == AskResponse(id=REQUEST.id, response="that")

    async def test_it_is_not_silent_while_the_mailbox_takes_its_time(self):
        """How long that may be is up to the mailbox, whose client raises then."""
        late = asyncio.Event()

        class Silent(_Mailbox):
            @contextlib.asynccontextmanager
            async def asking(self, delivery: Delivery) -> Any:
                await late.wait()
                raise TimeoutError("not accepted")
                yield

        asked = MagicMock(call=Call("b", "a", REQUEST), gone=StopSignal(), lost_after=0.005)
        chunks = _from_agent(MagicMock(mailbox=Silent()), asked)

        said = [await asyncio.wait_for(anext(chunks), 5.0) for _ in range(3)]
        late.set()
        rest = [chunk async for chunk in chunks]

        assert said == [RequestReceived(id=REQUEST.id)] * 3
        assert rest[-1].error == "agent a did not answer: not accepted"

    async def test_with_the_mailbox_full_it_says_when_to_come_again(self):
        class Full(_Mailbox):
            config = Config(backoff_base=0.2, backoff_max=3.0)

            @contextlib.asynccontextmanager
            async def asking(self, delivery: Delivery) -> Any:
                raise FullError("no more")
                yield

        asked = MagicMock(call=Call("b", "a", REQUEST), gone=StopSignal(), lost_after=15.0)

        [busy] = [chunk async for chunk in _from_agent(MagicMock(mailbox=Full()), asked)]

        limits = {"backoff_base": 0.2, "backoff_max": 3.0}
        assert busy == AgentBusy(id=REQUEST.id, error="no more", **limits)


class TestRun:
    """The hub asks an agent of its own in a task of the hub's runtime, and reads the reply."""

    @pytest.fixture
    def asking(self):
        """The task that asks, which has ended."""
        end: Promise[Any] = Promise()
        end.settle(None)
        return MagicMock(ended=lambda: contextlib.nullcontext(end))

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

    @pytest.mark.parametrize("closes", [True, False])
    def test_one_the_hubs_stop_has_ended_fails(self, asking, closes):
        """The hub's runtime cancels the asking: it closes the reply only if it had begun."""

        def cancelled(*call: Any, **_: Any) -> Any:
            if closes:
                call[-1].close()  # the reply
            return asking

        [last] = Run("a", MagicMock(), MagicMock(spawn=cancelled)).stream(REQUEST, 5.0)

        assert last.error == "agent a has stopped"

    def test_one_that_comes_once_the_hub_has_stopped_fails(self):
        """The error of the ended scope would say that the caller was stopped."""
        scope = MagicMock(spawn=MagicMock(side_effect=StoppedError("the scope was cancelled")))

        [last] = Run("a", MagicMock(), scope).stream(REQUEST, 5.0)

        assert (last.id, last.success, last.error) == (REQUEST.id, False, "agent a has stopped")

    def test_a_reply_is_read_to_its_end_though_the_asking_has_ended(self, runtime):
        steps = [AskProgress(id="1", name=str(i)) for i in range(20)]
        response = AskResponse(id="1", response="that")

        async def ask(delivery: Delivery) -> Response:
            for step in steps:
                await delivery.reply.asend(step)
            return response

        chunks = Run("a", MagicMock(ask=ask), runtime).stream(REQUEST, 5.0)

        assert list(chunks) == [*steps, response]

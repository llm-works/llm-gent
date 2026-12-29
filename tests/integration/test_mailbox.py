# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A lead and its helpers, which talk over mailboxes alone: on the loop, and across processes."""

import asyncio
from collections.abc import Awaitable, Callable, Generator
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import pytest
from appinfra.runtime import Chan, Runtime, Scope, Target, TaskState, this_task

from llm_gent.mailbox import (
    Announcement,
    Client,
    Config,
    FailedError,
    FullError,
    GoneError,
    Helper,
    Request,
    announce,
    spawn,
)
from tests.integration._agents import LIMIT


pytestmark = pytest.mark.integration

_QUICK = Config(capacity=1, accept_timeout=LIMIT, backoff_base=0.001, backoff_max=0.01)
"""A mailbox with room for one letter, tried again at once."""


@dataclass
class _Job:
    """Work that says on ``events`` when it starts and is stopped, and ends once ``go`` closes."""

    name: str
    events: Chan[tuple[str, str]]
    go: Chan[None]


async def _work(letter: Request | Announcement) -> Any:
    """Do a job, and answer with its name in capitals."""
    job: _Job = letter.content
    job.events.post(("started", job.name))
    try:
        async for _ in job.go:
            pass
    except asyncio.CancelledError:
        job.events.post(("stopped", job.name))
        raise
    return job.name.upper()


async def _calculate(letter: Request | Announcement) -> Any:
    """Divide 12 by the request; for 5, answer with what cannot cross to another process."""
    return (lambda: None) if letter.content == 5 else 12 // letter.content


def _on_a_thread(letter: Request | Announcement) -> bool:
    """Whether this runs on a thread, where it may block."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return True
    return False


async def _ask_on(letter: Request | Announcement) -> Any:
    """Ask the mailbox in the request, and answer with its answer."""
    client, content = letter.content
    return await client.ask(content)


class _Unreadable:
    """A handler that a helper's process cannot unpickle."""

    async def __call__(self, letter: Request | Announcement) -> None:
        """Never called."""

    def __reduce__(self) -> tuple[Any, ...]:
        """Unpickled by a call that fails."""
        return (int, ("no number",))


@pytest.fixture
def rt(test_logger) -> Generator[Runtime]:
    """A runtime for the lead and its helpers."""
    with Runtime(test_logger) as rt:
        yield rt


@pytest.fixture(params=[Target.LOCAL, Target.ISOLATED])
def target(request) -> Target:
    """Where a helper runs: on the lead's loop, or in a process of its own."""
    return request.param


class _Lead:
    """Runs a test as a lead, a task with a scope of its own for its helpers."""

    def __init__(self) -> None:
        self.scope: Scope
        self.events: Chan[tuple[str, str]] = Chan(None)
        self.go: Chan[None] = Chan(None)

    async def helper(
        self, target: Target, handler: Any = _work, config: Config = Config()
    ) -> Helper:
        """A helper of the lead's."""
        return await spawn(self.scope, "helper", handler, config, target)

    def job(self, name: str) -> _Job:
        """A job that ends once the lead's ``go`` closes."""
        return _Job(name, self.events, self.go)

    async def asked(self, client: Client, name: str) -> asyncio.Task[Any]:
        """A request on its way: sent after those before it, not yet answered."""
        task = asyncio.create_task(client.try_ask(self.job(name)))
        await asyncio.sleep(0)  # its first step sends it
        return task


def _lead(rt: Runtime, script: Callable[[_Lead], Awaitable[None]]) -> None:
    """Run ``script`` as a lead, and stop its helpers at the end."""

    async def run() -> None:
        lead = _Lead()
        async with Scope(this_task()) as lead.scope:
            await script(lead)

    rt.spawn(run, target=Target.LOCAL).wait(3 * LIMIT)


class TestRequests:
    """A helper takes requests at once, and answers them one by one."""

    def test_requests_sent_to_a_working_helper_are_answered_in_order(self, rt, target):
        async def script(lead: _Lead) -> None:
            client = (await lead.helper(target)).client
            asks = [await lead.asked(client, name) for name in "abc"]
            assert await lead.events.arecv(LIMIT) == ("started", "a")
            await client.tell(lead.job("d"))  # returns: it is accepted, though the helper works
            assert len(lead.events) == 0

            lead.go.close()

            assert await asyncio.gather(*asks) == ["A", "B", "C"]
            order = [await lead.events.arecv(LIMIT) for _ in "bcd"]
            assert order == [("started", name) for name in "bcd"]

        _lead(rt, script)

    def test_a_full_mailbox_refuses_and_takes_a_later_try(self, rt, target):
        refused = asyncio.Event()
        try_ask = Client.try_ask

        async def spy(self: Client, content: Any) -> Any:
            try:
                return await try_ask(self, content)
            except FullError:
                refused.set()
                raise

        async def script(lead: _Lead) -> None:
            client = (await lead.helper(target, config=_QUICK)).client
            first = await lead.asked(client, "a")
            await lead.events.arecv(LIMIT)
            await client.tell(lead.job("b"))
            with patch.object(Client, "try_ask", spy):
                late = asyncio.create_task(client.ask(lead.job("c")))
                await asyncio.wait_for(refused.wait(), LIMIT)
                lead.go.close()

                assert await late == "C"
            assert await first == "A"

        _lead(rt, script)

    def test_a_request_that_fails_says_why_and_the_next_is_answered(self, rt, target):
        async def script(lead: _Lead) -> None:
            client = (await lead.helper(target, _calculate)).client
            with pytest.raises(FailedError, match="ZeroDivisionError"):
                await client.ask(0)
            assert await client.ask(3) == 4

        _lead(rt, script)

    def test_an_answer_that_cannot_cross_fails_the_request(self, rt):
        async def script(lead: _Lead) -> None:
            client = (await lead.helper(Target.ISOLATED, _calculate)).client
            with pytest.raises(FailedError, match="the answer cannot be sent"):
                await client.ask(5)
            assert await client.ask(3) == 4

        _lead(rt, script)

    def test_a_plain_function_works_on_a_thread(self, rt, target):
        async def script(lead: _Lead) -> None:
            assert await (await lead.helper(target, _on_a_thread)).client.ask(None)

        _lead(rt, script)

    def test_helpers_ask_each_other(self, rt, target):
        async def script(lead: _Lead) -> None:
            first = await lead.helper(target, _ask_on)
            second = await lead.helper(target, _calculate)
            assert await first.client.ask((second.client, 4)) == 3

        _lead(rt, script)


class TestLeaving:
    """Whoever waits for the other is told that it has left."""

    def test_the_request_of_an_asker_that_left_is_dropped(self, rt, target):
        async def script(lead: _Lead) -> None:
            client = (await lead.helper(target)).client
            working, waiting = await lead.asked(client, "a"), await lead.asked(client, "b")
            last = await lead.asked(client, "c")
            assert await lead.events.arecv(LIMIT) == ("started", "a")

            waiting.cancel()
            await asyncio.wait([waiting])
            working.cancel()

            assert await lead.events.arecv(LIMIT) == ("stopped", "a")
            assert await lead.events.arecv(LIMIT) == ("started", "c")
            lead.go.close()
            assert await last == "C"

        _lead(rt, script)

    @pytest.mark.parametrize("end", ["cancel", "kill"])
    def test_every_asker_is_told_that_the_helper_ended(self, rt, target, end):
        async def script(lead: _Lead) -> None:
            helper = await lead.helper(target)
            asks = [await lead.asked(helper.client, name) for name in "ab"]
            await lead.events.arecv(LIMIT)

            getattr(helper.task, end)()

            for ask in asks:
                with pytest.raises(GoneError):
                    await asyncio.wait_for(ask, LIMIT)
            await helper.task.ajoin(LIMIT)
            with pytest.raises(GoneError):
                await helper.client.ask(lead.job("c"))

        _lead(rt, script)

    def test_helpers_stop_with_their_lead(self, rt, target):
        helpers = []

        async def script(lead: _Lead) -> None:
            helpers.append(await lead.helper(target))

        _lead(rt, script)

        assert helpers[0].task.state is TaskState.STOPPED


class TestAnnouncements:
    """An announcement reaches every helper, in its turn."""

    def test_each_helper_reads_it(self, rt, target):
        async def script(lead: _Lead) -> None:
            helpers = [await lead.helper(target) for _ in range(3)]
            lead.go.close()

            assert await announce([h.client for h in helpers], lead.job("news")) == []

            read = [await lead.events.arecv(LIMIT) for _ in helpers]
            assert read == [("started", "news")] * 3

        _lead(rt, script)

    def test_one_that_fails_on_it_works_on(self, rt, target):
        async def script(lead: _Lead) -> None:
            client = (await lead.helper(target, _calculate)).client
            await client.tell(0)
            assert await client.ask(6) == 2

        _lead(rt, script)


class TestSpawn:
    """What a helper costs, and one that does not start."""

    def test_an_idle_helper_is_one_task_and_a_working_one_two(self, rt):
        async def script(lead: _Lead) -> None:
            helpers = [await lead.helper(Target.LOCAL) for _ in range(20)]
            assert len(lead.scope.tasks) == 20

            asks = [await lead.asked(h.client, "a") for h in helpers[:5]]
            for _ in asks:
                await lead.events.arecv(LIMIT)
            assert len(lead.scope.tasks) == 25

            lead.go.close()
            await asyncio.gather(*asks)

        _lead(rt, script)

    def test_one_that_does_not_start_says_so(self, rt):
        async def script(lead: _Lead) -> None:
            with pytest.raises(RuntimeError, match="helper helper did not start"):
                await lead.helper(Target.ISOLATED, _Unreadable())

        _lead(rt, script)

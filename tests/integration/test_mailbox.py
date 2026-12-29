# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A lead and its helpers, which talk over mailboxes alone: on the loop, and across processes."""

import asyncio
import contextlib
import math
import os
import threading
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import pytest
from appinfra.log import Logger
from appinfra.rate_limit import Backoff
from appinfra.runtime import (
    Chan,
    ChanClosedError,
    Runtime,
    Scope,
    StoppedError,
    Target,
    TaskState,
    this_task,
)
from appinfra.runtime import Config as RuntimeConfig

from llm_gent.mailbox import (
    Announcement,
    Client,
    Config,
    FailedError,
    FullError,
    GoneError,
    Helper,
    Mailbox,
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


def _work_through_a_stop(letter: Request | Announcement) -> Any:
    """Do a job on a thread, to its end also when it is stopped."""
    job: _Job = letter.content
    job.events.post(("started", job.name))
    with contextlib.suppress(ChanClosedError):
        try:
            job.go.recv(LIMIT, stop=this_task().stop)
        except StoppedError:
            job.events.post(("stopped", job.name))
            job.go.recv(LIMIT)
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


class _MuteError(Exception):
    """An error that cannot say what it is."""

    def __str__(self) -> str:
        """Fails."""
        raise ValueError("no text")


async def _fail_mutely(letter: Request | Announcement) -> Any:
    """Fail on "bad" with an error that has no text; answer anything else with itself."""
    if letter.content == "bad":
        raise _MuteError
    return letter.content


async def _generate(letter: Request | Announcement) -> AsyncGenerator[Any]:
    """No handler: an async generator, which answers nothing."""
    yield letter.content


class _Generator:
    """No handler either: calling it makes an async generator."""

    async def __call__(self, letter: Request | Announcement) -> AsyncGenerator[Any]:
        """As :func:`_generate`."""
        yield letter.content


def _no_threads() -> Any:
    """Has every start of a thread fail meanwhile, as at the system's limit."""
    return patch.object(threading.Thread, "start", side_effect=RuntimeError("no more threads"))


async def _end_the_process(letter: Request | Announcement) -> Any:
    """End the process it runs in, with the request as its exit code."""
    os._exit(letter.content)


async def _serve_until_told(clients: Chan[Client], told: Chan[None]) -> None:
    """Do the jobs in a mailbox of its own, which finishes once ``told`` closes."""
    mailbox = Mailbox(this_task().lg, Config())
    clients.post(mailbox.client())
    async with Scope(this_task()) as scope:
        serving = scope.spawn(mailbox.serve, _work, target=Target.LOCAL)
        async for _ in told:
            pass
        mailbox.finish()
        await serving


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


@contextlib.contextmanager
def _warnings(lg: Logger) -> Generator[Chan[dict[str, Any]]]:
    """What ``lg`` is given with each warning meanwhile, in this process."""
    logged: Chan[dict[str, Any]] = Chan(None)
    with patch.object(lg, "warning", lambda _message, extra: logged.post(extra)):
        yield logged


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

    def test_an_error_without_a_text_fails_its_request_alone(self, rt, target):
        async def script(lead: _Lead) -> None:
            client = (await lead.helper(target, _fail_mutely)).client
            with pytest.raises(FailedError, match="_MuteError"):
                await client.ask("bad")
            assert await client.ask("good") == "good"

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

    def test_a_request_whose_work_cannot_start_fails_alone(self, rt):
        async def script(lead: _Lead) -> None:
            client = (await lead.helper(Target.LOCAL, _on_a_thread)).client
            with _no_threads(), pytest.raises(FailedError, match="no more threads"):
                await client.ask(None)
            assert await client.ask(None)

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

    def test_such_a_request_keeps_its_place_until_its_turn(self, rt, target):
        async def script(lead: _Lead) -> None:
            client = (await lead.helper(target, config=_QUICK)).client
            at_work = await lead.asked(client, "a")
            assert await lead.events.arecv(LIMIT) == ("started", "a")
            leaving = await lead.asked(client, "b")
            with pytest.raises(FullError):
                await client.tell("news")  # after "b", which has the one place by then

            leaving.cancel()
            await asyncio.wait([leaving])

            with pytest.raises(FullError):
                await client.try_ask(lead.job("c"))
            lead.go.close()
            assert await at_work == "A"
            assert await client.ask(lead.job("c")) == "C"
            assert await lead.events.arecv(LIMIT) == ("started", "c")

        _lead(rt, script)

    def test_a_thread_whose_asker_left_is_waited_for(self, test_logger):
        async def script(lead: _Lead) -> None:
            # Stopped after the helper's thread, so given up after it, if that is
            later = lead.scope.spawn(_work_through_a_stop, Request(lead.job("later")))
            await lead.events.arecv(LIMIT)
            helper = await lead.helper(Target.LOCAL, _work_through_a_stop)
            leaving, waiting = [await lead.asked(helper.client, name) for name in "ab"]
            assert await lead.events.arecv(LIMIT) == ("started", "a")
            (work,) = set(lead.scope.tasks) - {later, helper.task}

            leaving.cancel()
            assert await lead.events.arecv(LIMIT) == ("stopped", "a")
            assert await later.cancel().ajoin(LIMIT)
            assert later.lost

            assert not work.lost
            assert await lead.events.arecv(LIMIT) == ("stopped", "later")
            assert len(lead.events) == 0
            lead.go.close()
            assert await waiting == "B"

        with Runtime(test_logger, RuntimeConfig(stop_timeout=0.05)) as rt:
            _lead(rt, script)

    @pytest.mark.parametrize("end", ["cancel", "kill"])
    def test_every_asker_is_told_that_the_helper_ended(self, rt, target, end, test_logger):
        async def script(lead: _Lead) -> None:
            helper = await lead.helper(target)
            asks = [await lead.asked(helper.client, name) for name in "ab"]
            await lead.events.arecv(LIMIT)

            getattr(helper.task, end)()

            for ask in asks:
                with pytest.raises(GoneError):
                    await asyncio.wait_for(ask, LIMIT)
            assert await helper.task.ajoin(LIMIT)
            with pytest.raises(GoneError):
                await helper.client.ask(lead.job("c"))

        with _warnings(test_logger) as logged:
            _lead(rt, script)
        assert len(logged) == 0  # the runtime warns of a task it had to end by force

    @pytest.mark.parametrize("end", ["cancel", "kill"])
    def test_an_asker_that_backs_off_is_told_at_once(self, rt, target, end):
        refused = asyncio.Event()

        def next_delay(_: Backoff) -> float:
            refused.set()
            return 3600.0

        async def script(lead: _Lead) -> None:
            helper = await lead.helper(target, config=Config(capacity=1))
            at_work = await lead.asked(helper.client, "a")
            await lead.events.arecv(LIMIT)
            await helper.client.tell("news")  # fills it
            late = asyncio.create_task(helper.client.ask(lead.job("b")))
            await asyncio.wait_for(refused.wait(), LIMIT)

            getattr(helper.task, end)()

            for ask in (at_work, late):
                with pytest.raises(GoneError):
                    await asyncio.wait_for(ask, LIMIT)

        with patch.object(Backoff, "next_delay", next_delay):
            _lead(rt, script)

    def test_every_asker_is_told_before_a_thread_at_work_returns(self, rt):
        async def script(lead: _Lead) -> None:
            helper = await lead.helper(Target.LOCAL, _work_through_a_stop)
            asks = [await lead.asked(helper.client, name) for name in "ab"]
            await lead.events.arecv(LIMIT)

            helper.task.cancel(math.inf)

            for ask in asks:
                with pytest.raises(GoneError):
                    await asyncio.wait_for(ask, LIMIT)
            assert helper.task.state is TaskState.STOPPING
            lead.go.close()
            assert await helper.task.ajoin(LIMIT)

        _lead(rt, script)

    def test_helpers_stop_with_their_lead(self, rt, target):
        helpers = []

        async def script(lead: _Lead) -> None:
            helpers.append(await lead.helper(target))

        _lead(rt, script)

        assert helpers[0].task.state is TaskState.STOPPED


class TestFinish:
    """An owner that finishes answers the request it is at, and no other."""

    def test_the_request_under_way_is_answered_and_the_rest_fail(self, rt):
        async def script(lead: _Lead) -> None:
            mailbox = Mailbox(this_task().lg, Config())
            client = mailbox.client()

            def finish(letter: Request | Announcement) -> Any:
                mailbox.finish()  # from the thread it works on
                return letter.content

            first, rest, _ = await asyncio.gather(
                client.ask("first"),
                client.ask("rest"),
                mailbox.serve(finish),
                return_exceptions=True,
            )

            assert first == "first"
            assert isinstance(rest, GoneError)

        _lead(rt, script)

    def test_those_who_wait_are_told_while_it_is_still_at_work(self, rt, target):
        async def script(lead: _Lead) -> None:
            clients, told = Chan[Client](None), Chan[None](None)
            lead.scope.spawn(_serve_until_told, clients, told, target=target)
            client = await clients.arecv(LIMIT)
            at_work = await lead.asked(client, "a")
            assert await lead.events.arecv(LIMIT) == ("started", "a")
            waits = await lead.asked(client, "b")
            await client.tell("news")  # accepted after "b", which is in there by then

            told.close()

            with pytest.raises(GoneError):
                await asyncio.wait_for(waits, LIMIT)
            assert not at_work.done()
            lead.go.close()
            assert await at_work == "A"

        _lead(rt, script)

    def test_an_idle_one_ends_at_once(self, rt):
        async def script(lead: _Lead) -> None:
            mailbox = Mailbox(this_task().lg, Config())
            serving = lead.scope.spawn(mailbox.serve, _work, target=Target.LOCAL)

            mailbox.finish()

            assert await serving is None
            with pytest.raises(GoneError):
                await mailbox.client().ask("late")

        _lead(rt, script)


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

    def test_a_failure_on_it_is_logged(self, rt, test_logger):
        async def script(lead: _Lead) -> None:
            await (await lead.helper(Target.LOCAL, _calculate)).client.tell(0)
            assert isinstance((await logged.arecv(LIMIT))["exception"], ZeroDivisionError)

        with _warnings(test_logger) as logged:
            _lead(rt, script)

    def test_one_whose_work_on_it_cannot_start_works_on(self, rt, test_logger):
        async def script(lead: _Lead) -> None:
            client = (await lead.helper(Target.LOCAL, _on_a_thread)).client
            with _no_threads():
                await client.tell("news")
                assert str((await logged.arecv(LIMIT))["exception"]) == "no more threads"
            assert await client.ask(None)

        with _warnings(test_logger) as logged:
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

    def test_a_cancelled_spawn_leaves_no_helper(self, rt, target):
        async def script(lead: _Lead) -> None:
            starting = asyncio.create_task(lead.helper(target))
            await asyncio.sleep(0)  # its first step starts the task
            (task,) = lead.scope.tasks

            starting.cancel()
            await asyncio.wait([starting])

            assert starting.cancelled()
            assert await task.ajoin(LIMIT)
            assert not lead.scope.tasks

        _lead(rt, script)

    def test_the_log_tells_why_one_failed_and_nothing_of_one_that_stopped(self, rt, test_logger):
        async def script(lead: _Lead) -> None:
            (await lead.helper(Target.LOCAL)).task.cancel()
            failing = await lead.helper(Target.ISOLATED, _end_the_process)
            with pytest.raises(GoneError):
                await failing.client.ask(3)

            entry = await logged.arecv(LIMIT)

            assert entry["task_id"] == failing.task.id
            assert "exited with code 3" in str(entry["exception"])

        with _warnings(test_logger) as logged:
            _lead(rt, script)
        assert len(logged) == 0

    def test_one_that_fails_is_logged_though_its_lead_leaves_at_once(self, rt, test_logger):
        helpers = []

        async def script(lead: _Lead) -> None:
            helpers.append(await lead.helper(Target.LOCAL))
            await helpers[0].client.ask(None)

        broken = patch.object(Mailbox, "_work", side_effect=OSError("broken"))
        with _warnings(test_logger) as logged, broken, pytest.raises(GoneError):
            _lead(rt, script)

        assert helpers[0].task.state is TaskState.FAILED
        assert str(logged.recv(LIMIT)["exception"]) == "broken"
        assert len(logged) == 0

    @pytest.mark.parametrize("handler", [_generate, _Generator(), None])
    def test_what_cannot_answer_is_refused_as_a_handler(self, rt, handler, test_logger):
        async def script(lead: _Lead) -> None:
            with pytest.raises(TypeError, match="handler"):
                await lead.helper(Target.LOCAL, handler)
            assert not lead.scope.tasks

            mailbox = Mailbox(test_logger, Config())
            with pytest.raises(TypeError, match="handler"):
                await asyncio.wait_for(mailbox.serve(handler), LIMIT)
            with pytest.raises(GoneError):
                await mailbox.client().try_ask("hello")

        _lead(rt, script)

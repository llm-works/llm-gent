# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The runners on a real runtime: an agent's own loop, and AgentRunner as a service."""

import asyncio
import contextlib
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from appinfra.runtime import (
    Chan,
    Runtime,
    Scope,
    StoppedError,
    StopSignal,
    Target,
    TaskState,
    this_task,
)
from appinfra.runtime import Config as RuntimeConfig
from appinfra.service import RestartPolicy, Services
from llm_saia import VerbResult

from llm_gent.bus.delivery import Delivery, new_reply
from llm_gent.bus.protocol import AskRequest, FeedbackRequest
from llm_gent.bus.transport import WorkerBusConfig, ZMQWorkerBus
from llm_gent.core.agent import Answer
from llm_gent.core.traits.builtin.saia import OnIteration
from llm_gent.mailbox import Client as MailboxClient
from llm_gent.mailbox import Config as MailboxConfig
from llm_gent.mailbox import Request as Letter
from llm_gent.runtime.runner import AgentRunner, ManagedAgentRunner

from ..unit.test_runner import MockHandler, StubService, _managed
from ..unit.test_sessions import _agent
from ._hub import hub_on_a_free_port


pytestmark = [pytest.mark.integration, pytest.mark.timeout(60, method="thread")]


@pytest.fixture
def runtime(test_logger):
    """What a program's agents run on."""
    with Runtime(test_logger) as rt:
        yield rt


class _LoopAgent:
    """What a runner needs of an agent, but for a run() of its own."""

    name = "own-loop"
    cycle_count = 0

    def __init__(self) -> None:
        self.turn = threading.Lock()

    def on_cycle(self, listener: Any) -> Any:
        """It completes no cycle."""
        return lambda: None

    def get(self, trait: type) -> None:
        """It has no traits."""

    def stop(self) -> None:
        """Nothing to stop."""


class _OwnLoopAgent(_LoopAgent):
    """An agent with its own run(): it sends itself a request and returns once it is served."""

    def __init__(self) -> None:
        super().__init__()
        self.feedback: list[str] = []
        self.reply = ""
        self.mailbox: MailboxClient | None = None  # its own, once a runner has it

    def run(self) -> None:
        delivery = Delivery(FeedbackRequest(message="hello"), new_reply())
        with Scope(this_task()) as scope:
            asking = scope.spawn(self.mailbox.ask, delivery, target=Target.LOCAL)
            self.reply = type(asking.wait(10.0)).__name__

    def record_feedback(self, message: str) -> None:
        self.feedback.append(message)


def _runner(agent: Any, service: StubService) -> ManagedAgentRunner:
    """A runner of ``agent``, with no hub to tell."""
    return ManagedAgentRunner(
        lg=this_task().lg,
        agent=agent,
        runs=Chan(None),
        mailbox_config=MailboxConfig(),
        service=service,
    )


async def _run_own_loop() -> tuple[list[str], str]:
    """In a task: an agent's own loop, served by the runner; the feedback and the reply."""
    agent = _OwnLoopAgent()
    runner = _runner(agent, StubService())
    agent.mailbox = runner.client()
    await runner.serve()  # returns once the request task has ended
    return agent.feedback, agent.reply


class _FastAgent(_LoopAgent):
    """An agent that completes 1,000 cycles before its event loop gets a turn."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self.loop = loop
        self.completed: Any = None  # what is called with the count at each

    def on_cycle(self, listener: Any) -> Any:
        self.completed = listener
        return lambda: None

    def run(self) -> None:
        done = threading.Event()

        def complete() -> None:
            for cycles in range(3, 1003):
                self.completed(cycles)
            done.set()

        self.loop.call_soon_threadsafe(complete)
        done.wait(10.0)


async def _cycles_told() -> list[int]:
    """In a task: what the hub is told of such an agent's cycles, two of them before it is served."""
    agent = _FastAgent(asyncio.get_running_loop())
    runner, told = _runner(agent, StubService()), []
    agent.completed(1)
    agent.completed(2)
    await runner.serve()
    with contextlib.suppress(TimeoutError):
        while True:
            told.append((await runner._activity.arecv(0)).stats.ticks)
    return told


class _StopAwareAgent(_LoopAgent):
    """An agent with its own run() that returns on its task's stop, as the contract asks."""

    def __init__(self) -> None:
        super().__init__()
        self.running, self.serving, self.serving_ended = StopSignal(), StopSignal(), StopSignal()
        self.serving_ended_first: bool | None = None

    def run(self) -> None:
        self.running.set()
        this_task().stop.wait()  # in a service's run, the service's stopping
        self.serving_ended_first = self.serving_ended.wait(10.0)  # False only if it never ends


async def _run_until_stopped(agent: _StopAwareAgent) -> None:
    """In a task: an agent's own loop, with the run task's stop as the service's stopping."""
    service = StubService()
    service.stopping = this_task().stop
    runner = _runner(agent, service)
    serve = runner._mailbox.serve

    async def serve_then_mark(handler: Any) -> None:
        agent.serving.set()  # one that is stopped before this has nothing to end
        try:
            await serve(handler)
        finally:
            agent.serving_ended.set()

    runner._mailbox.serve = serve_then_mark  # type: ignore[method-assign]
    await runner.serve()


class _FailingAgent(_LoopAgent):
    """An agent whose own run() raises, at once or as it is told to stop."""

    def __init__(self, *, at_once: bool) -> None:
        super().__init__()
        self.running = StopSignal()
        self._at_once = at_once

    def run(self) -> None:
        self.running.set()
        if not self._at_once:
            this_task().stop.wait()
        raise ValueError("agent failed")


class _HeldAgent(_LoopAgent):
    """An agent whose own run() raises on its stop, with a request it works on until released."""

    def __init__(self, stopping: StopSignal, failure: Exception) -> None:
        super().__init__()
        self.working, self.release = StopSignal(), StopSignal()
        self._stopping, self._failure = stopping, failure

    def run(self) -> None:
        self._stopping.wait()
        raise self._failure

    def record_feedback(self, message: str) -> None:
        self.working.set()
        self.release.wait(10.0)


class TestManagedAgentLoop:
    """A task of the service serves requests while the agent's own run() runs."""

    @pytest.mark.parametrize("failure", [StoppedError("told to stop"), ValueError("agent failed")])
    def test_a_retired_agent_answers_the_request_under_way_though_its_run_raises(
        self, runtime, failure
    ):
        """A wait on the stop raises StoppedError: that is how a run() may well end."""
        service = StubService()
        agent = _HeldAgent(service.stopping, failure)

        async def serve_and_ask() -> None:
            runner = _runner(agent, service)
            finish = runner._mailbox.finish

            def finish_and_release() -> None:
                finish()
                agent.release.set()  # not before run() has raised, and the runner has seen it

            runner._mailbox.finish = finish_and_release  # type: ignore[method-assign]
            delivery = Delivery(FeedbackRequest(message="hi"), new_reply())
            async with Scope(this_task()) as scope:
                serving = scope.spawn(runner.serve, target=Target.LOCAL)
                asking = scope.spawn(runner.client().ask, delivery, target=Target.LOCAL)
                assert await agent.working.stopped(10.0)
                service.retire()
                try:
                    assert (await asking).success
                finally:
                    agent.release.set()
                with pytest.raises(type(failure), match=str(failure)):
                    await serving

        runtime.spawn(serve_and_ask, target=Target.LOCAL).wait(30.0)

    def test_a_stop_ends_request_serving_while_run_still_runs(self, runtime):
        """The stop reaches the request task's wait at once, not after agent.run() returns."""
        agent = _StopAwareAgent()
        task = runtime.spawn(_run_until_stopped, agent, target=Target.LOCAL)
        assert agent.running.wait(10.0)
        assert agent.serving.wait(10.0)

        task.cancel()

        assert task.join(timeout=30.0)
        assert agent.serving_ended_first is True

    @pytest.mark.parametrize("target", [Target.LOCAL, Target.ISOLATED])
    def test_requests_are_served_and_the_poller_ends_with_the_run(self, runtime, target):
        task = runtime.spawn(_run_own_loop, target=target)

        assert task.wait(timeout=30.0) == (["hello"], "FeedbackResponse")

    def test_of_many_cycles_at_once_the_hub_is_told_the_newest_count(self, runtime):
        """However fast the agent is, no reports pile up in its program."""
        assert runtime.spawn(_cycles_told, target=Target.LOCAL).wait(timeout=30.0) == [2, 1002]

    @pytest.mark.parametrize("at_once", [True, False])
    def test_the_run_fails_with_the_agents_own_error(self, runtime, at_once):
        """Also if it fails on its stop, which would be taken for a run that was stopped."""
        agent = _FailingAgent(at_once=at_once)

        async def serve() -> None:
            await _runner(agent, StubService()).serve()

        task = runtime.spawn(serve, target=Target.LOCAL)
        assert agent.running.wait(10.0)
        if not at_once:
            task.cancel()

        with pytest.raises(ValueError, match="agent failed"):
            task.wait(30.0)
        assert task.state is TaskState.FAILED

    def test_the_run_fails_with_the_serving_error(self, runtime):
        """Once agent.run() returns: nobody could have asked the agent any more."""
        agent = _StopAwareAgent()
        agent.run = lambda: None  # type: ignore[method-assign]

        async def serve() -> None:
            runner = _runner(agent, StubService())
            runner._mailbox.serve = AsyncMock(side_effect=ValueError("not served"))
            await runner.serve()

        with pytest.raises(ValueError, match="not served"):
            runtime.spawn(serve, target=Target.LOCAL).wait(30.0)

    def test_a_failure_to_serve_is_logged_while_agent_run_goes_on(self, runtime):
        """The run fails with it only once agent.run() returns, which may take long."""
        error, logged, in_time = ValueError("not served"), threading.Event(), []
        agent, lg = _LoopAgent(), MagicMock()
        agent.run = lambda: in_time.append(logged.wait(10.0))  # type: ignore[attr-defined]
        lg.warning.side_effect = lambda *_, **__: logged.set()

        async def serve() -> None:
            runner = _runner(agent, StubService())
            runner._lg = lg
            runner._mailbox.serve = AsyncMock(side_effect=error)
            await runner.serve()

        with pytest.raises(ValueError, match="not served"):
            runtime.spawn(serve, target=Target.LOCAL).wait(30.0)
        assert in_time == [True]
        lg.warning.assert_called_once_with(
            "request serving ended", extra={"agent": "own-loop", "exception": error}
        )


class _TakesTurns(_LoopAgent):
    """An agent that works on a request, or a cycle, and notes if both were at once."""

    def __init__(self) -> None:
        super().__init__()
        self.working, self.release = StopSignal(), StopSignal()
        self.log: list[str] = []
        self.overlapped = False
        self._busy = False

    def record_feedback(self, message: str) -> None:
        """A request; the first one goes on until it is released."""
        self._work(message)

    def run_once(self) -> None:
        """A cycle."""
        self._work("cycle")

    def _work(self, what: str) -> None:
        self.overlapped |= self._busy
        self._busy = True
        self.log.append(what)
        if what == "first":
            self.working.set()
            self.release.wait(10.0)
        self._busy = False


def test_a_cycle_that_is_due_waits_for_one_request_not_for_all(runtime, test_logger):
    agent, service, requests = _TakesTurns(), StubService(), ["first", *map(str, range(20))]

    async def serve_and_ask() -> None:
        runner = _managed(agent, service=service, schedule_interval=0)
        client = runner.client()
        async with Scope(this_task()) as scope:
            serving = scope.spawn(runner.serve, target=Target.LOCAL)
            asked = [
                scope.spawn(
                    client.ask,
                    Delivery(FeedbackRequest(message=message), new_reply()),
                    target=Target.LOCAL,
                )
                for message in requests
            ]
            assert await agent.working.stopped(10.0)
            agent.release.set()
            for asking in asked:
                await asking
            runner.finish()
            await serving

    runtime.spawn(serve_and_ask, target=Target.LOCAL).wait(30.0)

    first, last = agent.log.index("first"), max(agent.log.index(r) for r in requests)
    assert "cycle" in agent.log[first:last]
    assert not agent.overlapped


class _ExitingAgent(_LoopAgent):
    """An agent whose cycle raises what is no Exception."""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self._error = error

    def run_once(self) -> None:
        raise self._error


@pytest.mark.parametrize("error", [SystemExit(1), asyncio.CancelledError()], ids=repr)
def test_the_run_fails_with_its_cycles(runtime, error):
    """It would go on without any, looking healthy, and no restart policy would act."""
    runner = _managed(_ExitingAgent(error), schedule_interval=0)

    task = runtime.spawn(runner.serve, target=Target.LOCAL)

    assert task.join(5.0)
    assert task.state is TaskState.FAILED


def test_a_chat_agents_steps_wait_for_a_slow_reader(runtime):
    """It reports them on the event loop of its ask, which a wait would block."""
    behind = threading.Event()
    made = SimpleNamespace(
        content="done", input_tokens=1, output_tokens=1, tool_calls=[], finish_reason="stop"
    )

    async def instruct(prompt: str, on_iteration: OnIteration) -> VerbResult[str]:
        try:
            for i in range(6):
                if i == 2:  # the step before is unread: there is no room for this one
                    behind.set()
                await on_iteration(i, made)
        finally:  # it failed on the way: the reader is not to wait for it
            behind.set()
        return VerbResult("done")

    saia = MagicMock(instruct=instruct)
    saia.with_guard.return_value = saia
    saia.compose.return_value = "hi"
    runner, reply = _managed(_agent(saia)), Chan(1)
    letter = Letter(Delivery(AskRequest(question="hi", stream=True), reply))
    work = runtime.spawn(runner._work_on, letter, target=Target.LOCAL)
    first = reply.recv(10.0)
    assert behind.wait(10.0)

    steps = [reply.recv(10.0) for _ in range(5)]

    last = work.wait(10.0)
    assert (last.success, last.error, last.response) == (True, None, "done")
    assert [s.data["iteration"] for s in (first, *steps)] == list(range(6))


class TestAgentRunnerService:
    """External agents' runners, spawned on their program's Services, join and leave a real hub."""

    @pytest.fixture
    def hub_on_port(self, runtime):
        """A started hub, and its bus's port."""
        with hub_on_a_free_port(runtime) as started:
            yield started

    @pytest.fixture
    def hub(self, hub_on_port):
        return hub_on_port[0]

    @pytest.fixture
    def services(self, test_logger):
        with Runtime(test_logger, RuntimeConfig(default_target=Target.ISOLATED)) as rt:
            yield Services.start(rt)

    @pytest.fixture
    def bus(self, hub_on_port, services, test_logger):
        """The program's bus, on its Services."""
        bus = ZMQWorkerBus(test_logger, WorkerBusConfig(router_port=hub_on_port[1]))
        services.spawn(bus)
        return bus

    def test_the_hub_asks_every_agent_of_the_program(self, hub, services, bus, test_logger):
        names = ("one", "two", "three")
        handlers = {name: MockHandler() for name in names}
        for name in names:
            handlers[name].ask_response = f"from {name}"
            services.spawn(AgentRunner(test_logger, handlers[name], name, bus)).wait_ready()

        answers = [hub.ask(name, "hi", timeout=10.0) for name in names]
        hub.feedback("two", "well done")

        assert answers == [Answer(f"from {name}", "s-new") for name in names]
        assert handlers["two"].feedback_calls == ["well done"]

    def test_the_runner_of_an_agent_that_the_hub_stops_ends(
        self, hub, services, bus, test_logger, monkeypatch
    ):
        """In order, and only that one: the program's other agent works on."""
        monkeypatch.setattr(bus, "_lg", MagicMock())
        tasks = {}
        for name in ("stopped", "other"):
            tasks[name] = services.spawn(AgentRunner(test_logger, MockHandler(), name, bus))
            tasks[name].wait_ready()

        hub.stop_agent("stopped")

        assert tasks["stopped"].join(10.0)
        assert tasks["stopped"].state is TaskState.SUCCEEDED
        bus._lg.warning.assert_not_called()
        assert hub.ask("other", "hi", timeout=10.0).response
        assert tasks["other"].state is TaskState.RUNNING

    def test_the_runners_unregister_before_the_bus_stops(self, hub, services, bus, test_logger):
        """Stopping the Services at once: a runner still needs the bus as it ends."""
        services.spawn(AgentRunner(test_logger, MockHandler(), "ext-agent", bus)).wait_ready()

        services.cancel().join()

        assert hub.registry.get("ext-agent") is None

    def test_an_agent_whose_bus_ends_under_it_fails(self, services, bus, test_logger):
        """Nothing can reach it any more: it does not wait on, looking alive."""
        runner = AgentRunner(test_logger, MockHandler(), "ext-agent", bus)
        task = services.spawn(runner)
        task.wait_ready()

        services.current(bus.name, timeout=10.0).cancel().join()

        assert task.join(10.0)
        assert task.state is TaskState.FAILED

    def test_ready_once_registered_and_unregistered_once_removed(
        self, hub, services, bus, test_logger
    ):
        """It runs where its default_target says, LOCAL, whatever the runtime's default."""
        runner = AgentRunner(test_logger, MockHandler(), "ext-agent", bus)

        task = services.spawn(runner)
        task.wait_ready()

        assert task.process is None  # on a thread of this process
        assert hub.registry.get("ext-agent") is not None

        services.remove("ext-agent").join()

        assert task.state is TaskState.STOPPED
        assert hub.registry.get("ext-agent") is None

    def test_request_shutdown_ends_the_service_without_a_restart(
        self, hub, services, bus, test_logger
    ):
        """The runner retires and its run returns: even "always" does not restart it."""
        runner = AgentRunner(test_logger, MockHandler(), "ext-agent", bus)
        task = services.spawn(runner, restart=RestartPolicy(on="always", max_restarts=3))
        task.wait_ready()

        runner.request_shutdown()

        assert services.current("ext-agent", after=task, timeout=10.0) is None
        assert task.state is TaskState.SUCCEEDED  # its run returned
        assert hub.registry.get("ext-agent") is None

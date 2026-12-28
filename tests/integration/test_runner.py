# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The runners on a real runtime: an agent's own loop, and AgentRunner as a service."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from appinfra.runtime import (
    Chan,
    InboxClient,
    InboxConfig,
    Runtime,
    StopSignal,
    Target,
    TaskState,
    this_task,
)
from appinfra.runtime import Config as RuntimeConfig
from appinfra.service import RestartPolicy, Services
from llm_saia import TaskResult

from llm_gent.agents.default.agent import OnIteration
from llm_gent.bus.protocol import AskRequest, FeedbackRequest
from llm_gent.bus.transport import ZMQWorkerBus
from llm_gent.runtime import Answer
from llm_gent.runtime.runner import AgentRunner, ManagedAgentRunner

from ..unit.test_runner import MockHandler, StubService, _managed
from ..unit.test_sessions import _agent
from ._ports import start_on_free_ports, worker_config
from .test_hub import _start_hub


pytestmark = pytest.mark.integration


class _OwnLoopAgent:
    """An agent with its own run(): it sends itself a request and returns once it is served."""

    name = "own-loop"

    def __init__(self) -> None:
        self.feedback: list[str] = []
        self.reply = ""
        self.inbox: InboxClient | None = None  # its own, once a runner has it

    def run(self) -> None:
        self.reply = type(self.inbox.submit(FeedbackRequest(message="hello"), 10.0)).__name__

    def record_feedback(self, message: str) -> None:
        self.feedback.append(message)

    def stop(self) -> None:
        pass


def _runner(agent: Any, service: StubService) -> ManagedAgentRunner:
    """A runner of ``agent``, with no hub to tell."""
    return ManagedAgentRunner(
        lg=this_task().lg,
        agent=agent,
        runs=Chan(None),
        inbox_config=InboxConfig(),
        service=service,
    )


def _run_own_loop() -> tuple[list[str], str]:
    """In a task: an agent's own loop, served by the runner; the feedback and the reply."""
    agent = _OwnLoopAgent()
    runner = _runner(agent, StubService())
    agent.inbox = runner._inbox.client()
    runner._run_agent_loop()  # returns once the poller task has ended
    return agent.feedback, agent.reply


class _StopAwareAgent:
    """An agent with its own run() that returns on its task's stop, as the contract asks."""

    name = "stop-aware"

    def __init__(self, serving_ended: StopSignal) -> None:
        self.running = StopSignal()
        self.serving_ended_first: bool | None = None
        self._serving_ended = serving_ended

    def run(self) -> None:
        self.running.set()
        this_task().stop.wait()  # in a service's run, the service's stopping
        self.serving_ended_first = self._serving_ended.wait(10.0)  # False only if it never ends

    def stop(self) -> None:
        pass


def _run_until_stopped(agent: _StopAwareAgent, serving_ended: StopSignal) -> None:
    """In a task: an agent's own loop, with the run task's stop as the service's stopping."""
    service = StubService()
    service.stopping = this_task().stop
    runner = _runner(agent, service)
    serve = runner._serve_requests

    def serve_then_mark() -> None:
        try:
            serve()
        finally:
            serving_ended.set()

    runner._serve_requests = serve_then_mark  # type: ignore[method-assign]
    runner._run_agent_loop()


class TestManagedAgentLoop:
    """A task of the service serves requests while the agent's own run() runs."""

    def test_a_stop_ends_request_serving_while_run_still_runs(self, runtime):
        """The stop reaches the request task's wait at once, not after agent.run() returns."""
        serving_ended = StopSignal()
        agent = _StopAwareAgent(serving_ended)
        task = runtime.spawn(lambda: _run_until_stopped(agent, serving_ended), target=Target.LOCAL)
        assert agent.running.wait(10.0)

        task.cancel()

        assert task.join(timeout=30.0)
        assert agent.serving_ended_first is True

    @pytest.fixture
    def runtime(self, test_logger):
        with Runtime(test_logger) as rt:
            yield rt

    @pytest.mark.parametrize("target", [Target.LOCAL, Target.ISOLATED])
    def test_requests_are_served_and_the_poller_ends_with_the_run(self, runtime, target):
        task = runtime.spawn(_run_own_loop, target=target)

        assert task.wait(timeout=30.0) == (["hello"], "FeedbackResponse")


def test_a_chat_agents_steps_wait_for_a_slow_reader():
    """It reports them on the event loop of its ask, which a wait would block."""
    behind = threading.Event()
    made = SimpleNamespace(input_tokens=1, output_tokens=1, tool_calls=[])

    async def complete(prompt: str, on_iteration: OnIteration) -> TaskResult:
        try:
            for i in range(6):
                if i == 2:  # the step before is unread: there is no room for this one
                    behind.set()
                await on_iteration(i, made)
        finally:  # it failed on the way: the reader is not to wait for it
            behind.set()
        return TaskResult(completed=True, output="done", iterations=6, history=[])

    saia = MagicMock(complete=complete)
    saia.compose.return_value = "hi"
    runner = _managed(_agent(saia), inbox_config=InboxConfig(max_unread=1))
    with ThreadPoolExecutor(1) as pool:
        served = pool.submit(runner._serve_next, 10.0, StopSignal())
        chunks = runner._inbox.client().stream(AskRequest(question="hi", stream=True), 10.0)
        first = next(chunks)
        assert behind.wait(10.0)

        *steps, last = chunks

        served.result(10.0)
    assert (last.success, last.error, last.response) == (True, None, "done")
    assert [s.data["iteration"] for s in (first, *steps)] == list(range(6))


class TestAgentRunnerService:
    """External agents' runners, spawned on their program's Services, join and leave a real hub."""

    @pytest.fixture
    def hub_on_ports(self, test_logger):
        hub, ports = start_on_free_ports(lambda p: _start_hub(test_logger, p))
        yield hub, ports
        hub.stop()

    @pytest.fixture
    def hub(self, hub_on_ports):
        return hub_on_ports[0]

    @pytest.fixture
    def services(self, test_logger):
        with Runtime(test_logger, RuntimeConfig(default_target=Target.ISOLATED)) as rt:
            yield Services.start(rt)

    @pytest.fixture
    def bus(self, hub_on_ports, services, test_logger):
        """The program's bus, on its Services."""
        bus = ZMQWorkerBus(test_logger, worker_config(hub_on_ports[1]))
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

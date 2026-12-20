# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The runners on a real runtime: an agent's own loop, and AgentRunner as a service."""

from typing import Any

import pytest
from appinfra.runtime import (
    Correlator,
    Latest,
    Runtime,
    StopSignal,
    Target,
    TaskState,
    this_task,
)
from appinfra.service import Config as ServicesConfig
from appinfra.service import RestartPolicy, Services

from llm_gent.bus.protocol import FeedbackRequest, Message
from llm_gent.bus.transport import WorkerBusConfig
from llm_gent.runtime.runner import AgentRunner, ManagedAgentRunner

from ..unit.test_runner import MockHandler
from ._ports import start_on_free_ports, worker_config
from .test_hub import _start_hub


pytestmark = pytest.mark.integration


class _OwnLoopAgent:
    """An agent with its own run(): it sends itself a request and returns once it is served."""

    name = "own-loop"
    cycle_count = 0

    def __init__(self, channel: Correlator[Any], replies: Latest[list[Message]]) -> None:
        self.feedback: list[str] = []
        self._channel = channel
        self._replies = replies

    def run(self) -> None:
        self._channel.deliver(FeedbackRequest(message="hello"))
        self._replies.wait(lambda sent: len(sent) == 1, timeout=10.0)

    def record_feedback(self, message: str) -> None:
        self.feedback.append(message)

    def stop(self) -> None:
        pass


def _run_own_loop() -> tuple[list[str], list[str]]:
    """In a task: an agent's own loop, served by the runner; the feedback and replies."""
    replies: Latest[list[Message]] = Latest([])

    def send(message: Message, timeout: float | None) -> None:
        replies.set([*replies.get(), message])

    channel: Correlator[Any] = Correlator(
        send, key=lambda m: m.id, failed=lambda _: False, final=lambda _: True
    )
    agent = _OwnLoopAgent(channel, replies)
    runner = ManagedAgentRunner(
        lg=this_task().lg, agent=agent, bus_config=WorkerBusConfig(), stopping=StopSignal()
    )
    runner._channel = channel
    runner._run_agent_loop()  # returns once the poller task has ended
    return agent.feedback, [type(m).__name__ for m in replies.get()]


class _StopAwareAgent:
    """An agent with its own run() that returns on its task's stop, as the contract asks."""

    name = "stop-aware"
    cycle_count = 0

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
    """In a task: an agent's own loop, with the run task's stop as the runner's stopping."""
    channel: Correlator[Any] = Correlator(
        lambda _m, _t: None, key=lambda m: m.id, failed=lambda _: False, final=lambda _: True
    )
    runner = ManagedAgentRunner(
        lg=this_task().lg, agent=agent, bus_config=WorkerBusConfig(), stopping=this_task().stop
    )
    runner._channel = channel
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
        rt = Runtime(test_logger)
        rt.start()
        yield rt
        rt.shutdown()

    @pytest.mark.parametrize("target", [Target.LOCAL, Target.ISOLATED])
    def test_requests_are_served_and_the_poller_ends_with_the_run(self, runtime, target):
        task = runtime.spawn(_run_own_loop, target=target)

        assert task.wait(timeout=30.0) == (["hello"], ["FeedbackResponse"])


class TestAgentRunnerService:
    """An external agent's runner, spawned on its own Services, joins and leaves a real hub."""

    @pytest.fixture
    def hub(self, test_logger):
        hub, ports = start_on_free_ports(lambda p: _start_hub(test_logger, p))
        yield hub, ports
        hub.stop()

    @pytest.fixture
    def services(self, test_logger):
        rt = Runtime(test_logger)
        rt.start()
        services = Services.start(rt, ServicesConfig(target=Target.ISOLATED))
        yield services
        services.cancel().join()
        rt.shutdown()

    def test_ready_once_registered_and_unregistered_once_removed(self, hub, services, test_logger):
        """It runs where its default_target says, LOCAL, whatever the Services' default."""
        hub, ports = hub
        runner = AgentRunner(test_logger, MockHandler(), "ext-agent", worker_config(ports))

        task = services.spawn(runner)
        task.wait_ready()

        assert task.process is None  # on a thread of this process
        assert hub.registry.get("ext-agent") is not None

        services.remove("ext-agent").join()

        assert task.state is TaskState.STOPPED
        assert hub.registry.get("ext-agent") is None

    def test_request_shutdown_ends_the_service_without_a_restart(self, hub, services, test_logger):
        """The run sets its own stop and returns: told stopped, even "always" does not restart it."""
        hub, ports = hub
        runner = AgentRunner(test_logger, MockHandler(), "ext-agent", worker_config(ports))
        task = services.spawn(runner, restart=RestartPolicy(on="always", max_restarts=3))
        task.wait_ready()

        runner.request_shutdown()

        assert services.current("ext-agent", after=task, timeout=10.0) is None
        assert task.state is TaskState.SUCCEEDED  # its run returned
        assert hub.registry.get("ext-agent") is None

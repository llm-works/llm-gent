# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Integration tests for the Hub with real ZMQ bus."""

import os
import signal
import threading
from typing import Any

import pytest
from appinfra import DotDict
from appinfra.runtime import Runtime, Target, TaskState, this_task
from appinfra.service import Config as ServicesConfig
from appinfra.service import Service, Services

from llm_gent.agents.default import Agent, ChatAgent
from llm_gent.agents.default import Factory as DefaultFactory
from llm_gent.bus.client import HUB
from llm_gent.bus.protocol import (
    AgentStats,
    HeartbeatRequest,
    HeartbeatResponse,
    RegisterRequest,
    UnregisterRequest,
)
from llm_gent.bus.transport import HEARTBEAT, ZMQWorkerBus
from llm_gent.core.agent import AskStep, ExecutionResult, OnAskStep
from llm_gent.hub import Hub, HubConfig
from llm_gent.runtime import Answer
from llm_gent.runtime.service import spawn_agent
from tests.integration._ports import coordinator_config, start_on_free_ports, worker_config
from tests.integration._zmq import holds, send_until


pytestmark = pytest.mark.integration


def _start_hub(lg: Any, ports: list[int]) -> tuple[Hub, list[int]]:
    """A started Hub bound to ``ports``; no shutdown grace (these tests run no agents)."""
    hub_config = HubConfig(
        bus=coordinator_config(ports),
        health_check_interval=60.0,
        shutdown_grace_secs=0.0,
    )
    hub = Hub(lg, hub_config)
    hub.start()
    return hub, ports


@pytest.fixture
def hub_on_ports(test_logger):
    hub, ports = start_on_free_ports(lambda p: _start_hub(test_logger, p))
    yield hub, ports
    hub.stop()


@pytest.fixture
def hub(hub_on_ports):
    return hub_on_ports[0]


class TestAgentsOfAnotherProgram:
    """Agents of a program outside the hub register over that program's one bus."""

    @pytest.fixture
    def program(self, hub_on_ports, test_logger):
        with Runtime(test_logger) as rt:
            bus = ZMQWorkerBus(test_logger, worker_config(hub_on_ports[1]))
            Services.start(rt, ServicesConfig(target=Target.LOCAL)).spawn(bus).wait_ready()
            yield bus

    def test_every_one_registers(self, hub, program):
        for name in ("a", "b", "c"):
            req = RegisterRequest(agent_id=name, capabilities=[f"does-{name}"])
            program.client(name).submit(HUB, req, 5.0)

        capabilities = {a.id: a.capabilities for a in hub.registry.list_agents()}
        assert capabilities == {"a": ["does-a"], "b": ["does-b"], "c": ["does-c"]}

    def test_one_unregisters(self, hub, program):
        for name in ("a", "b"):
            program.client(name).submit(HUB, RegisterRequest(agent_id=name), 5.0)

        program.client("a").submit(HUB, UnregisterRequest(agent_id="a"), 5.0)

        assert [a.id for a in hub.registry.list_agents()] == ["b"]

    def test_a_heartbeat_updates_the_registry(self, hub, program):
        client = program.client("a")
        client.submit(HUB, RegisterRequest(agent_id="a"), 5.0)
        heartbeat = HeartbeatResponse(id="1", agent_id="a", stats=AgentStats(ticks=42))

        def updated() -> bool:
            info = hub.registry.get("a")
            return info is not None and info.stats.ticks == 42

        send_until(lambda: client.publish(HEARTBEAT, heartbeat), holds(updated))


def _agent_config(execution: str) -> DotDict:
    """A default prompt agent's config, run on a thread or in a process of its own."""
    return DotDict({"identity": {"name": "svc-agent"}, "execution": execution})


def _echo_config(name: str, execution: str) -> DotDict:
    """The config of an :class:`_Echo` agent."""
    return DotDict(
        {"identity": {"name": name}, "execution": execution, "module": __name__, "echo": True}
    )


class _Echo(ChatAgent):
    """Answers with its name and the question, reporting one step first; to "hang", never."""

    def ask(
        self, question: str, session: str | None = None, *, on_step: OnAskStep | None = None
    ) -> ExecutionResult:
        if on_step is not None:
            on_step(AskStep("thinking", {"about": question}))
        if question == "hang":
            threading.Event().wait(60.0)  # its process is killed before
        return ExecutionResult(success=True, content=f"{self.name}: {question}", session="s")


class _DeafService(Service):
    """Runs on past its stop, as an agent in an LLM call does."""

    name = "deaf"

    def run(self) -> None:
        self.stopping.wait()
        threading.Event().wait(10.0)  # runs out only if the stop limit does not hold


class _FailsOnItsStop(Agent):
    """An agent whose own loop raises once it is told to stop."""

    def run(self) -> None:
        this_task().stop.wait()
        raise RuntimeError("failed after its stop")


class Factory(DefaultFactory):
    """Makes this module one that an agent's config can name."""

    agent_class = _FailsOnItsStop

    def _new_agent(self, agent_class: Any, config: DotDict) -> Any:
        return super()._new_agent(_Echo if config.get("echo") else agent_class, config)


@pytest.mark.parametrize("execution", ["thread", "process"])
class TestAsks:
    """The hub asks an agent it started, on a thread or in a process of its own."""

    def test_an_ask_is_answered(self, hub, execution):
        hub.start_agent("a", _echo_config("a", execution))

        assert hub.ask("a", "hello", timeout=20.0) == Answer("a: hello", "s")

    def test_a_streamed_ask_gives_the_steps_then_the_answer(self, hub, execution):
        hub.start_agent("a", _echo_config("a", execution))

        chunks = list(hub.ask_stream("a", "hello", timeout=20.0))

        assert chunks == [AskStep("thinking", {"about": "hello"}), Answer("a: hello", "s")]

    def test_a_stopped_agent_is_not_asked(self, hub, execution):
        hub.start_agent("a", _echo_config("a", execution))
        hub.stop_agent("a")

        with pytest.raises(KeyError, match="Agent not found: a"):
            hub.ask("a", "hello")


def test_an_agent_whose_process_was_killed_is_asked_again_once_restarted(hub):
    hub.start_agent("a", _echo_config("a", "process"))
    first = hub._services.current("a", timeout=5.0)

    os.kill(first.process.detail().pid, signal.SIGKILL)
    first.join()
    hub._services.current("a", after=first, timeout=30.0).wait_ready()

    assert hub.ask("a", "hello", timeout=20.0).response == "a: hello"


def test_a_busy_agent_in_a_process_of_its_own_answers_a_heartbeat(hub):
    hub._config.stop_timeout = 0.05  # it runs past its stop
    hub.start_agent("a", _echo_config("a", "process"))
    chunks = hub.ask_stream("a", "hang", timeout=20.0)
    next(chunks)
    before = hub.registry.get("a").last_heartbeat

    send_until(
        lambda: hub.broadcast(HeartbeatRequest(round_id="r")),
        holds(lambda: hub.registry.get("a").last_heartbeat > before),
    )


class TestAskOfAKilledAgent:
    """An ask whose agent is killed meanwhile fails, instead of waiting for its limit."""

    def test_it_fails_once_the_agent_is_stopped(self, hub):
        """The agent runs past its stop limit in the ask, so its process is killed."""
        hub._config.stop_timeout = 0.05
        hub.start_agent("a", _echo_config("a", "process"))
        chunks = hub.ask_stream("a", "hang", timeout=20.0)
        assert next(chunks) == AskStep("thinking", {"about": "hang"})

        hub.stop_agent("a")

        with pytest.raises(RuntimeError, match="agent a was removed from the bus"):
            next(chunks)

    def test_it_fails_once_the_agent_has_restarted(self, hub):
        hub.start_agent("a", _echo_config("a", "process"))
        chunks = hub.ask_stream("a", "hang", timeout=20.0)
        next(chunks)

        os.kill(hub._services.current("a", timeout=5.0).process.detail().pid, signal.SIGKILL)

        with pytest.raises(RuntimeError, match="agent a has registered anew"):
            next(chunks)


class TestInjectedAgentService:
    """An injected agent runs as a service on the hub's runtime until it is stopped."""

    def test_thread_agent_runs_until_stopped(self, hub):
        hub.start_agent("svc-agent", _agent_config("thread"))
        task = hub._services.current("svc-agent", timeout=1.0)
        assert task is not None
        assert task.state is TaskState.RUNNING

        hub.stop_agent("svc-agent")

        assert task.state is TaskState.STOPPED
        assert hub._services.current("svc-agent", timeout=1.0) is None

    def test_process_agent_ends_on_its_signal(self, hub):
        """The isolated agent's run returns once stopped: its process exits 0, not by a signal."""
        hub.start_agent("svc-agent", _agent_config("process"))
        task = hub._services.current("svc-agent", timeout=1.0)
        assert task is not None
        assert task.state is TaskState.RUNNING

        hub.stop_agent("svc-agent")

        assert task.state is TaskState.STOPPED
        assert task.process.detail().exitcode == 0
        assert hub._services.current("svc-agent", timeout=1.0) is None

    def test_hub_stop_ends_a_running_agent_and_cleans_it_up(self, hub):
        """stop() ends the agent through the Services, then unregisters it."""
        hub.start_agent("svc-agent", _agent_config("thread"))
        task = hub._services.current("svc-agent", timeout=1.0)
        assert task is not None

        hub.stop()

        assert task.state is TaskState.STOPPED
        assert hub.registry.get("svc-agent") is None
        assert hub._injected == set()

    def test_hub_stop_kills_a_process_agent_past_its_limit(self, hub):
        hub._config.stop_timeout = 0.05
        task = spawn_agent(
            hub._services, _DeafService(), target=Target.ISOLATED, restart=None, stop_timeout=0.05
        )
        hub._injected.add("deaf")

        hub.stop()

        assert task.process.detail().exitcode == -signal.SIGKILL

    @pytest.mark.parametrize("execution", ["thread", "process"])
    def test_an_agent_failing_after_the_shutdown_notice_is_not_restarted(self, hub, execution):
        """The notice ends the agent for good, though the hub restarts one that failed."""
        hub.start_agent("svc-agent", _agent_config(execution) | {"module": __name__})
        task = hub._services.current("svc-agent", timeout=1.0)

        send_until(lambda: hub._broadcast_shutdown("test"), lambda wait: task.join(timeout=wait))

        assert hub._services.current("svc-agent", after=task, timeout=10.0) is None
        assert task.state is TaskState.FAILED  # by its own error, not cancelled

    @pytest.mark.parametrize("execution", ["thread", "process"])
    def test_start_agent_returns_once_the_agent_has_registered(self, hub, execution):
        """Its RegisterRequest has reached the hub: the hub can route an ask to it."""
        entry = hub.start_agent("svc-agent", _agent_config(execution))

        assert entry.last_heartbeat > entry.registered_at  # merged by its own registration

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Integration tests for the Hub with real ZMQ bus."""

import signal
import threading
from typing import Any

import pytest
from appinfra import DotDict
from appinfra.runtime import Correlator, Target, TaskState, this_task
from appinfra.service import Service

from llm_gent.agents.default import Agent
from llm_gent.agents.default import Factory as DefaultFactory
from llm_gent.bus.protocol import RegisterRequest, UnregisterRequest
from llm_gent.bus.transport import ZMQWorkerBus
from llm_gent.hub import Hub, HubConfig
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
    hub = Hub(lg, hub_config, bus_config=worker_config(ports))
    hub.start()
    return hub, ports


@pytest.fixture
def hub_and_worker():
    """Start a real Hub + worker bus with channel.

    The worker's DEALER transport queues requests until it has connected.
    """
    from unittest.mock import MagicMock

    lg = MagicMock()
    hub, ports = start_on_free_ports(lambda p: _start_hub(lg, p))
    worker = ZMQWorkerBus(lg, "test-worker", worker_config(ports))
    worker.start()

    assert worker.transport is not None
    channel: Correlator[Any] = worker.transport.correlator

    yield hub, worker, channel

    channel.close()
    worker.stop()
    hub.stop()


class TestHubRegistrationFlow:
    """End-to-end registration flow through real bus."""

    def test_worker_registers_with_hub(self, hub_and_worker):
        """Worker registers via channel, appears in hub registry."""
        hub, worker, channel = hub_and_worker

        req = RegisterRequest(agent_id="test-worker", capabilities=["search"])
        channel.submit(req, timeout=5.0)

        info = hub.registry.get("test-worker")
        assert info is not None
        assert info.capabilities == ["search"]

    def test_worker_unregisters_from_hub(self, hub_and_worker):
        """Worker unregisters via channel, removed from hub registry."""
        hub, worker, channel = hub_and_worker

        channel.submit(RegisterRequest(agent_id="test-worker"), timeout=5.0)
        assert hub.registry.count == 1

        channel.submit(UnregisterRequest(agent_id="test-worker"), timeout=5.0)
        assert hub.registry.count == 0


class TestHubHeartbeatFlow:
    """End-to-end heartbeat flow through real bus."""

    def test_worker_heartbeat_updates_registry(self, hub_and_worker):
        """Worker heartbeat via pub/sub updates registry stats."""
        hub, worker, channel = hub_and_worker

        channel.submit(RegisterRequest(agent_id="test-worker"), timeout=5.0)

        def updated() -> bool:
            info = hub.registry.get("test-worker")
            return info is not None and info.stats.ticks == 42

        send_until(lambda: worker.publish_heartbeat({"ticks": 42, "errors": 2}), holds(updated))


class TestHubMultipleWorkers:
    """Hub with multiple workers."""

    @pytest.fixture
    def hub_and_workers(self):
        from unittest.mock import MagicMock

        lg = MagicMock()
        hub, ports = start_on_free_ports(lambda p: _start_hub(lg, p))

        workers = []
        channels = []
        for i in range(3):
            w = ZMQWorkerBus(lg, f"worker-{i}", worker_config(ports))
            w.start()
            workers.append(w)
            assert w.transport is not None
            ch: Correlator[Any] = w.transport.correlator
            channels.append(ch)

        yield hub, workers, channels

        for ch in channels:
            ch.close()
        for w in workers:
            w.stop()
        hub.stop()

    def test_all_workers_register(self, hub_and_workers):
        """All workers register and appear in registry."""
        hub, workers, channels = hub_and_workers

        for w, ch in zip(workers, channels, strict=True):
            ch.submit(RegisterRequest(agent_id=w.agent_id, capabilities=["test"]), timeout=5.0)

        assert hub.registry.count == 3
        ids = {a.id for a in hub.registry.list_agents()}
        assert ids == {"worker-0", "worker-1", "worker-2"}


def _agent_config(execution: str) -> DotDict:
    """A default prompt agent's config, run on a thread or in a process of its own."""
    return DotDict({"identity": {"name": "svc-agent"}, "execution": execution})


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


class TestInjectedAgentService:
    """An injected agent runs as a service on the hub's runtime until it is stopped."""

    @pytest.fixture
    def hub(self, test_logger):
        hub, _ = start_on_free_ports(lambda p: _start_hub(test_logger, p))
        yield hub
        hub.stop()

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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The bus on a real runtime, its programs connected over real ZMQ sockets on localhost."""

import contextlib
import errno
import queue
import socket
import threading
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import pytest
import zmq
from appinfra.runtime import Chan, ChanClosedError, Runtime, Target
from appinfra.service import Config as ServicesConfig
from appinfra.service import Services

from llm_gent.bus.client import HUB, Call, Client
from llm_gent.bus.protocol import (
    AgentStats,
    AskProgress,
    AskRequest,
    AskResponse,
    FeedbackRequest,
    HeartbeatRequest,
    HeartbeatResponse,
    Message,
    RegisterRequest,
    RegisterResponse,
    Request,
    Response,
    UnregisterRequest,
    UnregisterResponse,
)
from llm_gent.bus.transport import HEARTBEAT, ZMQCoordinatorBus, ZMQWorkerBus
from tests.integration._ports import (
    coordinator_config,
    start_on_free_ports,
    worker_config,
)
from tests.integration._zmq import holds, send_until


pytestmark = pytest.mark.integration

LIMIT = 10.0
"""Seconds a wait may take before the test fails."""


def _register(request: Request, _: str | None) -> Response:
    """A hub that takes every registration."""
    if isinstance(request, RegisterRequest):
        return RegisterResponse(id=request.id, agent_id=request.agent_id)
    if isinstance(request, UnregisterRequest):
        return UnregisterResponse(id=request.id, agent_id=request.agent_id)
    return Response(id=request.id, success=False, error="unknown")


@dataclass
class _Swarm:
    """The hub's bus, on ``services``, and the buses of two other programs, each on its own."""

    services: Services
    hub: ZMQCoordinatorBus
    programs: list[ZMQWorkerBus]
    programs_services: list[Services]

    def join(self, bus: ZMQCoordinatorBus | ZMQWorkerBus, name: str) -> tuple[Client, Chan[Any]]:
        """Register agent ``name`` on ``bus``; its client and its Chan."""
        client, inbox = bus.client(name), Chan[Any](None)
        response = client.submit(HUB, RegisterRequest(agent_id=name), LIMIT, inbox=inbox)
        assert response.success
        return client, inbox


def _bound_bus(lg: Any, ports: list[int]) -> tuple[ZMQCoordinatorBus, list[int]]:
    bus = ZMQCoordinatorBus(lg, coordinator_config(ports))
    bus.bind()
    return bus, ports


def _started_services(runtime: Runtime) -> Services:
    return Services.start(runtime, ServicesConfig(target=Target.LOCAL))


@pytest.fixture
def swarm(test_logger) -> Generator[_Swarm, None, None]:
    hub, ports = start_on_free_ports(lambda p: _bound_bus(test_logger, p))
    hub.on_request(_register)
    programs = [ZMQWorkerBus(test_logger, worker_config(ports)) for _ in range(2)]
    with Runtime(test_logger) as hubs, Runtime(test_logger) as first, Runtime(test_logger) as last:
        services = _started_services(hubs)
        services.spawn(hub).wait_ready()
        others = [_started_services(first), _started_services(last)]
        for other, bus in zip(others, programs, strict=True):
            other.spawn(bus).wait_ready()
        yield _Swarm(services, hub, programs, others)


@pytest.fixture
def serve() -> Generator[Callable[..., None], None, None]:
    """Answers what comes to an agent's Chan, on a thread each, until the test ends."""
    served: list[tuple[Chan[Any], threading.Thread]] = []

    def start(inbox: Chan[Any], reply: Callable[[Call], None]) -> None:
        def run() -> None:
            for item in inbox:
                if isinstance(item, Call):
                    reply(item)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        served.append((inbox, thread))

    yield start
    for inbox, thread in served:
        inbox.close()
        thread.join(LIMIT)


def _echo(call: Call) -> None:
    """Answer an ask with its question, two steps ahead of it if streamed."""
    request = call.request
    assert isinstance(request, AskRequest)
    if request.stream:
        for step in ("one", "two"):
            call.answer(AskProgress(id=request.id, name=step))
    call.answer(AskResponse(id=request.id, response=request.question, session=call.source))


class TestRequests:
    """Requests between the hub and agents of its process, or of another program."""

    def test_an_agent_registers_and_unregisters_from_another_program(self, swarm):
        client, _ = swarm.join(swarm.programs[0], "a")

        response = client.submit(HUB, UnregisterRequest(agent_id="a"), LIMIT)

        assert isinstance(response, UnregisterResponse)

    def test_a_failed_response_arrives_as_one(self, swarm):
        client = swarm.programs[0].client("a")

        response = client.submit(HUB, FeedbackRequest(message="?"), LIMIT)

        assert (response.success, response.error) == (False, "unknown")

    def test_a_hub_handler_that_raises_fails_the_request(self, swarm):
        def broken(request: Request, _: str | None) -> Response:
            raise ValueError("broken handler")

        swarm.hub.on_request(broken)

        response = swarm.programs[0].client("a").submit(HUB, FeedbackRequest(message="?"), LIMIT)

        assert not response.success
        assert "broken handler" in (response.error or "")

    @pytest.mark.parametrize("asker", ["hub", "same program", "other program"])
    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_an_agent_is_asked_wherever_it_and_the_asker_are(self, swarm, serve, home, asker):
        """The hub's process and two other programs: the asker names the agent, no more."""
        bus = swarm.hub if home == "hub" else swarm.programs[0]
        askers = {"hub": swarm.hub, "same program": bus, "other program": swarm.programs[1]}
        serve(swarm.join(bus, "echo")[1], _echo)
        client = askers[asker].client("asker")
        ask = AskRequest(question="hi", stream=True)

        *steps, last = client.stream("echo", ask, LIMIT)

        assert [s.name for s in steps] == ["one", "two"]
        assert (last.response, last.session) == ("hi", "asker")

    @pytest.mark.parametrize("where", ["hub", "program"])
    def test_asking_an_agent_nobody_knows_fails_at_once(self, swarm, where):
        bus = swarm.hub if where == "hub" else swarm.programs[0]

        response = bus.client("asker").submit("nobody", AskRequest(question="hi"), LIMIT)

        assert response.error == "agent nobody is not on the bus"

    def test_an_agent_that_unregistered_is_not_asked(self, swarm):
        client, inbox = swarm.join(swarm.programs[0], "a")
        client.submit(HUB, UnregisterRequest(agent_id="a"), LIMIT)

        response = swarm.hub.client(HUB).submit("a", AskRequest(question="hi"), LIMIT)

        assert not response.success
        assert len(inbox) == 0

    def test_an_agent_whose_chan_is_closed_is_not_on_the_bus(self, swarm):
        _, inbox = swarm.join(swarm.hub, "a")
        inbox.close()

        response = swarm.hub.client(HUB).submit("a", AskRequest(question="hi"), LIMIT)

        assert response.error == "agent a is not on the bus"

    def test_an_agent_whose_program_has_gone_is_not_on_the_bus(self, swarm):
        """Its program ended without unregistering it: asking it fails, and does not wait."""
        swarm.join(swarm.programs[0], "a")
        swarm.programs_services[0].remove(swarm.programs[0].name).join()
        client = swarm.hub.client(HUB)

        def refused() -> bool:
            with contextlib.suppress(TimeoutError):  # the hub's socket has not noticed yet
                response = client.submit("a", AskRequest(question="hi"), 0.05)
                return response.error == "agent a is not on the bus"
            return False

        send_until(lambda: None, holds(refused))
        assert swarm.hub._asked == {}

    def test_a_caller_that_gives_up_leaves_nothing_behind(self, swarm, serve):
        """The request to another program is forgotten; the next one is answered."""
        _, inbox = swarm.join(swarm.programs[0], "a")
        client = swarm.hub.client(HUB)
        with pytest.raises(TimeoutError):
            client.submit("a", AskRequest(question="unread"), 0.01)

        serve(inbox, _echo)

        assert client.submit("a", AskRequest(question="hi"), LIMIT).response == "hi"
        assert swarm.hub._asked == {}


class TestStop:
    """What still waits when a bus stops fails, instead of waiting for its limit."""

    def test_requests_waiting_for_an_agent_elsewhere_fail(self, swarm):
        _, inbox = swarm.join(swarm.programs[0], "a")
        client = swarm.hub.client(HUB)
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(client.submit, "a", AskRequest(question="hi"), LIMIT)
            inbox.recv(LIMIT)  # it has arrived, and is never answered

            swarm.services.remove(swarm.hub.name).join()

            assert asked.result(LIMIT).error == "the bus has stopped"

    def test_a_request_after_the_stop_is_refused(self, swarm):
        swarm.services.remove(swarm.hub.name).join()

        with pytest.raises(ChanClosedError):
            swarm.hub.client(HUB).submit("a", AskRequest(question="hi"), LIMIT)


def _got(messages: queue.Queue[Message], count: int = 1) -> Callable[[float], bool]:
    """An ``arrived`` for ``send_until``: ``count`` messages are there."""

    def arrived(wait: float) -> bool:
        with messages.not_empty:
            return messages.not_empty.wait_for(lambda: len(messages.queue) >= count, wait)

    return arrived


class TestPublish:
    """Broadcasts and topics."""

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_a_heartbeat_reaches_the_agent_and_is_answered_while_it_is_busy(self, swarm, home):
        """Nothing reads the agent's Chan: its bus answers for it, with no stats."""
        _, inbox = swarm.join(swarm.hub if home == "hub" else swarm.programs[0], "a")
        answers: queue.Queue[Message] = queue.Queue()
        swarm.hub.subscribe(HEARTBEAT, answers.put)

        send_until(lambda: swarm.hub.broadcast(HeartbeatRequest(round_id="r")), _got(answers))

        answer = answers.queue[0]
        assert isinstance(answer, HeartbeatResponse)
        assert (answer.agent_id, answer.round_id, answer.stats) == ("a", "r", None)
        assert inbox.recv(LIMIT).round_id == "r"

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_an_agent_publishes_to_the_hub(self, swarm, home):
        bus = swarm.hub if home == "hub" else swarm.programs[0]
        got: queue.Queue[Message] = queue.Queue()
        swarm.hub.subscribe("status", got.put)
        message = HeartbeatResponse(id="1", agent_id="a", stats=AgentStats(ticks=5))

        send_until(lambda: bus.client("a").publish("status", message), _got(got))

        assert got.queue[0] == message

    def test_the_hub_publishes_a_topic_to_the_other_programs(self, swarm):
        got: list[queue.Queue[Message]] = [queue.Queue(), queue.Queue()]
        for program, messages in zip(swarm.programs, got, strict=True):
            program.subscribe("news", messages.put)

        for messages in got:
            send_until(
                lambda: swarm.hub.publish("news", FeedbackRequest(message="hi")), _got(messages)
            )

    def test_a_handler_that_raises_does_not_end_the_bus(self, swarm):
        def broken(_: Message) -> None:
            raise ValueError("broken handler")

        swarm.hub.subscribe("status", broken)
        swarm.hub.client("a").publish("status", FeedbackRequest(message="hi"))

        swarm.join(swarm.hub, "a")  # still answered


class TestManyThreads:
    """Threads asking at once each get their own reply."""

    THREADS, ASKS = 16, 4000

    def _ask(self, client: Client, to: str) -> None:
        """Ask ASKS times from THREADS threads."""

        def ask(i: int) -> str:
            response = client.submit(to, AskRequest(question=f"q{i}"), LIMIT)
            assert isinstance(response, AskResponse)
            return response.response

        with ThreadPoolExecutor(self.THREADS) as pool:
            assert list(pool.map(ask, range(self.ASKS))) == [f"q{i}" for i in range(self.ASKS)]

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_from_the_hub_to_an_agent(self, swarm, serve, home):
        serve(swarm.join(swarm.hub if home == "hub" else swarm.programs[0], "echo")[1], _echo)

        self._ask(swarm.hub.client(HUB), "echo")

    def test_from_an_agent_of_another_program(self, swarm, serve):
        serve(swarm.join(swarm.hub, "echo")[1], _echo)
        client, _ = swarm.join(swarm.programs[0], "asker")

        self._ask(client, "echo")


class TestFailedBind:
    """A hub's bus whose bind fails leaves no port bound."""

    def test_ports_bound_before_the_failure_are_released(self, test_logger):
        """Router and pub bind, sub finds its port taken: all three are free afterwards."""
        # Hold all 3 ports to minimize the race window.
        holders = [socket.socket(socket.AF_INET, socket.SOCK_STREAM) for _ in range(3)]
        for s in holders:
            s.bind(("", 0))
        ports = [s.getsockname()[1] for s in holders]

        # Release ports 0/1 just before bind(); keep port 2 so SUB fails.
        holders[0].close()
        holders[1].close()
        try:
            with pytest.raises(zmq.ZMQError) as raised:
                ZMQCoordinatorBus(test_logger, coordinator_config(ports)).bind()
            assert raised.value.errno == errno.EADDRINUSE
        finally:
            holders[2].close()

        # Verify all 3 ports are free: the bus released the ones it bound.
        for port in ports:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.bind(("", port))
            finally:
                s.close()


class TestStartOnFreePorts:
    """Starting retries with fresh ports while a port is in use."""

    def test_a_port_in_use_is_retried_with_fresh_ports(self):
        calls: list[list[int]] = []

        def start(ports: list[int]) -> str:
            calls.append(ports)
            if len(calls) == 1:
                raise zmq.ZMQError(errno.EADDRINUSE)
            return "started"

        assert start_on_free_ports(start) == "started"
        assert len(calls) == 2

    def test_another_error_is_not_retried(self):
        calls: list[list[int]] = []

        def start(ports: list[int]) -> str:
            calls.append(ports)
            raise zmq.ZMQError(errno.EACCES)

        with pytest.raises(zmq.ZMQError) as raised:
            start_on_free_ports(start)
        assert raised.value.errno == errno.EACCES
        assert len(calls) == 1

    def test_the_last_attempt_raises(self):
        calls: list[list[int]] = []

        def start(ports: list[int]) -> str:
            calls.append(ports)
            raise zmq.ZMQError(errno.EADDRINUSE)

        with pytest.raises(zmq.ZMQError):
            start_on_free_ports(start, attempts=3)
        assert len(calls) == 3

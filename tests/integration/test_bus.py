# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The bus on a real runtime, its programs connected over real ZMQ sockets on localhost."""

import contextlib
import errno
import math
import multiprocessing
import os
import queue
import signal
import socket
import stat
import threading
from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partialmethod
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import zmq
import zmq.asyncio
from appinfra.rate_limit import Backoff
from appinfra.runtime import (
    ChanClosedError,
    Runtime,
    StoppedError,
    StopSignal,
    TaskState,
)
from appinfra.service import NotReadyError, Services

from llm_gent.bus.client import HUB, Client, Join
from llm_gent.bus.protocol import (
    MESSAGE_REGISTRY,
    VERSION,
    AgentStats,
    AskProgress,
    AskRequest,
    AskResponse,
    Envelope,
    FeedbackRequest,
    HeartbeatRequest,
    HeartbeatResponse,
    Message,
    RegisterRequest,
    RegisterResponse,
    Request,
    RequestAbandoned,
    RequestReceived,
    Response,
    ShutdownNotice,
    UnregisterRequest,
    UnregisterResponse,
)
from llm_gent.bus.transport import (
    HEARTBEAT,
    CoordinatorBusConfig,
    WorkerBusConfig,
    ZMQCoordinatorBus,
    ZMQWorkerBus,
)
from llm_gent.core.agent import Answer
from llm_gent.mailbox import Config as MailboxConfig
from llm_gent.mailbox.letter import Asked
from llm_gent.runtime import AgentRunner
from tests.helpers import make_test_logger
from tests.integration._agents import LIMIT, BusAgent, HandMailbox
from tests.integration._ports import bind_on_a_free_port
from tests.integration._zmq import holds, send_until


pytestmark = pytest.mark.integration

_Reply = Callable[[Request], Iterable[Response]]
"""What an agent answers a request with, chunk by chunk."""


def _register(request: Request, _: bytes | None) -> Response:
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

    agents: list[BusAgent] = field(default_factory=list)

    def join(
        self,
        bus: ZMQCoordinatorBus | ZMQWorkerBus,
        name: str,
        mailbox: MailboxConfig = MailboxConfig(),
    ) -> BusAgent:
        """Register agent ``name`` on ``bus``, where it stays until the test ends or it leaves."""
        agent = BusAgent(bus, name, mailbox).join()
        self.agents.append(agent)
        return agent


def _bound_bus(lg: Any, port: int) -> ZMQCoordinatorBus:
    """The bus of a hub that takes every registration, bound to ``port``."""
    bus = ZMQCoordinatorBus(lg, CoordinatorBusConfig(router_port=port))
    bus.on_request(_register)
    bus.bind()
    return bus


def _port(hub: ZMQCoordinatorBus) -> int:
    """The port other programs reach ``hub`` at."""
    return hub._config.router_port


def _started_services(runtime: Runtime) -> Services:
    return Services.start(runtime)


@pytest.fixture
def swarm(test_logger) -> Generator[_Swarm, None, None]:
    hub = bind_on_a_free_port(lambda port: _bound_bus(test_logger, port))
    config = WorkerBusConfig(router_port=_port(hub))
    programs = [ZMQWorkerBus(test_logger, config) for _ in range(2)]
    with Runtime(test_logger) as hubs, Runtime(test_logger) as first, Runtime(test_logger) as last:
        services = _started_services(hubs)
        services.spawn(hub).wait_ready()
        others = [_started_services(first), _started_services(last)]
        for other, bus in zip(others, programs, strict=True):
            other.spawn(bus).wait_ready()
        yield _Swarm(services, hub, programs, others)


@pytest.fixture
def serve() -> Generator[Callable[..., None], None, None]:
    """Answers what comes to an agent's mailbox, on a thread each, until the test ends."""
    served: list[tuple[HandMailbox, threading.Thread]] = []

    def start(agent: BusAgent, reply: _Reply) -> None:
        def run() -> None:
            for asked, request in agent.mailbox:
                _answer(agent, asked, reply(request))

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        served.append((agent.mailbox, thread))

    yield start
    for mailbox, thread in served:
        mailbox.close()
        thread.join(LIMIT)


def _answer(agent: BusAgent, asked: Asked, chunks: Iterable[Response]) -> None:
    """Answer the request ``asked`` with ``chunks``."""
    *steps, last = chunks
    for step in steps:
        agent.mailbox.step(asked, step)
    agent.mailbox.answer(asked, last)


def _echo(request: Request) -> Iterator[Response]:
    """The answer to an ask: its question, after two steps if streamed."""
    assert isinstance(request, AskRequest)
    if request.stream:
        for step in ("one", "two"):
            yield AskProgress(id=request.id, name=step)
    yield AskResponse(id=request.id, response=request.question)


def _idle(bus: ZMQCoordinatorBus | ZMQWorkerBus) -> bool:
    """True if ``bus`` keeps nothing of any request; those to the hub are its agents' Joins."""
    return not bus._replies and set(bus._asked) <= {HUB}


def _wait_left(bus: ZMQCoordinatorBus | ZMQWorkerBus, agent: BusAgent) -> None:
    """Wait until ``bus`` is done with ``agent``: leave() does not, once another has its place."""

    def done() -> bool:
        joins = [a.call for a in list(bus._asked.get(HUB, ())) if isinstance(a.call, Join)]
        return all(join.notices is not agent.notices for join in joins)

    send_until(lambda: None, holds(done))


def _killed(bus: ZMQCoordinatorBus | ZMQWorkerBus) -> None:
    """Have ``bus`` end as in a program that is killed: its agents do not unregister."""
    bus._unregister = AsyncMock()  # type: ignore[method-assign]


class _Stranger:
    """A program without a bus: the test writes and reads what goes between it and the hub's."""

    def __init__(self, socket: zmq.Socket) -> None:
        self._socket = socket

    def send(
        self,
        message: Message,
        to: str | None,
        source: str = "stranger",
        version: int = VERSION,
    ) -> None:
        """Send ``message`` of ``source`` to agent ``to`` by way of the hub, or to the hub."""
        envelope = message.to_envelope()
        envelope.source, envelope.target, envelope.version = source, to, version
        self._socket.send_multipart([b"", envelope.to_bytes()])

    def recv(self) -> Message:
        """The next message from the hub."""
        assert self._socket.poll(LIMIT * 1000), "nothing came"
        return Envelope.from_bytes(self._socket.recv_multipart()[-1]).unwrap(MESSAGE_REGISTRY)


@contextlib.contextmanager
def _connected_stranger(swarm: _Swarm, identity: bytes) -> Iterator[_Stranger]:
    """A stranger with the ZMQ identity ``identity``, which connects to the swarm's hub once."""
    with zmq.Context() as context, context.socket(zmq.DEALER) as socket:
        socket.linger = 0
        socket.reconnect_ivl = -1
        socket.rcvhwm = 1  # what the test does not read soon stays with the hub
        socket.identity = identity
        socket.connect(f"tcp://localhost:{_port(swarm.hub)}")
        yield _Stranger(socket)


@pytest.fixture
def stranger(swarm) -> Generator[_Stranger, None, None]:
    with _connected_stranger(swarm, b"stranger") as stranger:
        yield stranger


@pytest.fixture
def contexts(monkeypatch) -> list[zmq.asyncio.Context]:
    """The ZMQ contexts that are opened during the test."""
    opened: list[zmq.asyncio.Context] = []
    context = zmq.asyncio.Context

    def open_one() -> zmq.asyncio.Context:
        opened.append(context())
        return opened[-1]

    monkeypatch.setattr(zmq.asyncio, "Context", open_one)
    return opened


def _each_tcp_socket() -> Iterator[socket.socket]:
    """Each TCP socket of this process, as a duplicate that is closed after its turn."""
    for fd in os.listdir("/dev/fd"):
        try:
            duplicate = os.dup(int(fd))
        except OSError:  # closed since
            continue
        if not stat.S_ISSOCK(os.fstat(duplicate).st_mode):
            os.close(duplicate)
            continue
        with socket.socket(fileno=duplicate) as sock:
            if sock.family in (socket.AF_INET, socket.AF_INET6) and sock.type == socket.SOCK_STREAM:
                yield sock


def _ends(sock: socket.socket) -> tuple[Any, Any]:
    """The address of a TCP socket, and that of its peer: None for one that listens."""
    try:
        return sock.getsockname(), sock.getpeername()
    except OSError:
        return sock.getsockname(), None


def _tcp_sockets() -> set[tuple[Any, Any]]:
    """The two ends of each TCP socket of this process."""
    return {_ends(sock) for sock in _each_tcp_socket()}


def _connections(hub: ZMQCoordinatorBus) -> set[tuple[Any, Any]]:
    """The connections other programs have to ``hub``, which is in this process."""
    return {(here, there) for here, there in _tcp_sockets() if there and here[1] == _port(hub)}


class _Vote(Request):
    """A request the bus has no type for."""

    message_type: ClassVar[str] = "vote"


class _Voted(Response):
    """A response the bus has no type for."""

    message_type: ClassVar[str] = "voted"


class TestRequests:
    """Requests between the hub and agents of its process, or of another program."""

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_an_agent_registers_as_it_joins_and_unregisters_as_it_leaves(self, swarm, home):
        got: list[Request] = []

        def handler(request: Request, peer: bytes | None) -> Response:
            got.append(request)
            return _register(request, peer)

        swarm.hub.on_request(handler)
        agent = swarm.join(swarm.hub if home == "hub" else swarm.programs[0], "a")
        assert [type(r) for r in got] == [RegisterRequest]

        agent.leave()

        assert [type(r) for r in got] == [RegisterRequest, UnregisterRequest]
        assert {r.agent_id for r in got} == {"a"}

    def test_a_failed_response_arrives_as_one(self, swarm):
        client = swarm.programs[0].client("a")

        response = client.submit(HUB, FeedbackRequest(message="?"), LIMIT)

        assert (response.success, response.error) == (False, "unknown")

    def test_a_hub_handler_that_raises_fails_the_request(self, swarm):
        def broken(request: Request, _: bytes | None) -> Response:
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
        serve(swarm.join(bus, "echo"), _echo)
        client = askers[asker].client("asker")
        ask = AskRequest(question="hi", stream=True)

        *steps, last = client.stream("echo", ask, LIMIT)

        assert [s.name for s in steps] == ["one", "two"]
        assert last.response == "hi"

    @pytest.mark.parametrize("where", ["hub", "program"])
    def test_asking_an_agent_nobody_knows_fails_at_once(self, swarm, where):
        bus = swarm.hub if where == "hub" else swarm.programs[0]

        response = bus.client("asker").submit("nobody", AskRequest(question="hi"), LIMIT)

        assert response.error == "agent nobody is not on the bus"

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_an_agent_that_has_left_is_not_asked(self, swarm, home):
        agent = swarm.join(swarm.hub if home == "hub" else swarm.programs[0], "a")
        agent.leave()

        response = swarm.hub.client(HUB).submit("a", AskRequest(question="hi"), LIMIT)

        assert response.error == "agent a is not on the bus"
        assert response.not_asked
        with pytest.raises(TimeoutError):
            agent.mailbox.recv(0)

    def test_an_agent_that_has_closed_its_mailbox_has_stopped(self, swarm):
        swarm.join(swarm.hub, "a").mailbox.close()

        response = swarm.hub.client(HUB).submit("a", AskRequest(question="hi"), LIMIT)

        assert response.error == "agent a has stopped"

    def test_an_agent_whose_program_has_gone_is_not_on_the_bus(self, swarm):
        """Its program ended without unregistering it: asking it fails, and does not wait."""
        swarm.join(swarm.programs[0], "a")
        _killed(swarm.programs[0])
        swarm.programs_services[0].remove(swarm.programs[0].name).join()
        client = swarm.hub.client(HUB)

        def refused() -> bool:
            with contextlib.suppress(TimeoutError):  # the hub's socket has not noticed yet
                response = client.submit("a", AskRequest(question="hi"), 0.05)
                return response.error == "agent a is not on the bus" and response.not_asked
            return False

        send_until(lambda: None, holds(refused))
        send_until(lambda: None, holds(lambda: _idle(swarm.hub)))

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_a_caller_that_gives_up_leaves_nothing_behind(self, swarm, serve, home):
        """Its request is forgotten, as is the next one, which is answered."""
        agent = swarm.join(swarm.hub if home == "hub" else swarm.programs[0], "a")
        client = swarm.hub.client(HUB)
        with pytest.raises(TimeoutError):
            client.submit("a", AskRequest(question="unread"), 0.01)

        serve(agent, _echo)

        assert client.submit("a", AskRequest(question="hi"), LIMIT).response == "hi"
        send_until(lambda: None, holds(lambda: _idle(swarm.hub)))

    @pytest.mark.parametrize("asker", ["hub", "same program", "other program"])
    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_an_agent_knows_when_its_caller_has_given_up(self, swarm, serve, home, asker):
        """The next caller is answered."""
        bus = swarm.hub if home == "hub" else swarm.programs[0]
        askers = {"hub": swarm.hub, "same program": bus, "other program": swarm.programs[1]}
        agent, client = swarm.join(bus, "a"), askers[asker].client("asker")
        chunks = client.stream("a", AskRequest(question="given up", stream=True), LIMIT)
        with ThreadPoolExecutor(1) as pool:
            step = pool.submit(next, chunks)
            asked, request = agent.mailbox.recv(LIMIT)
            agent.mailbox.step(asked, AskProgress(id=request.id, name="one"))
            step.result(LIMIT)

        chunks.close()

        assert agent.mailbox.has_left(asked)
        serve(agent, _echo)
        assert client.submit("a", AskRequest(question="hi"), LIMIT).response == "hi"

    @pytest.mark.parametrize("asker", ["hub", "same program", "other program"])
    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_a_busy_agent_is_asked_again_until_it_has_room(
        self, swarm, serve, home, asker, monkeypatch
    ):
        """Of two requests one waits in its mailbox, whose config says when the other comes again."""
        refused, limits = threading.Event(), set()

        def next_delay(backoff: Backoff) -> float:
            limits.add((backoff.base, backoff.max_delay))
            refused.set()
            return 0.01

        monkeypatch.setattr(Backoff, "next_delay", next_delay)
        bus = swarm.hub if home == "hub" else swarm.programs[0]
        askers = {"hub": swarm.hub, "same program": bus, "other program": swarm.programs[1]}
        agent = swarm.join(bus, "a", MailboxConfig(capacity=1, backoff_base=0.2, backoff_max=3.0))
        client = askers[asker].client("asker")
        with ThreadPoolExecutor(2) as pool:
            asks = [AskRequest(question=q) for q in ("one", "two")]
            both = [pool.submit(client.submit, "a", ask, LIMIT) for ask in asks]
            assert refused.wait(LIMIT)
            assert not any(asked.done() for asked in both)

            serve(agent, _echo)

            assert [asked.result(LIMIT).response for asked in both] == ["one", "two"]
        assert limits == {(0.2, 3.0)}

    def test_an_agent_says_at_once_that_it_has_a_request(self, swarm, stranger):
        """Every one of them, though it has answered none; then it answers them in order."""
        agent = swarm.join(swarm.hub, "a")

        for question in ("one", "two", "three"):
            stranger.send(AskRequest(id=question, question=question), "a")

        assert [stranger.recv() for _ in range(3)] == [
            RequestReceived(id=question) for question in ("one", "two", "three")
        ]
        for _ in range(3):
            letter, request = agent.mailbox.recv(LIMIT)
            _answer(agent, letter, _echo(request))
        answers = [stranger.recv() for _ in range(3)]
        assert [a.response for a in answers] == ["one", "two", "three"]

    def test_an_agent_elsewhere_drops_a_request_the_hub_does_not_know(self, stranger):
        """The hub that sent it was another run, say: its program is told as it mentions it."""
        stranger.send(RequestReceived(id="of the last hub"), None, source="a")

        assert stranger.recv() == RequestAbandoned(id="of the last hub")

    def test_one_request_sent_to_two_agents_gets_each_ones_answer(self, swarm):
        """The callers share the request, and so its id: each gets the answer to its own call."""
        agents = [swarm.join(p, name) for p, name in zip(swarm.programs, ("a", "b"), strict=True)]
        client, ask = swarm.hub.client(HUB), AskRequest(question="hi")
        with ThreadPoolExecutor(2) as pool:
            asked = [pool.submit(client.submit, name, ask, LIMIT) for name in ("a", "b")]
            got = [(agent, *agent.mailbox.recv(LIMIT)) for agent in agents]

            for agent, letter, request in reversed(got):
                text = f"from {agent.client.name}"
                agent.mailbox.answer(letter, AskResponse(id=request.id, response=text))

            answers = [a.result(LIMIT) for a in asked]
        assert [a.response for a in answers] == ["from a", "from b"]
        assert {a.id for a in answers} == {ask.id}

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_a_request_the_other_program_cannot_read_fails(self, swarm, serve, home):
        """Its type is not one of the bus's own; the caller does not wait for its limit."""
        here, there = swarm.programs[0], swarm.hub
        if home == "program":
            here, there = there, here
        serve(swarm.join(there, "a"), _echo)

        response = here.client("asker").submit("a", _Vote(), LIMIT)

        assert (response.success, response.error) == (False, "unknown message type: vote")

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_a_reply_the_other_program_cannot_read_fails_the_request(self, swarm, serve, home):
        here, there = swarm.programs[0], swarm.hub
        if home == "program":
            here, there = there, here
        serve(swarm.join(there, "a"), lambda request: [_Voted(id=request.id)])

        response = here.client("asker").submit("a", AskRequest(question="hi"), LIMIT)

        assert (response.success, response.error) == (False, "unknown message type: voted")

    @pytest.mark.parametrize("to", [HUB, None])
    def test_a_program_of_another_version_is_refused(self, stranger, to):
        """One of version 1 may not name the hub as its request's target."""
        stranger.send(RegisterRequest(id="1", agent_id="a"), to, version=1)

        response = stranger.recv()

        assert (response.id, response.success) == ("1", False)
        assert response.error == f"sent with version 1 of the bus's protocol, not {VERSION}"

    @pytest.mark.parametrize("asker", ["hub", "same program", "other program"])
    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_a_request_the_agent_leaves_unanswered_fails(self, swarm, home, asker):
        """Its caller does not wait for its limit once the agent has left."""
        bus = swarm.hub if home == "hub" else swarm.programs[0]
        askers = {"hub": swarm.hub, "same program": bus, "other program": swarm.programs[1]}
        agent = swarm.join(bus, "a")
        client = askers[asker].client("asker")
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(client.submit, "a", AskRequest(question="hi"), LIMIT)
            agent.mailbox.recv(LIMIT)

            agent.leave()

            assert asked.result(LIMIT).error == "agent a has left the bus"


class TestNames:
    """A name is of the agent that registered it, until it leaves or its program has gone."""

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_a_name_in_use_is_refused_to_another_program(self, swarm, serve, home):
        serve(swarm.join(swarm.hub if home == "hub" else swarm.programs[0], "a"), _echo)

        with pytest.raises(RuntimeError, match="registration refused: agent name a is taken"):
            swarm.join(swarm.programs[1], "a")

        ask = AskRequest(question="hi")
        assert swarm.hub.client(HUB).submit("a", ask, LIMIT).response == "hi"

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_an_agent_is_told_that_its_next_run_has_its_place(self, swarm, home):
        """Its notices end, as nobody can ask it any more."""
        bus = swarm.hub if home == "hub" else swarm.programs[0]
        displaced = swarm.join(bus, "a")

        swarm.join(bus, "a")

        with pytest.raises(ChanClosedError):
            displaced.notices.recv(LIMIT)

    def test_an_agent_on_the_hubs_bus_is_told_that_it_was_forgotten(self, swarm):
        forgotten = swarm.join(swarm.hub, "a")

        swarm.hub.forget(swarm.hub.holder("a"))

        with pytest.raises(ChanClosedError):
            forgotten.notices.recv(LIMIT)

    def test_another_program_cannot_take_an_agent_off_the_bus(self, swarm, stranger, serve):
        """A shutdown notice for one agent counts only if it is the hub's."""
        serve(swarm.join(swarm.hub, "a"), _echo)

        stranger.send(ShutdownNotice(), "a")

        stranger.send(RegisterRequest(agent_id="b"), None)
        assert stranger.recv().success  # the hub has taken the notice before
        answer = swarm.hub.client(HUB).submit("a", AskRequest(question="hi"), LIMIT)
        assert (answer.error, answer.success) == (None, True)

    @pytest.mark.parametrize("following", ["hub", "other program", "not on the bus"])
    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_an_agent_the_hub_forgot_does_not_unregister_the_next(
        self, swarm, serve, home, following
    ):
        """Wherever the next of its name is; once it has left, its own program finds that one."""
        unregistered: list[Request] = []

        def handler(request: Request, peer: bytes | None) -> Response:
            if isinstance(request, UnregisterRequest):
                unregistered.append(request)
            return _register(request, peer)

        swarm.hub.on_request(handler)
        own = swarm.hub if home == "hub" else swarm.programs[0]
        forgotten, ask = swarm.join(own, "a"), AskRequest(question="hi")
        swarm.hub.forget(swarm.hub.holder("a"))
        assert not swarm.hub.client(HUB).submit("a", ask, LIMIT).success  # it is forgotten
        buses = {"hub": swarm.hub, "other program": swarm.programs[1]}
        if following in buses:
            serve(swarm.join(buses[following], "a"), _echo)

        forgotten.leave()

        _wait_left(own, forgotten)
        assert unregistered == []
        for bus in (swarm.hub, own) if following in buses else ():
            assert bus.client("asker").submit("a", ask, LIMIT).response == "hi"

    @pytest.mark.parametrize("where", ["hub", "program"])
    def test_the_hubs_name_is_refused(self, swarm, where):
        """Its bus still reaches the hub: another agent registers."""
        bus = swarm.hub if where == "hub" else swarm.programs[0]

        with pytest.raises(RuntimeError, match="agent name hub is taken"):
            swarm.join(bus, HUB)

        swarm.join(bus, "a")

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_an_agents_next_run_takes_its_name(self, swarm, serve, home):
        """The run before was killed: what waits for it fails, and it unregisters nothing late."""
        bus = swarm.hub if home == "hub" else swarm.programs[0]
        killed = swarm.join(bus, "a")
        client = swarm.hub.client(HUB)
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(client.submit, "a", AskRequest(question="hi"), LIMIT)
            killed.mailbox.recv(LIMIT)

            serve(swarm.join(bus, "a"), _echo)

            assert asked.result(LIMIT).error == "agent a has registered anew"
        killed.leave()
        _wait_left(bus, killed)
        assert client.submit("a", AskRequest(question="hi"), LIMIT).response == "hi"

    @pytest.mark.parametrize("known", [True, False])
    def test_an_agents_old_run_does_not_unregister_one_that_registers(self, swarm, serve, known):
        """Before the hub has answered: it could not tell the two, both of one program, apart."""
        bus, old = swarm.programs[0], BusAgent(swarm.programs[0], "a")
        answer, given_up = threading.Event(), StopSignal()

        def answer_late(request: Request, peer: bytes | None) -> Response:
            answer.wait(LIMIT)
            return _register(request, peer)

        def join_in_vain() -> None:
            request = RegisterRequest(agent_id="a")
            join = Join("a", HUB, request, old.mailbox.client(), old.notices)
            with pytest.raises(StoppedError):
                next(old.client._bus.stream(join, LIMIT, stop=given_up))

        def wait_joining(runs: int) -> None:
            send_until(lambda: None, holds(lambda: bus._joining["a"] == runs))

        if known:
            old.join()
        swarm.hub.on_request(answer_late)
        with ThreadPoolExecutor(2) as pool:
            if not known:
                in_vain = pool.submit(join_in_vain)
                wait_joining(1)
            joined = pool.submit(swarm.join, bus, "a")
            wait_joining(1 if known else 2)
            if known:
                old.leave()
            else:
                given_up.set()
                in_vain.result(LIMIT)
            with pytest.raises(ChanClosedError):  # the bus is done with it
                old.notices.recv(LIMIT)
            answer.set()
            serve(joined.result(LIMIT), _echo)

        response = swarm.hub.client(HUB).submit("a", AskRequest(question="hi"), LIMIT)
        assert (response.success, response.error) == (True, None)

    @pytest.mark.parametrize("refused", [True, False])
    def test_a_join_that_fails_leaves_the_name_to_its_holder(self, swarm, serve, refused):
        """Both of one program: the hub still finds the holder, and hears of it once it leaves."""
        bus, holder, failed = swarm.programs[0], swarm.join(swarm.programs[0], "a"), []
        serve(holder, _echo)
        joining, answer = threading.Event(), threading.Event()
        unregistered: list[str] = []

        def handler(request: Request, peer: bytes | None) -> Response:
            if isinstance(request, UnregisterRequest):
                unregistered.append(request.agent_id)
                return _register(request, peer)
            joining.set()
            if refused or not answer.wait(LIMIT):
                raise ValueError("not now")
            return _register(request, peer)

        def join() -> None:
            failed.append(BusAgent(bus, "a"))
            with pytest.raises(RuntimeError if refused else TimeoutError):
                failed[-1].join(LIMIT if refused else 0.01)

        swarm.hub.on_request(handler)
        send_until(join, joining.wait)  # the bus drops a join given up before it was taken
        answer.set()
        for agent in failed:
            with pytest.raises(ChanClosedError):  # the bus is done with it
                agent.notices.recv(LIMIT)

        assert unregistered == []
        ask = AskRequest(question="hi")
        assert swarm.hub.client(HUB).submit("a", ask, LIMIT).response == "hi"
        holder.leave()
        assert unregistered == ["a"]

    def test_a_name_is_free_once_its_program_has_gone(self, swarm, serve):
        """The program ended without unregistering its agent, which starts again in another."""
        swarm.join(swarm.programs[0], "a")
        _killed(swarm.programs[0])
        swarm.programs_services[0].remove(swarm.programs[0].name).join()

        joined: list[BusAgent] = []

        def register() -> None:
            with contextlib.suppress(RuntimeError):  # the hub's socket has not noticed yet
                joined.append(swarm.join(swarm.programs[1], "a"))

        send_until(register, lambda _: bool(joined))

        serve(joined[0], _echo)
        ask = AskRequest(question="hi")
        assert swarm.hub.client(HUB).submit("a", ask, LIMIT).response == "hi"

    def test_an_agent_that_registers_after_a_forget_stays(self, swarm, serve):
        """The bus takes a forget() late: the name was free, or another run's, when it was called."""

        def forget_first(request: Request, peer: bytes | None) -> Response:
            if isinstance(request, RegisterRequest):
                holder = swarm.hub.holder(request.agent_id)
                swarm.hub.forget(holder)  # taken once this registration is through
            return _register(request, peer)

        swarm.hub.on_request(forget_first)
        swarm.join(swarm.programs[0], "a")
        serve(swarm.join(swarm.programs[0], "a"), _echo)

        response = swarm.hub.client(HUB).submit("a", AskRequest(question="hi"), LIMIT)
        assert (response.success, response.error) == (True, None)

    def test_an_agent_leaves_its_own_bus_without_the_hubs_answer(self, swarm):
        """The hub is down: what waits for the agent in its program still fails at once."""
        agent = swarm.join(swarm.programs[0], "a")
        client = swarm.programs[0].client("asker")
        swarm.services.remove(swarm.hub.name).join()
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(client.submit, "a", AskRequest(question="hi"), LIMIT)
            agent.mailbox.recv(LIMIT)

            agent.leave(timeout=0.01)

            assert asked.result(LIMIT).error == "agent a has left the bus"

    def test_a_leave_the_hub_does_not_confirm_is_logged(self, swarm, monkeypatch):
        """It is down, or the message was lost with the connection: it may still list the agent."""
        bus, lg = swarm.programs[0], MagicMock()
        agent = swarm.join(bus, "a")
        monkeypatch.setattr(bus, "_lg", lg)
        monkeypatch.setattr(bus, "_lost_after", 0.05)
        swarm.services.remove(swarm.hub.name).join()

        agent.leave(LIMIT)

        [warned] = lg.warning.call_args_list
        assert warned.args == ("hub has not confirmed that an agent left",)
        assert warned.kwargs["extra"]["agent"] == "a"
        assert "no word on it for 0.05 s" in warned.kwargs["extra"]["error"]


class TestStop:
    """What still waits when a bus stops fails, instead of waiting for its limit."""

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_requests_of_another_program_fail(self, swarm, home):
        """Their bus runs on: only the hub's can tell their callers."""
        agent = swarm.join(swarm.hub if home == "hub" else swarm.programs[0], "a")
        client = swarm.programs[1].client("asker")
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(client.submit, "a", AskRequest(question="hi"), LIMIT)
            agent.mailbox.recv(LIMIT)

            swarm.services.remove(swarm.hub.name).join()

            assert asked.result(LIMIT).error == "the bus has stopped"

    def test_requests_waiting_for_an_agent_elsewhere_fail(self, swarm):
        agent = swarm.join(swarm.programs[0], "a")
        client = swarm.hub.client(HUB)
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(client.submit, "a", AskRequest(question="hi"), LIMIT)
            agent.mailbox.recv(LIMIT)  # it has arrived, and is never answered

            swarm.services.remove(swarm.hub.name).join()

            assert asked.result(LIMIT).error == "the bus has stopped"

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_an_agent_still_on_the_bus_hears_of_it(self, swarm, home):
        """Its Chan of notices is closed: nothing can reach the agent any more."""
        bus, services = swarm.hub, swarm.services
        if home == "program":
            bus, services = swarm.programs[0], swarm.programs_services[0]
        agent = swarm.join(bus, "a")

        services.remove(bus.name).join()

        with pytest.raises(ChanClosedError):
            agent.notices.recv(LIMIT)

    def test_a_bus_that_fails_ends_with_an_agent_on_it(self, swarm):
        """Its run is over, and the hub's answer to the agent's unregistering cannot come."""
        bus, services = swarm.programs[0], swarm.programs_services[0]
        agent, task = swarm.join(bus, "a"), services.current(bus.name, timeout=LIMIT)
        ended = StopSignal()
        with ThreadPoolExecutor(1) as pool:
            pool.submit(bus._inbox.client().submit, "no Call", LIMIT, stop=ended)

            with pytest.raises(ChanClosedError):
                agent.notices.recv(LIMIT)
            ended.set()
        assert task.join(LIMIT)
        assert task.state is TaskState.FAILED

    def test_a_request_after_the_stop_is_refused(self, swarm):
        swarm.services.remove(swarm.hub.name).join()

        with pytest.raises(ChanClosedError):
            swarm.hub.client(HUB).submit("a", AskRequest(question="hi"), LIMIT)

    def test_a_program_s_bus_does_not_run_again(self, swarm):
        """Its clients hold the Inbox it has closed: ready, it could not be used."""
        bus, services = swarm.programs[0], swarm.programs_services[0]
        services.remove(bus.name).join()

        with pytest.raises(NotReadyError) as failed:
            services.spawn(bus).wait_ready(LIMIT)

        assert "a bus runs once" in str(failed.value.__cause__)

    def test_the_hub_s_bus_does_not_run_again(self, swarm):
        swarm.services.remove(swarm.hub.name).join()

        with pytest.raises(RuntimeError, match="a bus runs once"):
            swarm.hub.bind()

    def test_the_hub_s_bus_is_not_ready_without_its_port(self, swarm, test_logger):
        bus = ZMQCoordinatorBus(test_logger)

        with pytest.raises(NotReadyError) as failed:
            swarm.programs_services[0].spawn(bus).wait_ready(LIMIT)

        assert "bind()" in str(failed.value.__cause__)

    def test_a_program_s_bus_that_cannot_connect_leaves_nothing_open(
        self, swarm, test_logger, contexts
    ):
        """Its address is none: what waits for the bus fails, and what comes later is refused."""
        bus = ZMQWorkerBus(test_logger, WorkerBusConfig(router_port=-1))
        client, ask = bus.client("asker"), AskRequest(question="hi")
        with ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(client.submit, "a", ask, LIMIT)
            send_until(lambda: None, holds(lambda: client._bus.pending_count == 1))

            with pytest.raises(NotReadyError):
                swarm.services.spawn(bus).wait_ready(LIMIT)
            closed = contexts[0].closed
            contexts[0].destroy(linger=0)  # left open, it would block whoever collects it

            assert waiting.result(LIMIT).error == "the bus has stopped"
        assert closed
        with pytest.raises(ChanClosedError):
            client.submit("a", ask, LIMIT)

    def test_a_program_s_bus_without_a_socket_fails_what_waits_for_it(self, swarm, test_logger):
        bus = ZMQWorkerBus(test_logger, WorkerBusConfig())
        client, full = bus.client("asker"), zmq.ZMQError(errno.EMFILE)
        with ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(client.submit, "a", AskRequest(question="hi"), LIMIT)
            send_until(lambda: None, holds(lambda: client._bus.pending_count == 1))

            no_socket = patch("zmq.asyncio.Context.socket", side_effect=full)
            with no_socket, pytest.raises(NotReadyError) as failed:
                swarm.services.spawn(bus).wait_ready(LIMIT)

            assert waiting.result(LIMIT).error == "the bus has stopped"
        assert "Too many open files" in str(failed.value.__cause__)


class _Blocked:
    """A Handler whose ask lasts until ``release``."""

    def __init__(self) -> None:
        self.asked, self.release = threading.Event(), threading.Event()

    def on_ask(self, *_: Any) -> Answer:
        self.asked.set()
        self.release.wait(LIMIT)
        return Answer("done", "s")

    def on_feedback(self, message: str) -> None:
        pass

    def on_shutdown(self) -> None:
        pass


def _got(messages: queue.Queue[Message], count: int = 1) -> Callable[[float], bool]:
    """An ``arrived`` for ``send_until``: ``count`` messages are there."""

    def arrived(wait: float) -> bool:
        with messages.not_empty:
            return messages.not_empty.wait_for(lambda: len(messages.queue) >= count, wait)

    return arrived


class TestPublish:
    """Broadcasts and topics."""

    @pytest.fixture
    def busy(self, swarm) -> Generator[AgentRunner, None, None]:
        """An agent of another program, in the middle of an ask until the test ends."""
        handler = _Blocked()
        runner = AgentRunner(MagicMock(), handler, "a", swarm.programs[0])
        swarm.programs_services[0].spawn(runner).wait_ready()
        with ThreadPoolExecutor(1) as pool:
            client = swarm.hub.client(HUB)
            asked = pool.submit(client.submit, "a", AskRequest(question="hi"), LIMIT)
            assert handler.asked.wait(LIMIT)
            yield runner
            handler.release.set()
            asked.result(LIMIT)

    def test_a_busy_agent_answers_a_heartbeat_with_its_stats(self, swarm, busy):
        busy._get_stats = lambda: {"ticks": 7, "errors": 1}
        answers: queue.Queue[Message] = queue.Queue()
        swarm.hub.subscribe(HEARTBEAT, answers.put)

        send_until(lambda: swarm.hub.broadcast(HeartbeatRequest(round_id="r")), _got(answers))

        answer = answers.queue[0]
        assert isinstance(answer, HeartbeatResponse)
        assert (answer.agent_id, answer.round_id) == ("a", "r")
        assert answer.stats == AgentStats(ticks=7, errors=1)

    def test_a_busy_agent_is_told_of_the_shutdown(self, swarm, busy):
        """Its service is stopping while the ask still runs, which can end early then."""
        send_until(lambda: swarm.hub.broadcast(ShutdownNotice()), holds(busy.stopping.is_set))

    def test_heartbeats_do_not_queue_with_the_requests(self, swarm):
        """An agent slower than the hub's heartbeat would never get to a request behind them."""
        agent = swarm.join(swarm.programs[0], "a")
        for i in range(3):
            swarm.hub.broadcast(HeartbeatRequest(round_id=str(i)))
        with ThreadPoolExecutor(1) as pool:
            client = swarm.hub.client(HUB)
            asked = pool.submit(client.submit, "a", AskRequest(question="hi"), LIMIT)

            letter, request = agent.mailbox.recv(LIMIT)

            _answer(agent, letter, _echo(request))
            assert asked.result(LIMIT).success
        assert [agent.notices.recv(LIMIT).round_id for _ in range(3)] == ["0", "1", "2"]

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_an_agent_publishes_to_the_hub(self, swarm, home):
        bus = swarm.hub if home == "hub" else swarm.programs[0]
        got: queue.Queue[Message] = queue.Queue()
        swarm.hub.subscribe("status", got.put)
        message = HeartbeatResponse(id="1", agent_id="a", stats=AgentStats(ticks=5))

        send_until(lambda: bus.client("a").publish("status", message), _got(got))

        assert got.queue[0] == message

    def test_the_hub_publishes_a_topic_once_to_each_program_with_an_agent(self, swarm, stranger):
        got: list[queue.Queue[Message]] = [queue.Queue(), queue.Queue()]
        for i, program in enumerate(swarm.programs):
            program.subscribe("news", got[i].put)
            for name in ("a", "b"):
                swarm.join(program, f"{name}{i}")
        for request in (RegisterRequest(agent_id="c"), UnregisterRequest(agent_id="c")):
            stranger.send(request, None)
            assert stranger.recv().success

        for text in ("one", "two"):
            swarm.hub.publish("news", FeedbackRequest(message=text))

        for messages in got:
            assert [messages.get(timeout=LIMIT).message for _ in range(2)] == ["one", "two"]
        stranger.send(RegisterRequest(id="next", agent_id="c"), None)
        assert stranger.recv().id == "next"  # no topic came before it

    def test_a_program_that_has_gone_keeps_no_topic_from_the_others(self, swarm):
        for i, program in enumerate(swarm.programs):
            swarm.join(program, str(i))
        others = _connections(swarm.hub)
        for name in ("a", "b", "c"):  # the order they are published to in is random
            with _connected_stranger(swarm, name.encode()) as gone:
                gone.send(RegisterRequest(agent_id=name), None)
                assert gone.recv().success
        send_until(lambda: None, holds(lambda: _connections(swarm.hub) == others))
        got: queue.Queue[Message] = queue.Queue()
        for program in swarm.programs:
            program.subscribe("news", got.put)

        swarm.hub.publish("news", FeedbackRequest(message="hi"))

        assert [got.get(timeout=LIMIT).message for _ in range(2)] == ["hi", "hi"]

    def test_a_program_gets_topics_again_after_its_connection_was_cut(self, swarm):
        got: queue.Queue[Message] = queue.Queue()
        swarm.programs[0].subscribe("news", got.put)
        swarm.join(swarm.programs[0], "a")
        for sock in _each_tcp_socket():
            _, peer = _ends(sock)
            if peer is not None and peer[1] == _port(swarm.hub):
                sock.shutdown(socket.SHUT_RDWR)

        send_until(lambda: swarm.hub.publish("news", FeedbackRequest(message="hi")), _got(got))

    def test_a_program_that_connects_again_replaces_its_old_connection(self, swarm):
        """Only its own end of that may have closed: to the hub, it is still open."""
        with _connected_stranger(swarm, b"program") as before:
            before.send(RegisterRequest(agent_id="a"), None)
            assert isinstance(before.recv(), RegisterResponse)

            with _connected_stranger(swarm, b"program") as now:
                now.send(RegisterRequest(agent_id="b"), None)
                assert isinstance(now.recv(), RegisterResponse)

                swarm.hub.publish("news", FeedbackRequest(message="hi"))

                assert now.recv().message == "hi"

    def test_what_is_published_while_the_hub_is_away_waits_for_it(self, test_logger):
        got: queue.Queue[Message] = queue.Queue()

        def scenario(port: int) -> None:
            program = ZMQWorkerBus(test_logger, WorkerBusConfig(router_port=port))
            with Runtime(test_logger) as hubs, Runtime(test_logger) as others:
                _started_services(others).spawn(program).wait_ready()
                program.client("a").publish("status", FeedbackRequest(message="hi"))

                hub = _bound_bus(test_logger, port)
                hub.subscribe("status", got.put)
                _started_services(hubs).spawn(hub).wait_ready()

                assert got.get(timeout=LIMIT).message == "hi"

        bind_on_a_free_port(scenario)

    def test_a_handler_that_raises_does_not_end_the_bus(self, swarm):
        def broken(_: Message) -> None:
            raise ValueError("broken handler")

        swarm.hub.subscribe("status", broken)
        swarm.hub.client("a").publish("status", FeedbackRequest(message="hi"))

        swarm.join(swarm.hub, "a")  # still answered


#: Seconds without a word after which the programs of :class:`TestAKilledProgram` take one for gone.
_LOST_AFTER = 0.5


def _program(port: int | None, asks: str | None, news: Any) -> None:
    """Another program, until it is killed: the hub's if there is no ``port`` to reach that at.

    Agent "there" is on its bus. It asks agent ``asks``, or takes a request and never answers it.
    ``news`` gets the hub's port, then that the request was sent, or taken.
    """
    lg = make_test_logger()
    bus: ZMQCoordinatorBus | ZMQWorkerBus
    if port is None:
        bus = bind_on_a_free_port(lambda p: _bound_bus(lg, p))
        port = _port(bus)
    else:
        bus = ZMQWorkerBus(lg, WorkerBusConfig(router_port=port))
    bus._lost_after = _LOST_AFTER
    with Runtime(lg) as runtime:
        _started_services(runtime).spawn(bus).wait_ready()
        agent = BusAgent(bus, "there").join()
        news.put(port)
        if asks is None:
            taken = agent.mailbox.recv(LIMIT)
            news.put("taken")
            agent.mailbox.has_left(taken[0])
        else:
            agent.client.submit(asks, AskRequest(question="hi"), None)
        threading.Event().wait()


class TestAKilledProgram:
    """A program that dies, or falls silent: who has to do with it takes it for gone."""

    @pytest.fixture
    def start(self):
        """Starts :func:`_program` in a process of its own: that, and its news."""
        spawn = multiprocessing.get_context("spawn")
        started = []

        def start(port: int | None, asks: str | None = None) -> tuple[Any, Any]:
            news = spawn.Queue()
            process = spawn.Process(target=_program, args=(port, asks, news), daemon=True)
            started.append(process)
            process.start()
            return process, news

        yield start
        for process in started:
            process.kill()
            process.join(LIMIT)

    @pytest.fixture
    def lost_after(self, monkeypatch) -> None:
        """The programs here take one for gone sooner than by default, as :func:`_program` does."""
        for config in (CoordinatorBusConfig, WorkerBusConfig):
            init = partialmethod(config.__init__, lost_after=_LOST_AFTER)
            monkeypatch.setattr(config, "__init__", init)

    @staticmethod
    def _fails_once_killed(client: Client, process: Any, news: Any) -> None:
        """Ask agent "there", and kill ``process`` once it has the request: the ask fails by then."""
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(client.submit, "there", AskRequest(question="hi"), 2 * LIMIT)
            assert news.get(timeout=LIMIT) == "taken"

            process.kill()

            response = asked.result(LIMIT)
        assert response.error == (
            "agent there did not answer: no word on it for 0.5 s: its program, or the hub, is gone"
        )
        assert response.timed_out

    @pytest.mark.parametrize("asker", ["hub", "other program"])
    def test_an_ask_of_its_agent_fails(self, lost_after, swarm, start, asker):
        process, news = start(_port(swarm.hub))
        news.get(timeout=LIMIT)
        bus = swarm.hub if asker == "hub" else swarm.programs[1]

        self._fails_once_killed(bus.client("asker"), process, news)

    def test_an_ask_over_the_hub_fails_if_it_is_the_hubs(self, lost_after, start, test_logger):
        process, news = start(None)
        config = WorkerBusConfig(router_port=news.get(timeout=LIMIT))
        bus = ZMQWorkerBus(test_logger, config)
        with Runtime(test_logger) as runtime:
            _started_services(runtime).spawn(bus).wait_ready()

            self._fails_once_killed(bus.client("asker"), process, news)

    def test_the_request_of_its_agent_is_dropped(self, lost_after, swarm, start):
        agent = swarm.join(swarm.hub, "a")
        process, _ = start(_port(swarm.hub), asks="a")
        letter, _ = agent.mailbox.recv(LIMIT)

        process.kill()

        assert agent.mailbox.has_left(letter)

    @pytest.fixture
    def others(self, lost_after, swarm) -> set[tuple[Any, Any]]:
        """The connections to the hub before a test starts a program."""
        for i, program in enumerate(swarm.programs):
            swarm.join(program, str(i))
        return _connections(swarm.hub)

    @pytest.mark.parametrize("size", [2, 20_000_000], ids=["small", "large"])
    def test_the_hub_gives_up_its_connection_to_a_silent_one(self, others, swarm, start, size):
        """As after a network failure that nobody was told of, also with half a message sent."""
        process, news = start(_port(swarm.hub))
        news.get(timeout=LIMIT)
        assert len(_connections(swarm.hub) - others) == 1

        os.kill(process.pid, signal.SIGSTOP)
        swarm.hub.publish("news", FeedbackRequest(message="x" * size))

        send_until(lambda: None, holds(lambda: _connections(swarm.hub) == others))

    def test_the_hub_gives_up_its_connection_to_one_that_reads_nothing(self, others, swarm):
        """What it does not read would pile up in the hub's program."""
        with _connected_stranger(swarm, b"stuck") as stuck:
            stuck.send(RegisterRequest(agent_id="there"), None)
            assert stuck.recv().success
            assert len(_connections(swarm.hub) - others) == 1

            send_until(
                lambda: swarm.hub.publish("news", FeedbackRequest(message="hi")),
                holds(lambda: _connections(swarm.hub) == others),
            )

    def test_the_hub_logs_that_it_cannot_tell_it_of_its_agents_stop(
        self, others, swarm, monkeypatch
    ):
        """If it only lost its connection, the agent works on."""
        monkeypatch.setattr(swarm.hub, "_lg", MagicMock())
        with _connected_stranger(swarm, b"gone") as gone:
            gone.send(RegisterRequest(agent_id="there"), None)
            assert gone.recv().success
        send_until(lambda: None, holds(lambda: _connections(swarm.hub) == others))

        swarm.hub.forget(swarm.hub.holder("there"))

        warning = swarm.hub._lg.warning
        send_until(lambda: None, holds(lambda: warning.called))
        warning.assert_called_once_with(
            "agent off the bus, but its program is not connected to be told",
            extra={"agent": "there"},
        )

    def test_a_program_gives_up_its_connection_to_a_silent_hub(
        self, lost_after, start, test_logger
    ):
        """It connects again, which is how it gets through once the hub, or the network, is back."""
        process, news = start(None)
        port = news.get(timeout=LIMIT)
        with Runtime(test_logger) as runtime:
            bus = ZMQWorkerBus(test_logger, WorkerBusConfig(router_port=port))
            _started_services(runtime).spawn(bus).wait_ready()
            agent = BusAgent(bus, "a").join()
            (connection,) = (ends for ends in _tcp_sockets() if ends[1] and ends[1][1] == port)

            os.kill(process.pid, signal.SIGSTOP)

            send_until(lambda: None, holds(lambda: connection not in _tcp_sockets()))
            agent.leave()


@pytest.mark.parametrize(
    ("asker", "home"),
    [("hub", "program"), ("program", "hub"), ("other program", "program")],
    ids=["hub-to-program", "program-to-hub", "over-the-hub"],
)
def test_an_answer_may_take_longer_than_a_lost_program_is_waited_for(
    swarm, asker, home, monkeypatch
):
    """The agent's program says in the asker's time that it is there, whatever its own config."""
    buses = {"hub": swarm.hub, "program": swarm.programs[0], "other program": swarm.programs[1]}
    agent, bus = swarm.join(buses[home], "a"), buses[asker]
    monkeypatch.setattr(bus, "_lost_after", 1.0)  # a word each 0.2 s; the others' is 15 s
    words, replied = [], bus._replied

    def counted(response: Response) -> bool:
        words.append(type(response))
        return replied(response)

    monkeypatch.setattr(bus, "_replied", counted)
    with ThreadPoolExecutor(1) as pool:
        ask = AskRequest(question="hi")
        asked = pool.submit(bus.client("asker").submit, "a", ask, 2 * LIMIT)
        letter, request = agent.mailbox.recv(LIMIT)
        # The seventh comes after 1.2 s
        waited = holds(lambda: words.count(RequestReceived) >= 7 or asked.done())
        send_until(lambda: None, waited, LIMIT)

        _answer(agent, letter, _echo(request))

        assert asked.result(LIMIT) == AskResponse(id=ask.id, response="hi")


class TestACallerNotConnected:
    """What could not be sent to a caller's program for a moment is sent again."""

    @pytest.fixture
    def asker(self, swarm, monkeypatch) -> Client:
        """An agent of another program than the hub's, which takes one for gone after a second."""
        monkeypatch.setattr(swarm.programs[0], "_lost_after", 1.0)
        return swarm.programs[0].client("asker")

    @pytest.fixture
    def cut_off(self, swarm, monkeypatch):
        """Keeps the hub from sending messages of a type while it is told so; those it missed."""
        sent = swarm.hub._sent

        def cut_off(missed: type[Message], away: Callable[[int], bool]) -> queue.Queue[Envelope]:
            misses: queue.Queue[Envelope] = queue.Queue()

            async def _sent(peer: bytes, envelope: Envelope) -> bool:
                if envelope.msg_type == missed.message_type and away(misses.qsize()):
                    misses.put(envelope)
                    return False
                return await sent(peer, envelope)

            monkeypatch.setattr(swarm.hub, "_sent", _sent)
            return misses

        return cut_off

    @pytest.mark.parametrize("missed", [RequestReceived, AskResponse])
    def test_it_gets_its_answer(self, swarm, serve, asker, cut_off, missed):
        misses = cut_off(missed, lambda count: count < 2)
        serve(swarm.join(swarm.hub, "a"), _echo)

        ask = AskRequest(question="hi")
        answer = asker.submit("a", ask, LIMIT)

        assert answer == AskResponse(id=ask.id, response="hi")
        assert misses.qsize() == 2

    def test_it_is_told_that_the_agent_has_left(self, swarm, asker, cut_off):
        misses = cut_off(Response, lambda count: count < 2)
        agent = swarm.join(swarm.hub, "a")
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(asker.submit, "a", AskRequest(question="hi"), LIMIT)
            agent.mailbox.recv(LIMIT)

            agent.leave()

            assert asked.result(LIMIT).error == "agent a has left the bus"
        assert misses.qsize() == 2

    def test_it_is_not_given_up_before_its_time(self, swarm, stranger, cut_off, monkeypatch):
        """A delay that would go past that ends with it, and one more attempt follows."""
        monkeypatch.setattr(swarm.hub, "_lost_after", 0.2)
        monkeypatch.setattr(Backoff, "next_delay", lambda _: math.inf)
        misses = cut_off(AskResponse, lambda count: count < 1)
        agent = swarm.join(swarm.hub, "a")
        stranger.send(AskRequest(id="1", question="hi"), "a")
        letter, request = agent.mailbox.recv(LIMIT)

        _answer(agent, letter, _echo(request))

        replies = iter(stranger.recv, None)
        assert next(r for r in replies if isinstance(r, AskResponse)).response == "hi"
        assert misses.qsize() == 1

    def test_it_is_told_why_its_request_was_not_passed_on(self, swarm, asker, cut_off, monkeypatch):
        misses = cut_off(Response, lambda count: count < 2)
        swarm.join(swarm.hub, "a")
        monkeypatch.setattr(swarm.hub, "_chunks", MagicMock(side_effect=ValueError("oops")))

        failed = asker.submit("a", AskRequest(question="hi"), LIMIT)

        assert failed.error == "request to a failed: oops"
        assert misses.qsize() == 2

    def test_it_gets_the_answer_of_an_agent_that_has_left_since(self, swarm, asker, cut_off):
        """The answer was there first: that the agent leaves does not take it back."""
        left = threading.Event()
        misses = cut_off(AskResponse, lambda _: not left.is_set())
        agent, ask = swarm.join(swarm.hub, "a"), AskRequest(question="hi")
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(asker.submit, "a", ask, LIMIT)
            letter, request = agent.mailbox.recv(LIMIT)
            _answer(agent, letter, _echo(request))
            misses.get(timeout=LIMIT)

            agent.leave()
            left.set()

            assert asked.result(LIMIT) == AskResponse(id=ask.id, response="hi")

    def test_it_gets_its_answer_as_the_hubs_bus_stops(self, swarm, asker, cut_off):
        """The bus makes a last attempt then."""
        misses = cut_off(AskResponse, lambda _: not swarm.hub._ended.is_set())
        agent, ask = swarm.join(swarm.hub, "a"), AskRequest(question="hi")
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(asker.submit, "a", ask, LIMIT)
            letter, request = agent.mailbox.recv(LIMIT)
            _answer(agent, letter, _echo(request))
            misses.get(timeout=LIMIT)

            swarm.services.remove(swarm.hub.name).join()

            assert asked.result(LIMIT) == AskResponse(id=ask.id, response="hi")

    def test_it_is_told_that_the_agent_had_left_as_the_hubs_bus_stops(self, swarm, asker, cut_off):
        misses = cut_off(Response, lambda _: not swarm.hub._ended.is_set())
        agent = swarm.join(swarm.hub, "a")
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(asker.submit, "a", AskRequest(question="hi"), LIMIT)
            agent.mailbox.recv(LIMIT)
            agent.leave()
            misses.get(timeout=LIMIT)

            swarm.services.remove(swarm.hub.name).join()

            assert asked.result(LIMIT).error == "agent a has left the bus"


class TestStalledProgram:
    """A program that reads nothing for a while gets all that was sent to it meanwhile."""

    CHUNKS = 3500
    """More than ZMQ queues by default, 1,000 at each end, and the TCP buffers between them."""

    @staticmethod
    def _stall(bus: Any, publish: Callable[[str, Message], None]) -> threading.Event:
        """Have a handler block ``bus`` until the event is set; ``publish`` reaches its topics."""
        stalled, release = threading.Event(), threading.Event()

        def block(_: Message) -> None:
            stalled.set()
            release.wait(LIMIT)

        bus.subscribe("stall", block)
        send_until(lambda: publish("stall", ShutdownNotice()), stalled.wait)
        return release

    @pytest.mark.parametrize("stalled", ["hub", "program"])
    def test_a_stream_arrives_whole(self, swarm, stalled):
        there, here = swarm.hub, swarm.programs[0]
        if stalled == "program":
            there, here = here, there
        agent, asker = swarm.join(here, "a"), swarm.join(there, "asker")
        ask = AskRequest(question="hi", stream=True)

        def chunks() -> Iterator[Response]:
            for i in range(self.CHUNKS):
                yield AskProgress(id=ask.id, name=str(i), data={"text": "x" * 10_000})
            yield AskResponse(id=ask.id, response="done")

        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(lambda: list(asker.client.stream("a", ask, LIMIT)))
            letter, _ = agent.mailbox.recv(LIMIT)
            publish = here.publish if here is swarm.hub else agent.client.publish
            release = self._stall(there, publish)

            _answer(agent, letter, chunks())
            send_until(lambda: None, holds(lambda: _idle(here)))  # it has sent them all
            release.set()

            *steps, last = asked.result(LIMIT)
        assert [s.name for s in steps] == [str(i) for i in range(self.CHUNKS)]
        assert last.response == "done"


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
        serve(swarm.join(swarm.hub if home == "hub" else swarm.programs[0], "echo"), _echo)

        self._ask(swarm.hub.client(HUB), "echo")

    def test_from_an_agent_of_another_program(self, swarm, serve):
        serve(swarm.join(swarm.hub, "echo"), _echo)

        self._ask(swarm.join(swarm.programs[0], "asker").client, "echo")


class TestNetworkSockets:
    """The programs share one port of the hub's, and their agents need no socket of their own."""

    @pytest.fixture
    def connected(self, swarm) -> _Swarm:
        """The swarm, once its programs are connected."""
        for i, program in enumerate(swarm.programs):
            swarm.join(program, f"first-{i}")
        return swarm

    def test_a_program_takes_one_connection(self, connected, test_logger):
        before, port = _tcp_sockets(), _port(connected.hub)
        with Runtime(test_logger) as runtime:
            bus = ZMQWorkerBus(test_logger, WorkerBusConfig(router_port=port))
            _started_services(runtime).spawn(bus).wait_ready()
            agent = BusAgent(bus, "a").join()

            added = _tcp_sockets() - before
            agent.leave()

        ends = {frozenset(end[1] for end in sock if end is not None) for sock in added}
        assert len(added) == 2, "its end, and the hub's"
        assert len(ends) == 1 and port in ends.pop()

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_a_thousand_agents_take_none(self, connected, serve, home):
        bus = connected.hub if home == "hub" else connected.programs[0]
        before = _tcp_sockets()

        agents = [connected.join(bus, f"agent-{i}") for i in range(1000)]

        assert _tcp_sockets() <= before
        serve(agents[-1], _echo)
        answer = (
            connected.programs[1]
            .client("asker")
            .submit("agent-999", AskRequest(question="hi"), LIMIT)
        )
        assert answer.response == "hi"


def test_a_bus_may_wait_for_a_silent_program_without_a_limit(test_logger, contexts):
    def bind(port: int) -> None:
        config = CoordinatorBusConfig(router_port=port, lost_after=math.inf)
        ZMQCoordinatorBus(test_logger, config).bind()

    bind_on_a_free_port(bind)

    contexts[-1].destroy(linger=0)


@pytest.mark.parametrize("lost_after", [0.004, 0.0005])
def test_a_bus_checks_its_connections_however_small_the_limit_is(test_logger, lost_after):
    """To ZMQ, 0 ms is no limit."""
    bus = ZMQCoordinatorBus(test_logger, CoordinatorBusConfig(lost_after=lost_after))
    options = (zmq.HEARTBEAT_IVL, zmq.HEARTBEAT_TIMEOUT, zmq.TCP_MAXRT)

    sock = bus._new_socket(zmq.ROUTER)

    values = [sock.getsockopt(option) for option in options]
    sock.context.destroy(linger=0)
    assert min(values) > 0, values


class TestFailedBind:
    """A hub's bus whose bind fails leaves nothing open."""

    def test_its_context_is_closed(self, test_logger, contexts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
            holder.bind(("", 0))
            with pytest.raises(zmq.ZMQError) as raised:
                _bound_bus(test_logger, holder.getsockname()[1])

        assert raised.value.errno == errno.EADDRINUSE
        assert [context.closed for context in contexts] == [True]


class TestBindOnAFreePort:
    """Binding is retried with a fresh port while one is in use."""

    def test_a_port_in_use_is_retried_with_a_fresh_one(self):
        calls: list[int] = []

        def bind(port: int) -> str:
            calls.append(port)
            if len(calls) == 1:
                raise zmq.ZMQError(errno.EADDRINUSE)
            return "bound"

        assert bind_on_a_free_port(bind) == "bound"
        assert len(calls) == 2

    def test_another_error_is_not_retried(self):
        calls: list[int] = []

        def bind(port: int) -> str:
            calls.append(port)
            raise zmq.ZMQError(errno.EACCES)

        with pytest.raises(zmq.ZMQError) as raised:
            bind_on_a_free_port(bind)
        assert raised.value.errno == errno.EACCES
        assert len(calls) == 1

    def test_the_last_attempt_raises(self):
        calls: list[int] = []

        def bind(port: int) -> str:
            calls.append(port)
            raise zmq.ZMQError(errno.EADDRINUSE)

        with pytest.raises(zmq.ZMQError):
            bind_on_a_free_port(bind, attempts=3)
        assert len(calls) == 3

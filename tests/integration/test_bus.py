# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The bus on a real runtime, its programs connected over real ZMQ sockets on localhost."""

import contextlib
import errno
import queue
import socket
import threading
from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock

import pytest
import zmq
import zmq.asyncio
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
    ShutdownNotice,
    UnregisterRequest,
    UnregisterResponse,
)
from llm_gent.bus.transport import (
    HEARTBEAT,
    WorkerBusConfig,
    ZMQCoordinatorBus,
    ZMQWorkerBus,
)
from llm_gent.mailbox.letter import Asked
from llm_gent.runtime import AgentRunner, Answer
from tests.integration._agents import LIMIT, BusAgent, HandMailbox
from tests.integration._ports import (
    coordinator_config,
    start_on_free_ports,
    worker_config,
)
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
        self, bus: ZMQCoordinatorBus | ZMQWorkerBus, name: str, capacity: int = 100
    ) -> BusAgent:
        """Register agent ``name`` on ``bus``, where it stays until the test ends or it leaves."""
        agent = BusAgent(bus, name, capacity).join()
        self.agents.append(agent)
        return agent


def _bound_bus(lg: Any, ports: list[int]) -> tuple[ZMQCoordinatorBus, list[int]]:
    bus = ZMQCoordinatorBus(lg, coordinator_config(ports))
    bus.bind()
    return bus, ports


def _started_services(runtime: Runtime) -> Services:
    return Services.start(runtime)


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
                return response.error == "agent a is not on the bus"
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

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_an_agent_with_no_room_for_a_request_is_busy(self, swarm, home):
        """One of two requests fails at once; the other, which waits, is answered."""
        agent = swarm.join(swarm.hub if home == "hub" else swarm.programs[0], "a", capacity=1)
        client, ask = swarm.hub.client(HUB), AskRequest(question="hi")
        with ThreadPoolExecutor(2) as pool:
            both = [pool.submit(client.submit, "a", ask, LIMIT) for _ in range(2)]

            (refused,), (waiting,) = wait(both, LIMIT, return_when=FIRST_COMPLETED)

            asked, request = agent.mailbox.recv(LIMIT)
            agent.mailbox.answer(asked, AskResponse(id=request.id, response="hi"))
            assert waiting.result(LIMIT).response == "hi"
        assert not refused.result().success
        assert (refused.result().error or "").startswith("agent a is busy: ")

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

    def test_the_hub_s_bus_is_not_ready_without_its_ports(self, swarm, test_logger):
        bus = ZMQCoordinatorBus(test_logger)

        with pytest.raises(NotReadyError) as failed:
            swarm.programs_services[0].spawn(bus).wait_ready(LIMIT)

        assert "bind()" in str(failed.value.__cause__)

    def test_a_program_s_bus_that_cannot_connect_leaves_nothing_open(
        self, swarm, test_logger, monkeypatch
    ):
        """Its address is none: what waits for the bus fails, and what comes later is refused."""
        opened: list[zmq.asyncio.Context] = []
        context = zmq.asyncio.Context
        monkeypatch.setattr(zmq.asyncio, "Context", lambda: opened.append(context()) or opened[0])
        bus = ZMQWorkerBus(test_logger, WorkerBusConfig(sub_port=-1))
        client, ask = bus.client("asker"), AskRequest(question="hi")
        with ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(client.submit, "a", ask, LIMIT)
            send_until(lambda: None, holds(lambda: client._bus.pending_count == 1))

            with pytest.raises(NotReadyError):
                swarm.services.spawn(bus).wait_ready(LIMIT)
            closed = opened[0].closed
            opened[0].destroy(linger=0)  # left open, it would block whoever collects it

            assert waiting.result(LIMIT).error == "the bus has stopped"
        assert closed
        with pytest.raises(ChanClosedError):
            client.submit("a", ask, LIMIT)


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
        connected: queue.Queue[Message] = queue.Queue()
        swarm.programs[0].subscribe("news", connected.put)
        send_until(
            lambda: swarm.hub.publish("news", FeedbackRequest(message="hi")), _got(connected)
        )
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
        agent = swarm.join(here, "a")
        ask = AskRequest(question="hi", stream=True)

        def chunks() -> Iterator[Response]:
            for i in range(self.CHUNKS):
                yield AskProgress(id=ask.id, name=str(i), data={"text": "x" * 10_000})
            yield AskResponse(id=ask.id, response="done")

        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(lambda: list(there.client("asker").stream("a", ask, LIMIT)))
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

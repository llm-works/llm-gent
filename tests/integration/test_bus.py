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
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest
import zmq
import zmq.asyncio
from appinfra.runtime import Chan, ChanClosedError, Runtime
from appinfra.service import NotReadyError, Services

from llm_gent.bus.client import HUB, Call, Client, Mailbox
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
from llm_gent.runtime import AgentRegistry, AgentRunner, Answer, Core
from llm_gent.runtime.service import spawn_agent
from tests.integration._ports import (
    coordinator_config,
    start_on_free_ports,
    worker_config,
)
from tests.integration._zmq import holds, send_until
from tests.integration.test_hub import _echo_config


pytestmark = pytest.mark.integration

LIMIT = 10.0
"""Seconds a wait may take before the test fails."""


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

    def join(self, bus: ZMQCoordinatorBus | ZMQWorkerBus, name: str) -> tuple[Client, Chan[Any]]:
        """Register agent ``name`` on ``bus``; its client and the Chan its requests come on."""
        client = bus.client(name)
        response, inbox = self.register(client)
        assert response.success
        return client, inbox

    def register(self, client: Client) -> tuple[Response, Chan[Any]]:
        """Try to register the agent of ``client``; the hub's response, and as :meth:`join`."""
        mailbox = Mailbox(requests=Chan(None), broadcasts=Chan(None))
        request = RegisterRequest(agent_id=client.name)
        return client.register(request, mailbox, LIMIT), mailbox.requests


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


class _Vote(Request):
    """A request the bus has no type for."""

    message_type: ClassVar[str] = "vote"


class _Voted(Response):
    """A response the bus has no type for."""

    message_type: ClassVar[str] = "voted"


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
        assert swarm.hub._calls == {}

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_a_caller_that_gives_up_leaves_nothing_behind(self, swarm, serve, home):
        """Its request is forgotten, as is the next one, which is answered."""
        _, inbox = swarm.join(swarm.hub if home == "hub" else swarm.programs[0], "a")
        client = swarm.hub.client(HUB)
        with pytest.raises(TimeoutError):
            client.submit("a", AskRequest(question="unread"), 0.01)

        serve(inbox, _echo)

        assert client.submit("a", AskRequest(question="hi"), LIMIT).response == "hi"
        send_until(lambda: None, holds(lambda: swarm.hub._calls == {}))

    def test_one_request_sent_to_two_agents_gets_each_ones_answer(self, swarm):
        """The callers share the request, and so its id: each gets the answer to its own call."""
        inboxes = [
            swarm.join(p, name)[1] for p, name in zip(swarm.programs, ("a", "b"), strict=True)
        ]
        client, ask = swarm.hub.client(HUB), AskRequest(question="hi")
        with ThreadPoolExecutor(2) as pool:
            asked = [pool.submit(client.submit, name, ask, LIMIT) for name in ("a", "b")]
            calls = [inbox.recv(LIMIT) for inbox in inboxes]

            for call in reversed(calls):
                call.answer(AskResponse(id=call.request.id, response=f"from {call.to}"))

            answers = [a.result(LIMIT) for a in asked]
        assert [a.response for a in answers] == ["from a", "from b"]
        assert {a.id for a in answers} == {ask.id}

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_a_request_the_other_program_cannot_read_fails(self, swarm, serve, home):
        """Its type is not one of the bus's own; the caller does not wait for its limit."""
        here, there = swarm.programs[0], swarm.hub
        if home == "program":
            here, there = there, here
        serve(swarm.join(there, "a")[1], _echo)

        response = here.client("asker").submit("a", _Vote(), LIMIT)

        assert (response.success, response.error) == (False, "unknown message type: vote")

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_a_reply_the_other_program_cannot_read_fails_the_request(self, swarm, serve, home):
        here, there = swarm.programs[0], swarm.hub
        if home == "program":
            here, there = there, here
        inbox = swarm.join(there, "a")[1]
        serve(inbox, lambda call: call.answer(_Voted(id=call.request.id)))

        response = here.client("asker").submit("a", AskRequest(question="hi"), LIMIT)

        assert (response.success, response.error) == (False, "unknown message type: voted")

    @pytest.mark.parametrize("asker", ["hub", "same program", "other program"])
    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_a_request_the_agent_leaves_unanswered_fails(self, swarm, home, asker):
        """Its caller does not wait for its limit once the agent has unregistered."""
        bus = swarm.hub if home == "hub" else swarm.programs[0]
        askers = {"hub": swarm.hub, "same program": bus, "other program": swarm.programs[1]}
        agent, inbox = swarm.join(bus, "a")
        client = askers[asker].client("asker")
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(client.submit, "a", AskRequest(question="hi"), LIMIT)
            inbox.recv(LIMIT)

            agent.submit(HUB, UnregisterRequest(agent_id="a"), LIMIT)

            assert asked.result(LIMIT).error == "agent a has left the bus"


class TestNames:
    """A name is of the agent that registered it, until it leaves or its program has gone."""

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_a_name_in_use_is_refused_to_another_program(self, swarm, serve, home):
        serve(swarm.join(swarm.hub if home == "hub" else swarm.programs[0], "a")[1], _echo)

        refused, _ = swarm.register(swarm.programs[1].client("a"))

        assert (refused.success, refused.error) == (False, "agent name a is taken")
        ask = AskRequest(question="hi")
        assert swarm.hub.client(HUB).submit("a", ask, LIMIT).response == "hi"

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_an_agent_is_not_unregistered_by_another_program(self, swarm, serve, home):
        serve(swarm.join(swarm.hub if home == "hub" else swarm.programs[0], "a")[1], _echo)
        other = swarm.programs[1].client("a")

        refused = other.submit(HUB, UnregisterRequest(agent_id="a"), LIMIT)

        assert not refused.success
        ask = AskRequest(question="hi")
        assert swarm.hub.client(HUB).submit("a", ask, LIMIT).response == "hi"

    @pytest.mark.parametrize("where", ["hub", "program"])
    def test_the_hubs_name_is_refused(self, swarm, where):
        """Its bus still reaches the hub: another agent registers."""
        bus = swarm.hub if where == "hub" else swarm.programs[0]

        refused, _ = swarm.register(bus.client(HUB))

        assert refused.error == "agent name hub is taken"
        swarm.join(bus, "a")

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_an_agents_next_run_takes_its_name(self, swarm, serve, home):
        """The run before was killed: what waits for it fails, and it unregisters nothing late."""
        bus = swarm.hub if home == "hub" else swarm.programs[0]
        killed, unread = swarm.join(bus, "a")
        client = swarm.hub.client(HUB)
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(client.submit, "a", AskRequest(question="hi"), LIMIT)
            unread.recv(LIMIT)

            serve(swarm.join(bus, "a")[1], _echo)

            assert asked.result(LIMIT).error == "agent a has registered anew"
        assert not killed.submit(HUB, UnregisterRequest(agent_id="a"), LIMIT).success
        assert client.submit("a", AskRequest(question="hi"), LIMIT).response == "hi"

    @pytest.mark.parametrize("known", [True, False])
    def test_an_agents_old_run_does_not_unregister_one_that_registers(self, swarm, serve, known):
        """Before the hub has answered: it could not tell the two, both of one program, apart."""
        bus, ask = swarm.programs[0], AskRequest(question="hi")
        old = swarm.join(bus, "a")[0] if known else bus.client("a")
        serve(swarm.join(bus, "b")[1], _echo)
        registering, answer = threading.Event(), threading.Event()

        def answer_late(request: Request, peer: bytes | None) -> Response:
            registering.set()
            answer.wait(LIMIT)
            return _register(request, peer)

        swarm.hub.on_request(answer_late)
        with ThreadPoolExecutor(1) as pool:
            joined = pool.submit(swarm.join, bus, "a")
            assert registering.wait(LIMIT)
            late = old._call(HUB, UnregisterRequest(agent_id="a"), None)
            bus._chan.post(late)
            bus.client("asker").submit("b", ask, LIMIT)  # so the bus has taken what came before
            answer.set()
            serve(joined.result(LIMIT)[1], _echo)

        left = late.replies.recv(LIMIT)
        response = swarm.hub.client(HUB).submit("a", ask, LIMIT)
        assert (response.success, response.error) == (True, None)
        assert not left.success

    def test_a_name_is_free_once_its_program_has_gone(self, swarm, serve):
        """The program ended without unregistering its agent, which starts again in another."""
        swarm.join(swarm.programs[0], "a")
        swarm.programs_services[0].remove(swarm.programs[0].name).join()

        joined: list[Chan[Any]] = []

        def register() -> None:
            response, inbox = swarm.register(swarm.programs[1].client("a"))
            if response.success:
                joined.append(inbox)

        send_until(register, lambda _: bool(joined))  # the hub's socket may not have noticed yet

        serve(joined[0], _echo)
        ask = AskRequest(question="hi")
        assert swarm.hub.client(HUB).submit("a", ask, LIMIT).response == "hi"

    def test_a_program_finds_the_new_agent_of_a_name_its_own_has_left(self, swarm, serve):
        """The hub had forgotten its agent, and so refuses to unregister it."""
        left, inbox = swarm.join(swarm.programs[0], "a")
        ask = AskRequest(question="hi")
        swarm.hub.forget(swarm.hub.holder("a"))
        assert not swarm.hub.client(HUB).submit("a", ask, LIMIT).success  # it is forgotten
        assert not left.submit(HUB, UnregisterRequest(agent_id="a"), LIMIT).success
        inbox.close()

        serve(swarm.join(swarm.programs[1], "a")[1], _echo)

        response = swarm.programs[0].client("asker").submit("a", ask, LIMIT)
        assert (response.success, response.error) == (True, None)

    def test_an_agent_that_registers_after_a_forget_stays(self, swarm, serve):
        """The bus takes a forget() late: the name was free, or another run's, when it was called."""

        def forget_first(request: Request, peer: bytes | None) -> Response:
            if isinstance(request, RegisterRequest):
                holder = swarm.hub.holder(request.agent_id)
                swarm.hub.forget(holder)  # taken once this registration is through
            return _register(request, peer)

        swarm.hub.on_request(forget_first)
        swarm.join(swarm.programs[0], "a")
        serve(swarm.join(swarm.programs[0], "a")[1], _echo)

        response = swarm.hub.client(HUB).submit("a", AskRequest(question="hi"), LIMIT)
        assert (response.success, response.error) == (True, None)

    def test_a_stopped_core_agents_name_stays_with_its_next_holder(self, swarm, serve, test_logger):
        """The Core's agent has ended before the stop: the name was free for another program's."""
        agents = AgentRegistry(test_logger)
        agents.register("a", _echo_config("a", "thread"))
        core = Core(test_logger, swarm.services, agents, None, swarm.hub, stop_timeout=LIMIT)
        assert core.start("a").status == "running"
        swarm.services.remove("a").join()
        serve(swarm.join(swarm.programs[0], "a")[1], _echo)

        core.stop("a")

        response = swarm.hub.client(HUB).submit("a", AskRequest(question="hi"), LIMIT)
        assert (response.success, response.error) == (True, None)

    def test_a_name_taken_during_a_core_agents_start_stays_with_its_holder(
        self, swarm, serve, test_logger, monkeypatch
    ):
        """The Core's agent has ended as soon as it ran, before start() has returned."""
        agents = AgentRegistry(test_logger)
        agents.register("a", _echo_config("a", "thread"))
        core = Core(test_logger, swarm.services, agents, None, swarm.hub, stop_timeout=LIMIT)

        def spawn_and_lose(*args: Any, **kwargs: Any) -> None:
            spawn_agent(*args, **kwargs)
            swarm.services.remove("a").join()
            serve(swarm.join(swarm.programs[0], "a")[1], _echo)

        monkeypatch.setattr("llm_gent.runtime.core.spawn_agent", spawn_and_lose)
        assert core.start("a").status == "running"

        core.stop("a")

        response = swarm.hub.client(HUB).submit("a", AskRequest(question="hi"), LIMIT)
        assert (response.success, response.error) == (True, None)

    def test_a_core_agent_killed_at_its_stop_is_dropped(self, swarm, test_logger):
        """It cannot unregister: the Core has the bus fail what waits for it, and free its name."""
        agents = AgentRegistry(test_logger)
        agents.register("a", _echo_config("a", "process"))
        core = Core(test_logger, swarm.services, agents, None, swarm.hub, stop_timeout=0.05)
        assert core.start("a").status == "running"
        request = AskRequest(question="hang", stream=True)
        chunks = swarm.hub.client(HUB).stream("a", request, LIMIT)
        assert isinstance(next(chunks), AskProgress)

        core.stop("a")

        assert next(chunks).error == "agent a was removed from the bus"
        swarm.join(swarm.programs[0], "a")

    def test_an_agent_leaves_its_own_bus_without_the_hubs_answer(self, swarm):
        """The hub is down: what waits for the agent in its program still fails at once."""
        agent, inbox = swarm.join(swarm.programs[0], "a")
        client = swarm.programs[0].client("asker")
        swarm.services.remove(swarm.hub.name).join()
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(client.submit, "a", AskRequest(question="hi"), LIMIT)
            inbox.recv(LIMIT)

            with pytest.raises(TimeoutError):
                agent.submit(HUB, UnregisterRequest(agent_id="a"), 0.01)

            assert asked.result(LIMIT).error == "agent a has left the bus"


class TestStop:
    """What still waits when a bus stops fails, instead of waiting for its limit."""

    @pytest.mark.parametrize("home", ["hub", "program"])
    def test_requests_of_another_program_fail(self, swarm, home):
        """Their bus runs on: only the hub's can tell their callers."""
        _, inbox = swarm.join(swarm.hub if home == "hub" else swarm.programs[0], "a")
        client = swarm.programs[1].client("asker")
        with ThreadPoolExecutor(1) as pool:
            asked = pool.submit(client.submit, "a", AskRequest(question="hi"), LIMIT)
            inbox.recv(LIMIT)

            swarm.services.remove(swarm.hub.name).join()

            assert asked.result(LIMIT).error == "the bus has stopped"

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

    def test_a_program_s_bus_does_not_run_again(self, swarm):
        """Its clients hold the Chan it has closed: ready, it could not be used."""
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
            send_until(lambda: None, holds(lambda: len(bus._chan) == 1))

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
        _, inbox = swarm.join(swarm.hub, "a")
        for i in range(3):
            swarm.hub.broadcast(HeartbeatRequest(round_id=str(i)))
        with ThreadPoolExecutor(1) as pool:
            client = swarm.hub.client(HUB)
            asked = pool.submit(client.submit, "a", AskRequest(question="hi"), LIMIT)

            call = inbox.recv(LIMIT)

            assert isinstance(call, Call)
            _echo(call)
            assert asked.result(LIMIT).success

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
        agent, inbox = swarm.join(here, "a")
        ask = AskRequest(question="hi", stream=True)
        with ThreadPoolExecutor(2) as pool:
            asked = pool.submit(lambda: list(there.client("asker").stream("a", ask, LIMIT)))
            call = inbox.recv(LIMIT)
            release = self._stall(there, here.publish if here is swarm.hub else agent.publish)

            for i in range(self.CHUNKS):
                call.answer(AskProgress(id=ask.id, name=str(i), data={"text": "x" * 10_000}))
            call.answer(AskResponse(id=ask.id, response="done"))
            pool.submit(here.client("b").submit, "a", AskRequest(question="hi"), LIMIT)
            _echo(inbox.recv(LIMIT))  # it came after the answers: they have all been sent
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

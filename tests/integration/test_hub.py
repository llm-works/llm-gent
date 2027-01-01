# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Integration tests for the Hub with real ZMQ bus."""

import asyncio
import contextlib
import math
import os
import queue
import signal
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest
from appinfra import DotDict
from appinfra.app.fastapi.runtime.server import Server
from appinfra.rate_limit import Backoff
from appinfra.runtime import (
    Chan,
    FlatTimeout,
    ReducedTimeout,
    Runtime,
    StoppedError,
    Target,
    TaskKind,
    TaskState,
    TimeoutContext,
    TimeoutPolicy,
    this_task,
)
from appinfra.runtime import Config as RuntimeConfig
from appinfra.service import NotReadyError, Service, Services

from llm_gent.agents.default import Agent, ChatAgent
from llm_gent.agents.default import Factory as DefaultFactory
from llm_gent.bus.protocol import (
    AgentJoined,
    AgentLeft,
    AgentStats,
    AskRequest,
    AskResponse,
    HeartbeatResponse,
    ShutdownRequest,
    ShutdownResponse,
)
from llm_gent.bus.transport import (
    HEARTBEAT,
    WorkerBusConfig,
    ZMQWorkerBus,
)
from llm_gent.cli.tools.serve import ServeTool
from llm_gent.core.agent import AskStep, ChatAnswer, ExecutionResult, OnAskStep
from llm_gent.core.platform import Factory as PlatformFactory
from llm_gent.core.traits import BusTrait
from llm_gent.hub import AgentHealth, AgentType, Hub
from llm_gent.runtime import AgentHandler, AgentRunner, Answer
from llm_gent.runtime.link import RunStarted
from llm_gent.runtime.server.config import AgentServerConfig
from llm_gent.runtime.service import OwnPlatform, spawn_agent, stop_agent
from tests.integration._agents import BusAgent, HandMailbox
from tests.integration._hub import hub_on_a_free_port
from tests.integration._ports import serve_on_a_free_port
from tests.integration._zmq import holds, send_until
from tests.unit.test_runner import MockHandler


# A deadlock fails its test, by ending the test process: a stuck thread could not be ended
pytestmark = [pytest.mark.integration, pytest.mark.timeout(60, method="thread")]


def _start_server(bus_port: int) -> tuple[Server, str]:
    """The server of ``llm-gent serve`` for a hub on ``bus_port``, serving at the URL returned."""

    def serve(port: int) -> tuple[Server, str]:
        server_config = {"host": "127.0.0.1", "port": port}
        raw = {"server": server_config, "hub": {"router_port": bus_port}}
        server = ServeTool()._build_server(AgentServerConfig.from_dict(raw))
        server.start_subprocess()
        return server, f"http://127.0.0.1:{port}"

    return serve_on_a_free_port(serve)


@pytest.fixture
def runtime(test_logger):
    """The runtime of the hub's program."""
    with Runtime(test_logger) as rt:
        yield rt


@pytest.fixture
def hub_on_port(runtime):
    """A started hub, and its bus's port."""
    with hub_on_a_free_port(runtime) as started:
        yield started


@pytest.fixture
def hub(hub_on_port):
    return hub_on_port[0]


@pytest.fixture
def program_services(test_logger):
    """The Services of a program outside the hub."""
    with Runtime(test_logger) as rt:
        yield Services.start(rt)


@pytest.fixture
def program(hub_on_port, program_services, test_logger):
    """That program's bus."""
    bus = ZMQWorkerBus(test_logger, WorkerBusConfig(router_port=hub_on_port[1]))
    program_services.spawn(bus).wait_ready()
    return bus


@pytest.fixture
def notices(hub, program):
    """What the program is told of who joins and leaves, after an agent of its own has joined."""
    got = queue.Queue[Any]()
    program.subscribe("membership", got.put)
    listener = BusAgent(program, "listener").join()
    assert got.get(timeout=5.0).agent_id == "listener"
    yield got
    listener.leave()


class TestAgentsOfAnotherProgram:
    """Agents of a program outside the hub register over that program's one bus."""

    def test_a_broadcast_reaches_them_whatever_it_is(self, hub, program):
        agent, got = BusAgent(program, "a").join(), []

        def arrived(wait: float) -> bool:
            with contextlib.suppress(TimeoutError):
                got.append(agent.notices.recv(wait))
            return AgentJoined(agent_id="b") in got

        send_until(lambda: hub.broadcast(AgentJoined(agent_id="b")), arrived)

    def test_every_one_registers(self, hub, program):
        agents = [
            BusAgent(program, name).join(capabilities=[f"does-{name}"]) for name in ("a", "b", "c")
        ]

        capabilities = {a.id: a.capabilities for a in hub.registry.list_agents()}
        assert capabilities == {"a": ["does-a"], "b": ["does-b"], "c": ["does-c"]}
        assert len(agents) == 3

    def test_one_unregisters_as_it_leaves(self, hub, program):
        agents = [BusAgent(program, name).join() for name in ("a", "b")]

        agents[0].leave()

        assert [a.id for a in hub.registry.list_agents()] == ["b"]

    def test_their_program_is_told_who_joins_and_leaves(self, program, notices):
        BusAgent(program, "a").join().leave()

        joined, left = notices.get(timeout=5.0), notices.get(timeout=5.0)
        assert joined == AgentJoined(agent_id="a", agent_type="external")
        assert left == AgentLeft(agent_id="a", reason="voluntary")

    def test_a_heartbeat_updates_the_registry(self, hub, program):
        agent = BusAgent(program, "a").join()
        heartbeat = HeartbeatResponse(id="1", agent_id="a", stats=AgentStats(ticks=42))

        def updated() -> bool:
            info = hub.registry.get("a")
            return info is not None and info.stats.ticks == 42

        send_until(lambda: agent.client.publish(HEARTBEAT, heartbeat), holds(updated))

    @pytest.fixture
    def served_url(self, hub_on_port, test_logger, monkeypatch):
        """The URL of the HTTP server ``llm-gent serve`` runs for the hub."""
        monkeypatch.setattr(ServeTool, "lg", test_logger)
        server, url = _start_server(hub_on_port[1])
        yield url
        server.stop()

    def test_one_joins_with_no_more_than_the_servers_url(self, hub, served_url, test_logger):
        with Runtime(test_logger) as rt:
            services = Services.start(rt)
            bus = ZMQWorkerBus.discover(test_logger, served_url)
            services.spawn(bus)
            services.spawn(AgentRunner(test_logger, MockHandler(), "a", bus)).wait_ready()

            assert hub.ask("a", "hi", timeout=10.0).response == "test answer"

    def test_none_joins_a_hub_that_has_stopped(self, hub, program, program_services, test_logger):
        """It would run on for good: the hub has told those it knew that it stops."""
        hub.end()

        runner = program_services.spawn(AgentRunner(test_logger, MockHandler(), "a", program))

        with pytest.raises(NotReadyError) as refused:
            runner.wait_ready(10.0)
        assert "the hub is stopping" in str(refused.value.__cause__)


def _agent_config(execution: str) -> DotDict:
    """A default prompt agent's config, run on a thread or in a process of its own."""
    return DotDict({"identity": {"name": "svc-agent"}, "execution": execution})


def _echo_config(name: str, execution: str) -> DotDict:
    """The config of an :class:`_Echo` agent."""
    return DotDict(
        {"identity": {"name": name}, "execution": execution, "module": __name__, "echo": True}
    )


class _Echo(ChatAgent):
    """Answers with its name and the question, reporting one step first.

    To "hang" it never answers, and to "hold" once released.
    """

    release = threading.Event()
    questions: ClassVar[list[str]] = []

    def ask(
        self, question: str, session: str | None = None, *, on_step: OnAskStep | None = None
    ) -> ChatAnswer:
        self.questions.append(question)
        if on_step is not None:
            on_step(AskStep("thinking", {"about": question}))
        if question == "hang":
            threading.Event().wait(60.0)  # its process is killed before
        elif question == "hold":
            self.release.wait(30.0)
        return ChatAnswer(True, f"{self.name}: {question}", session=self.session("s"))


class _Passes(_Echo):
    """Passes "b: hi" on to agent b, "hi", over the bus, and answers with b's steps and answer."""

    def ask(
        self, question: str, session: str | None = None, *, on_step: OnAskStep | None = None
    ) -> ChatAnswer:
        to, _, rest = question.partition(": ")
        if not rest:
            return super().ask(question, session, on_step=on_step)
        *steps, answer = self.require(BusTrait).ask_stream(to, rest, timeout=20.0)
        for step in steps:
            if on_step is not None:
                on_step(step)
        return ChatAnswer(True, answer.response, session=self.session(answer.session))


class _DeafService(Service):
    """Runs on past its stop, as an agent in an LLM call does."""

    name = "deaf"

    def run(self) -> None:
        self.stopping.wait()
        threading.Event().wait(10.0)  # runs out only if the stop limit does not hold


class _Cycles(_Echo):
    """Completes a cycle each time it is due."""

    def run_once(self) -> ExecutionResult:
        self._count_cycle()
        return ExecutionResult(success=True, content="")


class _HeldCycles(_Cycles):
    """Is in each cycle until it is released."""

    def run_once(self) -> ExecutionResult:
        result = super().run_once()  # tells the hub that it is in here
        self.release.wait(30.0)
        return result


class _OwnCycles(_Cycles):
    """Completes its cycles in a loop of its own, whatever its schedule."""

    def run(self) -> None:
        for _ in range(3):
            self.run_once()
        this_task().stop.wait()


class _Returns(_Echo):
    """An agent whose own loop ends by itself."""

    def run(self) -> None:
        """Nothing to do."""


class _RunsOn(_Echo):
    """An agent whose own loop goes on past its stop, until it is released."""

    released = threading.Event()

    def run(self) -> None:
        self.released.wait(30.0)


class _FailsOnItsStop(Agent):
    """An agent whose own loop raises once it is told to stop."""

    def run(self) -> None:
        self._count_cycle()  # tells the hub that it is in here
        this_task().stop.wait()
        raise RuntimeError("failed after its stop")


class _NeverStarts(Agent):
    """An agent whose start waits until it is told to stop."""

    def start(self) -> None:
        this_task().stop.wait()
        raise RuntimeError("stopped as it started")


class Factory(DefaultFactory):
    """Makes this module one that an agent's config can name."""

    agent_class = _FailsOnItsStop

    def _new_agent(self, agent_class: Any, config: DotDict) -> Any:
        kinds = {
            "never_starts": _NeverStarts,
            "scheduled_cycles": _Cycles,
            "held_cycles": _HeldCycles,
            "own_cycles": _OwnCycles,
            "returns": _Returns,
            "runs_on": _RunsOn,
            "bus": _Passes,
            "echo": _Echo,
        }
        chosen = next((kind for key, kind in kinds.items() if key in config), agent_class)
        return super()._new_agent(chosen, config)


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

    def test_one_told_to_shut_down_says_so_and_is_not_restarted(self, hub, execution):
        entry = hub.start_agent("a", _echo_config("a", execution))

        [response] = hub.forward("a", ShutdownRequest(), 20.0)

        assert (type(response), response.success) == (ShutdownResponse, True)
        send_until(lambda: None, holds(lambda: entry.error is not None))
        assert entry.error == "the agent's run() has returned"
        assert entry.restart_count == 0


class TestABusyAgent:
    """An agent at work takes more requests, as many as its mailbox has room for."""

    @pytest.fixture
    def held(self, threads, hub):
        """Agent "a", on a thread, at work on a request until it is released; its mailbox is full.

        The rest of the reply to that request.
        """
        return self._hold(hub, mailbox={"capacity": 0})

    @pytest.fixture(autouse=True)
    def released_at_the_end(self, hub):
        """The hub's stop waits for the agent."""
        _Echo.release.clear()
        yield
        _Echo.release.set()

    @staticmethod
    def _hold(hub: Hub, **config: Any) -> Iterator[AskStep | Answer]:
        hub.start_agent("a", DotDict(_echo_config("a", "thread") | {"bus": {}} | config))
        chunks = hub.ask_stream("a", "hold", timeout=20.0)
        assert next(chunks) == AskStep("thinking", {"about": "hold"})
        return chunks

    def test_requests_wait_and_are_answered_in_order(self, hub, monkeypatch):
        monkeypatch.setattr(_Echo, "questions", questions := [])
        held = self._hold(hub)
        letters = hub.registry.get("a").run._client._letters
        with ThreadPoolExecutor(3) as pool:
            asked = []
            for name in "bcd":
                asked.append(pool.submit(hub.ask, "a", name, timeout=20.0))
                send_until(lambda: None, holds(lambda: len(letters) == len(asked)))

            _Echo.release.set()

            answers = [ask.result(20.0).response for ask in asked]
        assert list(held) == [Answer("a: hold", "s")]
        assert answers == ["a: b", "a: c", "a: d"]
        assert questions == ["hold", "b", "c", "d"]

    def test_the_hub_asks_a_full_one_again_until_it_has_room(self, threads, hub, held, monkeypatch):
        refused = threading.Event()

        def next_delay(_: Backoff) -> float:
            refused.set()
            return 0.01

        monkeypatch.setattr(Backoff, "next_delay", next_delay)
        asked = threads.submit(hub.ask, "a", "hi", timeout=20.0)
        assert refused.wait(10.0)
        assert not asked.done()

        _Echo.release.set()

        assert asked.result(20.0).response == "a: hi"

    def test_the_hubs_requests_and_those_over_the_bus_share_its_room(
        self, threads, hub, program, held, monkeypatch
    ):
        refused = threading.Event()

        def next_delay(_: Backoff) -> float:
            refused.set()
            return 0.01

        monkeypatch.setattr(Backoff, "next_delay", next_delay)
        asked = threads.submit(program.client("b").submit, "a", AskRequest(question="hi"), 20.0)
        assert refused.wait(10.0)

        _Echo.release.set()

        assert asked.result(20.0).response == "a: hi"

    def test_who_asked_is_told_as_soon_as_it_is_stopped(self, threads, hub, held):
        """Not once it is done with the request, which may take long."""
        stop = threads.submit(hub.stop_agent, "a")

        with pytest.raises(RuntimeError, match="agent a has stopped"):
            next(held)

        assert not stop.done()
        _Echo.release.set()
        stop.result(20.0)


@pytest.mark.parametrize("whole_hub", [False, True], ids=["its-agent", "the-hub"])
class TestTheTimeOfAStop:
    """What an agent works on as it is stopped has all of ``stop_timeout`` to end."""

    @pytest.fixture
    def given(self, monkeypatch):
        """The seconds each stop of agent "a" gives the task it works in."""
        seconds = queue.Queue[float]()

        def recorded(give: Any) -> Any:
            def record(policy: TimeoutPolicy, ctx: TimeoutContext) -> float:
                stopped, total = ctx, give(policy, ctx)
                while stopped.owners:
                    stopped = stopped.owners[0]
                works = ctx.kind is TaskKind.THREAD or ctx.name == "cycles-a"
                if stopped.name == "a" and works and total < math.inf:
                    seconds.put(total)
                return total

            return record

        for kind in (FlatTimeout, ReducedTimeout):
            monkeypatch.setattr(kind, "give", recorded(kind.give))
        return seconds

    @pytest.mark.parametrize("work", ["ask", "cycle"])
    def test_work_under_way_has_all_of_it(self, threads, hub, given, work, whole_hub):
        _Echo.release.clear()
        config = _echo_config("a", "thread")
        if work == "cycle":
            config |= {"held_cycles": True, "schedule": {"interval": 0}}
        entry = hub.start_agent("a", DotDict(config))
        try:
            if work == "ask":
                next(hub.ask_stream("a", "hold", timeout=20.0))
            else:
                send_until(lambda: None, holds(lambda: entry.stats.ticks == 1))

            stop = threads.submit(hub.end) if whole_hub else threads.submit(hub.stop_agent, "a")

            limit = hub._config.stop_timeout + RuntimeConfig().kill_timeout
            assert given.get(timeout=20.0) == limit
        finally:
            _Echo.release.set()
        stop.result(20.0)


@pytest.mark.parametrize("execution", ["thread", "process"])
def test_who_asks_and_is_stopped_does_not_wait_for_the_answer(hub, test_logger, execution):
    hub._config.stop_timeout = 0.05  # one in a process of its own is not released
    _Echo.release.clear()
    hub.start_agent("a", _echo_config("a", execution))
    working = threading.Event()

    def ask() -> None:
        for _ in hub.ask_stream("a", "hold", timeout=60.0):
            working.set()

    with Runtime(test_logger) as rt:
        task = rt.spawn(ask, target=Target.LOCAL)
        try:
            assert working.wait(20.0)

            task.cancel()

            with pytest.raises(StoppedError):
                task.wait(10.0)
        finally:
            _Echo.release.set()


def test_an_agent_whose_config_names_another_is_not_started(hub):
    """It would be asked in the other's place."""
    entry = hub.start_agent("b", _echo_config("b", "thread"))
    run = entry.run

    with pytest.raises(NotReadyError):
        hub.start_agent("a", _echo_config("b", "thread"))

    assert hub.registry.get("a") is None
    assert entry.run is run
    assert hub.ask("b", "hello", timeout=20.0).response == "b: hello"


def test_an_agent_whose_process_was_killed_is_asked_again_once_restarted(hub):
    hub.start_agent("a", _echo_config("a", "process"))
    first = hub._services.current("a", timeout=5.0)

    os.kill(first.process.detail().pid, signal.SIGKILL)
    first.join()
    hub._services.current("a", after=first, timeout=30.0).wait_ready()

    assert hub.ask("a", "hello", timeout=20.0).response == "a: hello"


@pytest.mark.parametrize("loop", ["scheduled", "own"])
@pytest.mark.parametrize("execution", ["thread", "process"])
def test_the_cycles_of_an_agent_show_in_the_registry(hub, execution, loop):
    """Those its schedule runs, and those of a loop of its own."""
    config = _echo_config("a", execution) | {f"{loop}_cycles": True, "schedule": {"interval": 0}}
    entry = hub.start_agent("a", DotDict(config))

    send_until(lambda: None, holds(lambda: entry.stats.ticks >= 3))

    assert entry.last_run is not None
    assert hub.get_insights("a")[0]["ticks"] >= 3


@pytest.mark.parametrize(("execution", "coroutines"), [("thread", 3), ("process", 0)])
def test_an_idle_agent_is_one_coroutine_where_it_runs(runtime, hub, execution, coroutines):
    async def count() -> int:
        return len(asyncio.all_tasks())

    def running() -> int:
        return runtime.spawn(count, target=Target.LOCAL).wait(10.0)

    for service in ("hub-agents", "hub-heartbeat"):
        hub._services.wait_ready(service, 10.0)
    before = running()

    for name in ("a", "b", "c"):
        hub.start_agent(name, _echo_config(name, execution))

    assert running() - before == coroutines


@pytest.mark.parametrize("execution", ["thread", "process"])
def test_threads_asking_at_once_each_get_their_own_answer(hub, execution):
    hub.start_agent("a", _echo_config("a", execution))
    questions = [f"q{i}" for i in range(400)]

    with ThreadPoolExecutor(16) as pool:
        answers = list(pool.map(lambda q: hub.ask("a", q, timeout=20.0).response, questions))

    assert answers == [f"a: {q}" for q in questions]


def test_a_run_of_an_agent_the_hub_does_not_have_is_refused(hub):
    client = HandMailbox().client()

    with pytest.raises(RuntimeError, match="agent ghost is not one of the hub's"):
        hub._runs.chan.call(lambda reply: RunStarted("ghost", client, Chan(None), reply), 10.0)


class TestAKilledAgent:
    """An agent whose process is killed, while it is asked."""

    @pytest.fixture
    def asked(self, hub):
        """An ask of agent "a", in a process of its own, which never answers it."""
        hub._config.stop_timeout = 0.05  # it runs past its stop
        hub.start_agent("a", _echo_config("a", "process"))
        chunks = hub.ask_stream("a", "hang", timeout=20.0)
        assert next(chunks) == AskStep("thinking", {"about": "hang"})
        return chunks

    def _kill(self, hub: Hub) -> None:
        os.kill(hub._services.current("a", timeout=5.0).process.detail().pid, signal.SIGKILL)

    def test_the_ask_fails_as_a_stop_kills_it(self, hub, asked):
        hub.stop_agent("a")

        with pytest.raises(RuntimeError, match="agent a has stopped"):
            next(asked)

    def test_the_ask_fails_though_no_restart_follows(self, hub, monkeypatch, request):
        """What tells the caller is the end of the run, not the start of the next."""
        monkeypatch.setattr(hub._config, "max_restarts", 0)
        asked = request.getfixturevalue("asked")

        self._kill(hub)

        with pytest.raises(RuntimeError, match="agent a has stopped"):
            next(asked)
        assert hub.registry.get("a").health is AgentHealth.UNHEALTHY
        with pytest.raises(RuntimeError, match="agent a is not running"):
            hub.ask("a", "hello")

    def test_its_entry_stays_through_the_restart(self, hub, asked):
        entry = hub.registry.get("a")

        self._kill(hub)
        with pytest.raises(RuntimeError, match="agent a has stopped"):
            next(asked)
        send_until(lambda: None, holds(lambda: entry.health is AgentHealth.HEALTHY))

        assert hub.registry.get("a") is entry
        assert (entry.agent_type, entry.restart_count) == (AgentType.INJECTED, 1)
        assert entry.error is None

    def test_its_entry_says_why_once_no_restart_follows(self, hub, monkeypatch):
        monkeypatch.setattr(hub._config, "max_restarts", 0)
        entry = hub.start_agent("a", _echo_config("a", "process"))

        self._kill(hub)

        send_until(lambda: None, holds(lambda: entry.error is not None))
        assert "process exited with code -9" in entry.error


def test_an_ask_of_a_frozen_agent_ends_at_its_timeout(threads, hub):
    """The agent's process can neither answer nor keep the time."""
    hub.start_agent("a", _echo_config("a", "process"))
    pid = hub._services.current("a", timeout=5.0).process.detail().pid
    os.kill(pid, signal.SIGSTOP)
    try:
        asked = threads.submit(hub.ask, "a", "hello", timeout=0.1)
        assert isinstance(asked.exception(10.0), TimeoutError)
    finally:
        os.kill(pid, signal.SIGCONT)  # frozen, it would hold the hub's stop up to its limit


def test_who_waits_for_an_agent_that_froze_is_told_once_it_is_stopped(threads, hub, monkeypatch):
    """It has the request, and its process is there: without a timeout nothing else ends the ask."""
    monkeypatch.setattr(hub._config, "stop_timeout", 0.1)
    hub.start_agent("a", _echo_config("a", "process"))
    asked = hub.ask_stream("a", "hang")
    assert next(asked) == AskStep("thinking", {"about": "hang"})
    os.kill(hub._services.current("a", timeout=5.0).process.detail().pid, signal.SIGSTOP)
    waiting = threads.submit(next, asked)

    hub.stop_agent("a")

    with pytest.raises(RuntimeError, match="agent a has stopped"):
        waiting.result(10.0)


def test_the_entry_of_an_agent_that_ended_by_itself_says_so(hub):
    entry = hub.start_agent("a", DotDict(_echo_config("a", "thread") | {"returns": True}))

    send_until(lambda: None, holds(lambda: entry.error is not None))

    assert entry.error == "the agent's run() has returned"
    assert entry.health is AgentHealth.UNHEALTHY


class TestOfAnotherPrograms:
    """The hub's agents without a BusTrait: other programs' agents see none of them."""

    def test_their_names_are_refused(self, hub, program):
        hub.start_agent("a", _echo_config("a", "thread"))

        with pytest.raises(RuntimeError, match="agent name a is taken"):
            BusAgent(program, "a").join()

        assert hub.ask("a", "hello", timeout=20.0).response == "a: hello"

    def test_they_are_not_asked_over_the_bus(self, hub, program):
        hub.start_agent("a", _echo_config("a", "thread"))

        response = program.client("b").submit("a", AskRequest(question="hello"), 5.0)

        assert response.error == "agent a is not on the bus"


class TestAgentsWithABusTrait:
    """They ask each other by name: agents of the hub, and of another program."""

    @pytest.fixture
    def start(self, hub, program, program_services, test_logger):
        """Starts agent ``name`` ``where``: as the hub's, on a thread or in a process, or there."""
        factory = PlatformFactory(test_logger).with_bus(program.link())
        with factory.from_config({}) as platform, contextlib.ExitStack() as stops:

            def started(name: str, where: str) -> None:
                config = _echo_config(name, where)
                config["bus"] = {}
                if where != "other program":
                    hub.start_agent(name, config)
                    return
                agent = Factory(platform).from_config(config)
                stops.callback(agent.stop)
                agent.start()
                runner = AgentRunner(test_logger, AgentHandler(agent), name, program)
                stops.callback(stop_agent, program_services, name, 5.0)  # before the agent's stop
                program_services.spawn(runner).wait_ready()

            yield started

    @pytest.mark.parametrize(
        ("asker", "asked"),
        [
            ("thread", "thread"),
            ("process", "process"),
            ("process", "other program"),
            ("other program", "process"),
            ("other program", "other program"),
        ],
    )
    def test_one_asks_the_other(self, hub, start, asker, asked):
        start("a", asker)
        start("b", asked)

        answer = hub.ask("a", "b: hi", timeout=20.0)
        chunks = list(hub.ask_stream("a", "b: hi", timeout=20.0))

        assert answer == Answer("b: hi", "s")
        assert chunks == [AskStep("thinking", {"about": "hi"}), answer]

    @pytest.mark.parametrize("asker", ["thread", "other program"])
    @pytest.mark.parametrize("asked", ["nobody", "off-the-bus"])
    def test_asking_one_that_is_not_on_the_bus_fails_at_once(self, hub, start, asker, asked):
        start("a", asker)
        hub.start_agent("off-the-bus", _echo_config("off-the-bus", "thread"))

        with pytest.raises(RuntimeError, match=f"agent {asked} is not on the bus"):
            hub.ask("a", f"{asked}: hi", timeout=20.0)

    def test_one_is_stopped_while_it_waits_for_an_answer(self, threads, hub, program, start):
        """Its process exits 0: it ends by itself, and is not killed at the limit."""
        hub._config.stop_timeout = 3.0  # less than it waits for the answer
        silent = BusAgent(program, "b").join()
        start("a", "process")
        task = hub._services.current("a", timeout=5.0)
        asked = threads.submit(hub.ask, "a", "b: hi", timeout=20.0)
        silent.mailbox.recv(5.0)

        hub.stop_agent("a")

        assert task.process.detail().exitcode == 0
        with pytest.raises(RuntimeError):
            asked.result(timeout=5.0)

    def test_one_that_runs_on_past_its_stop_is_off_the_bus(self, hub, program):
        hub._config.stop_timeout = 0.05
        _RunsOn.released.clear()
        config = _echo_config("a", "thread") | {"runs_on": True, "bus": {}}
        hub.start_agent("a", DotDict(config))
        client = program.client("b")

        def asked() -> str | None:
            return client.submit("a", AskRequest(question="hi"), 5.0).error

        try:
            assert asked() is None  # it is in its loop: a stop before skips that
            hub.stop_agent("a")
            send_until(lambda: None, holds(lambda: asked() == "agent a is not on the bus"))
        finally:
            _RunsOn.released.set()

    def test_other_programs_are_told_who_joins_and_leaves(self, hub, notices, start):
        start("a", "process")
        hub.stop_agent("a")

        joined, left = notices.get(timeout=5.0), notices.get(timeout=5.0)
        assert joined == AgentJoined(agent_id="a", agent_type="injected")
        assert left == AgentLeft(agent_id="a", reason="shutdown")

    def test_one_whose_process_was_killed_is_back_once_restarted(self, hub, program, start):
        start("a", "process")
        first = hub._services.current("a", timeout=5.0)

        os.kill(first.process.detail().pid, signal.SIGKILL)
        first.join()
        hub._services.current("a", after=first, timeout=30.0).wait_ready()

        answer = program.client("b").submit("a", AskRequest(question="hi"), 20.0)
        assert answer.response == "a: hi"

    def test_an_agent_the_hub_did_not_start_is_not_let_on_its_bus(self, hub):
        with pytest.raises(RuntimeError, match="agent x is not one of the hub's"):
            BusAgent(hub.bus, "x").join()


@pytest.fixture
def threads():
    """Two threads; ask for them before the hub, whose stop then ends what they wait for."""
    with ThreadPoolExecutor(2) as pool:
        yield pool


@pytest.mark.parametrize("execution", ["thread", "process"])
def test_a_stop_ends_a_start_that_waits(threads, hub, execution):
    config = _echo_config("a", execution) | {"never_starts": True}
    start = threads.submit(hub.start_agent, "a", DotDict(config))
    send_until(lambda: None, holds(lambda: hub.registry.get("a") is not None))

    threads.submit(hub.stop_agent, "a").result(10.0)

    with pytest.raises(NotReadyError):
        start.result(10.0)
    assert hub.registry.get("a") is None
    assert hub._injected == {}


def test_a_hub_stop_ends_a_join_that_waits(threads, hub, monkeypatch):
    """The agent's process exits 0: it ends by itself, and is not killed at the limit."""

    async def never(name: str, peer: bytes | None) -> bool:
        return await asyncio.Event().wait()

    monkeypatch.setattr(hub.bus, "_taken", never)  # what the bus finds out before it answers
    hub._config.stop_timeout = 3.0
    config = _echo_config("a", "process") | {"bus": {}}
    start = threads.submit(hub.start_agent, "a", DotDict(config))
    send_until(lambda: None, holds(lambda: hub.bus._joining["a"] == 1), timeout=20.0)
    task = hub._services.current("a", timeout=5.0)

    hub.end()

    assert task.process.detail().exitcode == 0
    with pytest.raises(NotReadyError):
        start.result(10.0)


class TestOverlappingStartsAndStops:
    """Two threads start and stop "a": after that it is the hub's agent, or not there at all.

    How the calls fall differs each time, so each test repeats them.
    """

    REPEATS = 20

    @pytest.fixture(params=[{}, {"bus": {}}], ids=["off the bus", "on the bus"])
    def config(self, request):
        """The config of "a", with a BusTrait or without one."""
        return _echo_config("a", "thread") | request.param

    def _check(self, hub: Hub) -> None:
        """If "a" is there, it answers, and its stop ends its service."""
        if hub.registry.get("a") is not None:
            assert hub.ask("a", "hello", timeout=10.0).response == "a: hello"
            hub.stop_agent("a")
        assert hub._services.current("a", timeout=5.0) is None

    def test_a_restart_while_the_first_start_waits(self, threads, hub, config):
        for _ in range(self.REPEATS):
            first = threads.submit(hub.start_agent, "a", DotDict(config))
            while hub.registry.get("a") is None and not first.done():
                pass  # it has yet to begin

            hub.stop_agent("a")
            hub.start_agent("a", DotDict(config))

            first.exception(10.0)  # it has ended, whether it was ready before the stop or not
            assert hub.registry.get("a") is not None
            self._check(hub)
        send_until(lambda: None, holds(lambda: not hub._on_bus))

    @staticmethod
    def _next_a(program: ZMQWorkerBus) -> BusAgent:
        """Agent "a" of the other program, once it is let on the bus."""
        joined: list[BusAgent] = []

        def join() -> None:
            with contextlib.suppress(RuntimeError):  # refused, until the hub's has stopped
                joined.append(BusAgent(program, "a").join())

        send_until(join, lambda _: bool(joined))
        return joined[0]

    def test_another_program_takes_its_name_as_it_stops(self, threads, hub, program):
        """What is left of the stopped agent does not touch the one that has the name next."""
        for _ in range(self.REPEATS):
            hub.start_agent("a", DotDict(_echo_config("a", "thread") | {"bus": {}}))
            joining = threads.submit(self._next_a, program)
            hub.stop_agent("a")
            other = joining.result(10.0)

            asked = threads.submit(hub.ask, "a", "hi", timeout=10.0)
            letter, request = other.mailbox.recv(10.0)
            other.mailbox.answer(
                letter, AskResponse(id=request.id, response="its own", session="s")
            )
            assert asked.result(10.0).response == "its own"
            assert hub.registry.get("a").agent_type is AgentType.EXTERNAL
            other.leave()

    def test_two_stops_then_a_restart(self, threads, hub, config, monkeypatch):
        """Both stops are called before the restart, so its agent stays."""
        both, turn = threading.Barrier(2), hub._turn

        def together(name: str) -> Any:
            both.wait(10.0)  # each has seen which start it is to end
            return turn(name)

        for _ in range(self.REPEATS):
            hub.start_agent("a", DotDict(config))

            with monkeypatch.context() as patched:
                patched.setattr(hub, "_turn", together)
                second = threads.submit(hub.stop_agent, "a")
                hub.stop_agent("a")
            hub.start_agent("a", DotDict(config))

            second.result(10.0)
            assert hub.registry.get("a") is not None
            self._check(hub)
        send_until(lambda: None, holds(lambda: not hub._on_bus))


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

    def test_agents_on_a_thread_share_a_platform_that_outlives_each(self, hub, monkeypatch):
        """None opens one of its own."""
        monkeypatch.setattr(OwnPlatform, "open", MagicMock(side_effect=AssertionError))
        hub.start_agent("a", _echo_config("a", "thread"))
        hub.start_agent("b", _echo_config("b", "thread"))

        hub.stop_agent("a")

        assert not hub._platform._closed
        assert hub.ask("b", "hello", timeout=20.0).response == "b: hello"

    def test_hub_stop_leaves_the_programs_bus_and_platform_running(self, hub, program):
        hub.start_agent("a", _echo_config("a", "thread"))

        hub.end()

        assert not hub._platform._closed
        response = program.client("b").submit("a", AskRequest(question="hello"), 5.0)
        assert response.error == "agent a is not on the bus"  # which the bus itself answers

    def test_hub_stop_fails_the_ask_of_an_agent_that_works_on(self, threads, hub):
        """Its thread is left running, and has the request."""
        hub._config.stop_timeout = 0.05
        _Echo.release.clear()
        hub.start_agent("a", _echo_config("a", "thread"))
        try:
            asked = hub.ask_stream("a", "hold")
            next(asked)

            hub.end()

            answer = threads.submit(next, asked)
            with pytest.raises(RuntimeError, match="agent a has stopped"):
                answer.result(10.0)
        finally:
            _Echo.release.set()

    def test_hub_stop_ends_an_ask_whose_reply_is_not_read_on(self, hub, monkeypatch):
        """Its task waits to send the last chunk, on a runtime that runs on after the hub."""
        monkeypatch.setattr("llm_gent.bus.delivery._MAX_UNREAD", 1)
        full = threading.Event()

        def ask(agent: _Echo, question: str, session: str | None = None, *, on_step: OnAskStep):
            on_step(AskStep("read", {}))
            on_step(AskStep("unread", {}))
            full.set()
            on_step(AskStep("waits for room", {}))
            return ChatAnswer(True, "done", session=agent.session("s"))

        monkeypatch.setattr(_Echo, "ask", ask)
        hub.start_agent("a", _echo_config("a", "thread"))
        with closing(hub.ask_stream("a", "hello")) as asked:
            assert next(asked) == AskStep("read", {})
            assert full.wait(10.0)
            asks = hub.registry.get("a").run._scope
            assert [task.name for task in asks.tasks] == ["ask-a"]

            hub.end()

            assert asks.tasks == ()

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

    @pytest.mark.parametrize("execution", ["thread", "process"])
    def test_hub_stop_ends_a_running_agent_and_cleans_it_up(self, hub, execution):
        """It ends the agent through the Services, then unregisters it."""
        hub.start_agent("svc-agent", _agent_config(execution))
        task = hub._services.current("svc-agent", timeout=1.0)
        assert task is not None

        hub.end()

        assert task.state is TaskState.STOPPED
        assert hub.registry.get("svc-agent") is None
        assert hub._injected == {}

    def test_hub_stop_kills_a_process_agent_past_its_limit(self, hub):
        hub._config.stop_timeout = 0.05
        task = spawn_agent(
            hub._services, _DeafService(), target=Target.ISOLATED, restart=None, stop_timeout=0.05
        )
        hub._injected["deaf"] = object()

        hub.end()

        assert task.process.detail().exitcode == -signal.SIGKILL

    @pytest.mark.parametrize("execution", ["thread", "process"])
    def test_an_agent_failing_on_its_stop_is_not_restarted(self, hub, execution):
        """Its stop ends it for good, though the hub restarts one that failed."""
        entry = hub.start_agent("svc-agent", _agent_config(execution) | {"module": __name__})
        task = hub._services.current("svc-agent", timeout=1.0)
        send_until(lambda: None, holds(lambda: entry.stats.ticks == 1))  # a stop before skips run()

        hub.stop_agent("svc-agent")

        assert hub._services.current("svc-agent", after=task, timeout=10.0) is None
        assert task.state is TaskState.FAILED  # by its own error, not cancelled

    @pytest.mark.parametrize("execution", ["thread", "process"])
    def test_start_agent_returns_once_the_agent_can_be_asked(self, hub, execution):
        entry = hub.start_agent("svc-agent", _agent_config(execution))

        assert entry.health is AgentHealth.HEALTHY

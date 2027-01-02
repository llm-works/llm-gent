# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A program with a PlatformService: its agents, what they share, and the end of it all."""

import _thread
import asyncio
import os
import signal
import socket
import threading
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest
import zmq
from appinfra import DotDict
from appinfra.log import Logger
from appinfra.runtime import Chan, NotRunningError, Runtime, StoppedError, this_task
from appinfra.runtime import Config as RuntimeConfig
from appinfra.service import NotReadyError, Services, ServiceTask
from llm_infer.client import ChatResponse
from llm_infer.client import Factory as LLMClientFactory

from llm_gent import AgentFactory, BusTrait
from llm_gent.agents.default import Agent, ChatAgent
from llm_gent.bus.transport import ZMQCoordinatorBus
from llm_gent.core import Role
from llm_gent.core.agent import AskStep, ChatAnswer, OnAskStep
from llm_gent.flow import Factory as FlowFactory
from llm_gent.flow import FlowRunner, verb
from llm_gent.hub import AgentEntry, Hub, HubConfig
from llm_gent.platform import Factory as PlatformFactory
from llm_gent.platform import Platform, PlatformService, PlatformServiceConfig, RunningPlatform

from ._zmq import holds, send_until


# A deadlock fails its test, by ending the test process: a stuck thread could not be ended
pytestmark = [pytest.mark.integration, pytest.mark.timeout(60, method="thread")]

#: Seconds until what hangs fails its test.
LIMIT = 10.0

ANY_PORT = 0  # the system picks one: no other program is to connect


class _Fails(Agent):
    """Completes a cycle at the start of each run, which fails on what comes on ``failure``."""

    def __init__(self, lg: Logger, platform: Platform, config: DotDict, **parts: Any) -> None:
        super().__init__(lg, platform, config, **parts)
        self.failure: Chan[Exception] = Chan(1)

    def run(self) -> None:
        self._count_cycle()
        raise self.failure.recv(stop=this_task().stop)


class _Factory(AgentFactory):
    """Builds agents that need no model."""

    agent_class = _Fails

    def build(self, name: str = "a", **config: Any) -> _Fails:
        """Agent ``name``, not started yet."""
        return self.from_config({"identity": {"name": name}, **config})  # type: ignore[return-value]


class _HeldUp(_Fails, ChatAgent):
    """As ``_Fails``; each ask of it goes on until ``go`` is set."""

    def __init__(self, lg: Logger, platform: Platform, config: DotDict, **parts: Any) -> None:
        super().__init__(lg, platform, config, **parts)
        self.asked, self.go = threading.Event(), threading.Event()

    def ask(
        self, question: str, session: str | None = None, *, on_step: OnAskStep | None = None
    ) -> ChatAnswer:
        self.asked.set()
        assert self.go.wait(3 * LIMIT)
        return ChatAnswer(True, question, session=self.session("s"))


class _HeldUpFactory(_Factory):
    """Builds agents whose asks are held up."""

    agent_class = _HeldUp


class _TellsItsModel(ChatAgent):
    """Answers with its process and the model that its platform's settings name."""

    def ask(
        self, question: str, session: str | None = None, *, on_step: OnAskStep | None = None
    ) -> ChatAnswer:
        model = self.platform.config.llm["backends"]["local"]["model"]
        return ChatAnswer(True, f"{os.getpid()} {model}", session=self.session("s"))


class Factory(AgentFactory):
    """Makes this module one that an agent's config can name."""

    agent_class = _TellsItsModel


def _config(port: int = ANY_PORT) -> PlatformServiceConfig:
    """Settings for a hub on ``port``, without a shutdown grace."""
    return PlatformServiceConfig(hub=HubConfig(router_port=port, shutdown_grace_secs=0.0))


@pytest.fixture
def runtime(test_logger):
    """The program's one runtime."""
    with Runtime(test_logger) as rt:
        yield rt


@pytest.fixture
def services(runtime):
    """The program's services."""
    return Services.start(runtime)


@pytest.fixture
def service(services, test_logger):
    """A platform service that runs."""
    service = PlatformService(test_logger, _config(), PlatformFactory(test_logger))
    services.spawn(service).wait_ready()
    yield service
    service.stop()


@pytest.fixture
def factory(service):
    """Builds agents on the service's platform."""
    return _Factory(service.platform)


def _fail(
    service: PlatformService,
    agent: _Fails,
    next_run: Callable[[Services, ServiceTask], ServiceTask],
) -> ServiceTask:
    """Have the run of ``agent`` fail; its next one, which may not be ready yet."""
    services = service.hub._services
    failed = services.current(agent.name, timeout=LIMIT)
    agent.failure.send(RuntimeError("asked to"), timeout=LIMIT)
    return next_run(services, failed)


def _until(check: Callable[[], bool]) -> None:
    """Wait until ``check`` holds."""
    send_until(lambda: None, holds(check))


class TestSpawn:
    @pytest.fixture
    def runtime(self, test_logger):
        """One that gives up an ask held up in a failed run after less than a second, not three."""
        with Runtime(test_logger, RuntimeConfig(stop_timeout=0.5)) as rt:
            yield rt

    def test_an_agent_that_a_factory_has_started_is_asked_by_name(self, service, monkeypatch):
        """Its stop there tells the factory, which leaves it alone from then on."""

        def ask(
            agent: Any, question: str, session: str | None = None, *, on_step: OnAskStep | None
        ) -> ChatAnswer:
            on_step(AskStep("thinking", {}))
            return ChatAnswer(True, f"{agent.name}: {question}", session=agent.session("s"))

        factory = AgentFactory(service.platform)
        agent = factory.create("You are a writer.", name="writer")
        monkeypatch.setattr(type(agent), "ask", ask)

        entry = service.spawn(agent)

        assert service.hub.registry.get("writer") is entry
        *steps, answer = service.hub.ask_stream("writer", "hello", timeout=LIMIT)
        assert (steps, answer.response) == ([AskStep("thinking", {})], "writer: hello")
        service.hub.stop_agent("writer")
        assert (agent._started, factory._agents) == (False, {})

    def test_a_restart_runs_the_same_agent_as_new(self, service, factory, next_run):
        """What its last run had it tell the hub is over, and its cycles count from 0."""
        agent = factory.build()
        entry = service.spawn(agent)
        _until(lambda: entry.stats.ticks == 1)

        for restart in (1, 2):
            _fail(service, agent, next_run).wait_ready(LIMIT)

            _until(lambda count=restart + 1: agent.cycle_count == count)
            _until(lambda: entry.stats.ticks == 1)
            assert entry.restart_count == restart
        assert len(agent._cycle_listeners) == 1

    def test_a_function_builds_an_agent_for_each_run(self, service, factory, next_run):
        built: list[_Fails] = []

        def build() -> _Fails:
            built.append(factory.build())
            return built[-1]

        entry: AgentEntry = service.spawn(build)
        assert [agent._started for agent in built] == [True]

        _fail(service, built[0], next_run).wait_ready(LIMIT)

        assert [agent._started for agent in built] == [False, True]
        assert entry.restart_count == 1

    def test_one_built_for_each_run_is_back_while_an_ask_of_its_last_run_goes_on(
        self, service, next_run
    ):
        """That ask is in the agent of its run, not in the new one."""
        factory = _HeldUpFactory(service.platform)
        built: list[Any] = []

        def build() -> _Fails:
            built.append(factory.build())
            return built[-1]

        service.spawn(build)
        with ThreadPoolExecutor(1) as pool:
            pool.submit(service.hub.ask, "a", "hello", timeout=LIMIT)
            try:
                assert built[0].asked.wait(LIMIT)
                _fail(service, built[0], next_run).wait_ready(LIMIT)

                built[1].go.set()
                assert service.hub.ask("a", "again", timeout=LIMIT).response == "again"
            finally:
                built[0].go.set()

    @pytest.fixture
    def waits(self, service, monkeypatch) -> threading.Event:
        """Set once the hub tells that a restart waits for the agent's last ask."""
        waits = threading.Event()

        def warn(message: str, **_: Any) -> None:
            if message.startswith("agent still at work"):
                waits.set()

        monkeypatch.setattr(service.hub._lg, "warning", warn)
        return waits

    def test_a_stop_ends_the_wait_of_a_restart_for_the_last_ask(self, service, waits, next_run):
        """Left waiting, it would start the agent after the stop."""
        agent, stops = _HeldUpFactory(service.platform).build(), []
        agent.on_stop(lambda: stops.append(agent))
        service.spawn(agent)
        with ThreadPoolExecutor(2) as pool:
            pool.submit(service.hub.ask, "a", "hello", timeout=LIMIT)
            try:
                assert agent.asked.wait(LIMIT)
                _fail(service, agent, next_run)
                assert waits.wait(LIMIT)

                pool.submit(service.hub.stop_agent, "a").result(LIMIT)
            finally:
                agent.go.set()

        send_until(lambda: None, holds(lambda: self._is_spawned(service, agent)))
        assert (len(stops), agent._started) == (1, True)

    def test_the_same_one_is_back_once_an_ask_of_its_last_run_has_ended(
        self, service, waits, next_run
    ):
        """Its restart waits for that: a refused one would be tried again, and use up another."""
        agent = _HeldUpFactory(service.platform).build()
        entry = service.spawn(agent)
        with ThreadPoolExecutor(1) as pool:
            pool.submit(service.hub.ask, "a", "hello", timeout=LIMIT)
            try:
                assert agent.asked.wait(LIMIT)
                _fail(service, agent, next_run)
                assert waits.wait(LIMIT)
                assert agent.cycle_count == 1
            finally:
                agent.go.set()

        _until(lambda: agent.cycle_count == 2)
        assert service.hub.ask("a", "again", timeout=LIMIT).response == "again"
        assert entry.restart_count == 1

    def test_a_function_that_returns_an_agent_at_work_is_refused_and_the_agent_kept(
        self, service, factory
    ):
        agent = factory.build()
        entry = service.spawn(agent)

        with pytest.raises(ValueError, match="agent name a is taken"):
            service.spawn(lambda: agent)

        assert (service.hub.registry.get("a"), agent._started) == (entry, True)

    @pytest.mark.parametrize("as_function", [False, True])
    def test_one_whose_last_run_goes_on_is_refused_until_that_has_ended(
        self, service, factory, as_function
    ):
        """That run would stop the agent under the next, and both be in its ``run()`` until then."""
        service.hub._config.stop_timeout = 0.05
        agent, running, go, ended = factory.build(), *(threading.Event() for _ in range(3))

        def run() -> None:
            running.set()
            assert go.wait(LIMIT)

        agent.run = run
        service.spawn(agent)
        assert running.wait(LIMIT)
        service.hub.stop_agent("a")

        try:
            with pytest.raises(NotReadyError) as refused:
                service.spawn((lambda: agent) if as_function else agent)
            assert "agent a has a run that has not ended" in str(refused.value.__cause__)
            assert (service.hub.registry.get("a"), agent._started) == (None, True)
        finally:
            agent.on_stop(ended.set)
            go.set()
        assert ended.wait(LIMIT)

        del agent.run
        send_until(lambda: None, holds(lambda: self._is_spawned(service, agent)))
        _until(lambda: service.hub.registry.get("a").stats.ticks == 1)
        assert agent._started

    @pytest.mark.parametrize(
        ("work", "config"), [("ask", {}), ("run_once", {"schedule": {"interval": 3600}})]
    )
    def test_one_whose_last_ask_or_cycle_goes_on_is_refused_too(self, service, work, config):
        """Each is done by its run alone: the next run's would be in the agent beside it."""
        service.hub._config.stop_timeout = 0.05
        agent = Factory(service.platform).from_config({"identity": {"name": "a"}, **config})
        working, go = threading.Event(), threading.Event()

        def hold(*args: Any, **kwargs: Any) -> None:
            working.set()
            assert go.wait(LIMIT)

        setattr(agent, work, hold)
        service.spawn(agent)
        with ThreadPoolExecutor(1) as pool:
            if work == "ask":
                pool.submit(service.hub.ask, "a", "hello", timeout=LIMIT)
            assert working.wait(LIMIT)
            service.hub.stop_agent("a")
            try:
                with pytest.raises(NotReadyError) as refused:
                    service.spawn(agent)
                assert "agent a has a run that has not ended" in str(refused.value.__cause__)
            finally:
                go.set()

        send_until(lambda: None, holds(lambda: self._is_spawned(service, agent)))
        assert agent._started

    @staticmethod
    def _is_spawned(service: PlatformService, agent: Agent) -> bool:
        """Spawn ``agent``; False if its last run has still to end."""
        try:
            service.spawn(agent)
        except NotReadyError:
            return False
        return True

    def test_one_that_ends_leaves_the_others_what_they_share(self, service, factory):
        for name in ("a", "b"):
            service.spawn(factory.build(name))

        service.hub.stop_agent("a")

        assert not service.platform._closed
        assert service.hub.registry.get("b").is_alive()

    def test_its_config_may_have_a_schedule_and_a_mailbox(self, service, factory):
        agent = factory.build(schedule={"interval": 3600}, mailbox={"capacity": 3})

        entry = service.spawn(agent)

        assert entry.run._client.config.capacity == 3


@pytest.fixture
def ended(monkeypatch) -> list[str]:
    """What has ended, in order: the hub, the bus, the platform, and an agent that adds itself."""
    ended: list[str] = []
    end_hub, end_bus, close = Hub.finalize, ZMQCoordinatorBus.finalize, Platform.close

    def finalize_hub(hub: Hub) -> None:
        end_hub(hub)
        ended.append("hub")

    async def finalize(bus: ZMQCoordinatorBus) -> None:
        await end_bus(bus)
        ended.append("bus")

    def close_platform(platform: Platform) -> None:
        close(platform)
        ended.append("platform")

    monkeypatch.setattr(Hub, "finalize", finalize_hub)
    monkeypatch.setattr(ZMQCoordinatorBus, "finalize", finalize)
    monkeypatch.setattr(Platform, "close", close_platform)
    return ended


class TestStop:
    @pytest.mark.parametrize("how", ["its stop", "the runtime's end", "its removal"])
    def test_the_agents_end_first_then_what_they_use(self, runtime, service, factory, ended, how):
        agent = factory.build()
        agent.on_stop(lambda: ended.append("agent"))
        service.spawn(agent)

        if how == "its stop":
            service.stop()
        elif how == "the runtime's end":
            runtime.cancel().join()
        else:
            service.retire()
            _until(lambda: "platform" in ended)

        assert ended == ["agent", "hub", "bus", "platform"]

    def test_it_waits_for_an_agent_at_work(self, service, factory):
        agent, working, stopped = factory.build(), threading.Event(), threading.Event()

        def run() -> None:
            working.set()
            this_task().stop.wait()
            assert not service.platform._closed
            stopped.set()

        agent.run = run
        service.spawn(agent)
        assert working.wait(LIMIT)

        service.stop()

        assert stopped.is_set()

    def test_it_has_ended_for_good(self, service, factory):
        agent = factory.build()
        service.spawn(agent)

        service.stop()
        service.stop()  # does nothing

        for use in (lambda: service.platform, lambda: service.hub, lambda: service.spawn(agent)):
            with pytest.raises(RuntimeError, match="not running"):
                use()


class TestStopDuringTheStart:
    """It fails the start, and returns once nothing is open."""

    @pytest.fixture
    def opened(self, monkeypatch) -> list[Platform]:
        """The platforms that are open."""
        opened: list[Platform] = []
        build, close = PlatformFactory._build, Platform.close

        def open_platform(factory: PlatformFactory, *args: Any) -> Platform:
            opened.append(build(factory, *args))
            return opened[-1]

        def close_platform(platform: Platform) -> None:
            close(platform)
            opened.remove(platform)

        monkeypatch.setattr(PlatformFactory, "_build", open_platform)
        monkeypatch.setattr(Platform, "close", close_platform)
        return opened

    @pytest.fixture
    def sockets(self, monkeypatch) -> Generator[list[zmq.Socket]]:
        """The sockets the buses have bound; none is left open, which would block a collection."""
        sockets: list[zmq.Socket] = []
        bind = ZMQCoordinatorBus.bind

        def bind_and_note(bus: ZMQCoordinatorBus) -> None:
            bind(bus)
            sockets.append(bus._open_socket)

        monkeypatch.setattr(ZMQCoordinatorBus, "bind", bind_and_note)
        yield sockets
        for sock in sockets:
            sock.context.destroy(linger=0)

    def test_as_the_platform_is_opened(self, services, test_logger, opened, monkeypatch):
        opening, go = threading.Event(), threading.Event()
        build = PlatformFactory._build

        def open_slowly(factory: PlatformFactory, *args: Any) -> Platform:
            opening.set()
            assert go.wait(LIMIT)
            return build(factory, *args)

        monkeypatch.setattr(PlatformFactory, "_build", open_slowly)
        service = PlatformService(test_logger, _config(), PlatformFactory(test_logger))
        task = services.spawn(service)
        assert opening.wait(LIMIT)

        with ThreadPoolExecutor(1) as threads:
            stop = threads.submit(service.stop)
            _until(lambda: stop.done() or service.stopping.is_set())
            go.set()
            stop.result(LIMIT)

        assert opened == []
        with pytest.raises(NotReadyError):
            task.wait_ready(LIMIT)

    def test_before_its_run_has_begun(self, services, test_logger, opened):
        service = PlatformService(test_logger, _config(), PlatformFactory(test_logger))

        service.stop()

        with pytest.raises(NotReadyError):
            services.spawn(service).wait_ready(LIMIT)
        assert opened == []

    def test_by_a_cancel_once_the_port_is_bound(
        self, services, test_logger, opened, sockets, monkeypatch
    ):
        """The bus, which closes its port at its end, has not begun to run by then."""
        bind = ZMQCoordinatorBus.bind

        def bind_and_cancel(bus: ZMQCoordinatorBus) -> None:
            bind(bus)
            services.cancel()

        monkeypatch.setattr(ZMQCoordinatorBus, "bind", bind_and_cancel)
        service = PlatformService(test_logger, _config(), PlatformFactory(test_logger))

        with pytest.raises(NotReadyError):
            services.spawn(service).wait_ready(LIMIT)

        assert services.join(LIMIT)
        [sock] = sockets
        assert (sock.closed, sock.context.closed) == (True, True)
        assert opened == []


@pytest.mark.parametrize("name", ["hub-bus", "hub"])
def test_it_fails_once_its_bus_or_hub_has_ended(services, service, factory, name):
    """Its agents are stopped, and a restart policy or whoever waits for it sees it."""
    agent, stopped = factory.build(), threading.Event()
    agent.on_stop(stopped.set)
    service.spawn(agent)
    run = services.current(service.name, timeout=LIMIT)  # first: there is none once it has ended

    service._opened.services.remove(name)

    with pytest.raises(RuntimeError, match=f"{name} has ended"):
        run.wait(LIMIT)
    assert stopped.is_set()
    with pytest.raises(RuntimeError, match="not running"):
        service.hub.ask("a", "hi", timeout=LIMIT)


def test_a_port_in_use_fails_the_start_and_leaves_nothing_open(runtime, test_logger, monkeypatch):
    closed: list[Platform] = []
    monkeypatch.setattr(Platform, "close", lambda platform: closed.append(platform))
    services = Services.start(runtime)
    with socket.create_server(("", 0)) as taken:
        config, platforms = _config(taken.getsockname()[1]), PlatformFactory(test_logger)
        service = PlatformService(test_logger, config, platforms)

        with pytest.raises(NotReadyError) as failed:
            services.spawn(service).wait_ready()

    assert "Address already in use" in str(failed.value.__cause__)
    assert len(closed) == 1
    assert services.tasks == ()


def test_an_agent_in_a_process_of_its_own_opens_a_platform_from_the_settings(runtime, test_logger):
    config = _config()
    config.llm = {"backends": {"local": {"model": "mine"}}}
    service = PlatformService(test_logger, config, PlatformFactory(test_logger))
    Services.start(runtime).spawn(service).wait_ready()

    service.hub.start_agent("a", DotDict({"identity": {"name": "a"}, "module": __name__}))
    pid, model = service.hub.ask("a", "hi", timeout=LIMIT).response.split()
    service.stop()

    assert (int(pid) != os.getpid(), model) == (True, "mine")


class TestCreate:
    """The factory's ``create()`` gives a platform that runs, with its hub, until it is closed."""

    #: Of the hub: on any port, without a shutdown grace.
    SETTINGS: ClassVar[dict[str, Any]] = _config().model_dump(include={"hub"})

    @pytest.fixture
    def platforms(self, test_logger) -> PlatformFactory:
        """A factory of platforms whose model says hello."""
        hello = ChatResponse(content="Hello!")
        client = LLMClientFactory(test_logger).scripted(lambda _request: hello)
        return PlatformFactory(test_logger).with_llm(client)

    @staticmethod
    def _spawn(platform: RunningPlatform, ended: list[str]) -> None:
        """Start agent "writer", which adds "agent" to ``ended`` once it has stopped."""
        agent = AgentFactory(platform).create("You are a writer.", name="writer")
        agent.on_stop(lambda: ended.append("agent"))
        platform.spawn(agent)

    def test_its_block_ends_all_of_it(self, platforms, ended):
        """An agent built on it is one its hub takes, with the model the factory was given."""
        with platforms.create(self.SETTINGS) as platform:
            self._spawn(platform, ended)
            assert platform.hub.ask("writer", "Hi!", timeout=LIMIT).response == "Hello!"

        assert ended == ["agent", "hub", "bus", "platform"]
        assert not platform.running
        with pytest.raises(RuntimeError, match="not running"):
            platform.hub.ask("writer", "Hi!", timeout=LIMIT)

    def test_an_async_block_ends_all_of_it(self, platforms, ended):
        """A client that the platform owns has a side per event loop, which only that can close."""
        client = MagicMock()

        async def main() -> None:
            loop = asyncio.get_running_loop()

            async def aclose() -> None:
                assert asyncio.get_running_loop() is loop
                ended.append("client")

            client.aclose = aclose
            async with await asyncio.to_thread(platforms.create, self.SETTINGS) as platform:
                platform._owned.append(client)
                await asyncio.to_thread(self._spawn, platform, ended)

        asyncio.run(main())

        assert ended == ["agent", "hub", "bus", "platform", "client"]
        client.close.assert_called_once_with()

    def test_a_flow_runs_on_it(self, platforms, test_logger):
        @verb(role=Role(name="any"))
        async def has_a_bus(ctx: Any) -> bool:
            return ctx.traits.has(BusTrait)

        async def main() -> bool:
            flow = FlowFactory(test_logger).create().call(has_a_bus)
            return await FlowRunner(test_logger, platform=platform).start(flow)

        with platforms.create(self.SETTINGS) as platform:
            assert asyncio.run(main())

    @pytest.fixture
    def made(self, monkeypatch) -> list[Runtime]:
        """The runtimes that platforms have made for themselves."""
        made: list[Runtime] = []

        def make(lg: Logger) -> Runtime:
            made.append(Runtime(lg))
            return made[-1]

        monkeypatch.setattr("llm_gent.platform.service.Runtime", make)
        return made

    def test_a_runtime_given_to_it_runs_on(self, platforms, runtime, ended, made):
        with platforms.create(self.SETTINGS, runtime):
            pass

        assert ended == ["hub", "bus", "platform"]
        assert runtime.spawn(lambda: "runs").wait(LIMIT) == "runs"
        assert made == []

    def test_one_of_its_own_ends_with_it(self, platforms, made):
        with platforms.create(self.SETTINGS):
            [own] = made
            assert own.spawn(lambda: "runs").wait(LIMIT) == "runs"

        with pytest.raises(NotRunningError):
            own.spawn(print)

    def test_an_event_loops_thread_is_refused(self, platforms, made):
        """Before anything is open: the runtime could not be ended there either."""

        async def main() -> None:
            platforms.create(self.SETTINGS)

        with pytest.raises(RuntimeError, match=r"asyncio\.to_thread"):
            asyncio.run(main())
        assert made == []

    def test_its_close_on_an_event_loops_thread_is_refused(self, platforms, ended, made):
        """Before anything has ended, so that it can still be closed the other way."""

        async def main() -> None:
            platform = await asyncio.to_thread(platforms.create, self.SETTINGS)
            with pytest.raises(RuntimeError, match="aclose"):
                platform.close()
            assert (platform.running, ended) == (True, [])
            await platform.aclose()

        asyncio.run(main())

        assert ended == ["hub", "bus", "platform"]
        [runtime] = made
        with pytest.raises(NotRunningError):
            runtime.spawn(print)

    def test_a_start_that_fails_raises_what_it_failed_with(self, platforms, ended, made):
        with (
            socket.create_server(("", 0)) as taken,
            pytest.raises(zmq.ZMQError, match="Address already in use"),
        ):
            platforms.create(_config(taken.getsockname()[1]))

        assert ended == ["platform"]
        with pytest.raises(NotRunningError):
            made[0].spawn(print)

    @pytest.fixture
    def interruptible(self) -> Generator[None]:
        """SIGINT raises KeyboardInterrupt, also in a shell's background job, which ignores it."""
        before = signal.signal(signal.SIGINT, signal.default_int_handler)
        yield
        signal.signal(signal.SIGINT, before)

    @pytest.mark.usefixtures("interruptible")
    def test_an_interrupt_of_the_start_leaves_nothing_open(self, platforms, ended, monkeypatch):
        told: list[bool] = []

        def interrupted(_bus: ZMQCoordinatorBus) -> None:
            _thread.interrupt_main()  # as SIGINT does
            told.append(this_task().stop.wait(LIMIT))
            raise StoppedError

        monkeypatch.setattr(ZMQCoordinatorBus, "bind", interrupted)

        with pytest.raises(KeyboardInterrupt):
            platforms.create(self.SETTINGS)
        assert (told, ended) == ([True], ["platform"])

    @pytest.mark.usefixtures("interruptible")
    def test_an_interrupt_of_its_end_gives_up_the_agents_and_closes_the_rest(
        self, platforms, ended
    ):
        """An agent has 30 s to end: given them all the same, this one ends by itself."""
        platform = platforms.create(self.SETTINGS)
        agent = AgentFactory(platform).create("You are a writer.", name="writer")
        running, go = threading.Event(), threading.Event()

        def run() -> None:
            running.set()
            assert this_task().stop.wait(LIMIT)
            _thread.interrupt_main()  # as SIGINT does
            if not go.wait(LIMIT):
                ended.append("agent")

        agent.run = run
        platform.spawn(agent)
        assert running.wait(LIMIT)

        try:
            with pytest.raises(KeyboardInterrupt):
                platform.close()
            assert (platform.running, ended) == (False, ["hub", "bus", "platform"])
        finally:
            go.set()

    def test_its_block_raises_what_it_has_failed_with(self, platforms):
        """In place of an error in the block: that comes from the failure, as a rule."""
        with (
            pytest.raises(RuntimeError, match="hub-bus has ended"),
            platforms.create(self.SETTINGS) as platform,
        ):
            self._end_the_bus(platform)
            platform.hub.ask("writer", "Hi!", timeout=LIMIT)

    def test_an_interrupt_in_its_block_goes_on(self, platforms):
        with (
            pytest.raises(KeyboardInterrupt),
            platforms.create(self.SETTINGS) as platform,
        ):
            self._end_the_bus(platform)
            raise KeyboardInterrupt

    @staticmethod
    def _end_the_bus(platform: RunningPlatform) -> None:
        """End the bus, as a failure of it does; returns once all has ended."""
        platform._service._opened.services.remove("hub-bus")
        _until(lambda: not platform.running)

    def test_its_bus_is_that_of_its_hub(self, platforms, test_logger):
        """One of another hub would take its agents there, unknown to its own."""
        platforms = platforms.with_bus(MagicMock())

        with pytest.raises(ValueError, match="with_bus"):
            platforms.create(self.SETTINGS)
        with pytest.raises(ValueError, match="with_bus"):
            PlatformService(test_logger, _config(), platforms)


def test_an_agent_with_a_bus_trait_reaches_the_others(service, factory):
    """The platform's agents use the bus of the service; this b says itself that it cannot chat."""
    asking = factory.build("a", bus={})
    for agent in (asking, factory.build("b", bus={})):
        service.spawn(agent)

    with pytest.raises(RuntimeError, match="agent b has no chat"):
        asking.require(BusTrait).ask("b", "hi", timeout=LIMIT)

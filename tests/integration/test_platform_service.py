# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A program with a PlatformService: its agents, what they share, and the end of it all."""

import os
import socket
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from appinfra import DotDict
from appinfra.log import Logger
from appinfra.runtime import Chan, Runtime, this_task
from appinfra.service import NotReadyError, Services

from llm_gent import AgentFactory, BusTrait, Platform, PlatformService, PlatformServiceConfig
from llm_gent.agents.default import Agent, ChatAgent
from llm_gent.bus.transport import ZMQCoordinatorBus
from llm_gent.core.agent import AskStep, ChatAnswer, OnAskStep
from llm_gent.core.platform import Factory as PlatformFactory
from llm_gent.hub import AgentEntry, Hub, HubConfig

from ._zmq import holds, send_until


# A deadlock fails its test, by ending the test process: a stuck thread could not be ended
pytestmark = [pytest.mark.integration, pytest.mark.timeout(60, method="thread")]

#: Seconds until what hangs fails its test.
LIMIT = 10.0

ANY_PORT = 0  # the system picks one: no other program is to connect


class _Fails(Agent):
    """Completes a cycle at the start of each run, which fails on what comes on ``failure``."""

    def __init__(self, lg: Logger, platform: Platform, config: DotDict) -> None:
        super().__init__(lg, platform, config)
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
    service = PlatformService(test_logger, _config())
    services.spawn(service).wait_ready()
    yield service
    service.stop()


@pytest.fixture
def factory(service):
    """Builds agents on the service's platform."""
    return _Factory(service.platform)


def _fail(service: PlatformService, agent: _Fails) -> None:
    """Have the run of ``agent`` fail; returns once its next one can be asked."""
    services = service.hub._services
    failed = services.current(agent.name, timeout=LIMIT)
    agent.failure.send(RuntimeError("asked to"), timeout=LIMIT)
    services.current(agent.name, after=failed, timeout=LIMIT).wait_ready(LIMIT)


def _until(check: Callable[[], bool]) -> None:
    """Wait until ``check`` holds."""
    send_until(lambda: None, holds(check))


class TestSpawn:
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

    def test_a_restart_runs_the_same_agent_as_new(self, service, factory):
        """What its last run had it tell the hub is over, and its cycles count from 0."""
        agent = factory.build()
        entry = service.spawn(agent)
        _until(lambda: entry.stats.ticks == 1)

        for restart in (1, 2):
            _fail(service, agent)

            _until(lambda count=restart + 1: agent.cycle_count == count)
            _until(lambda: entry.stats.ticks == 1)
            assert entry.restart_count == restart
        assert len(agent._cycle_listeners) == 1

    def test_a_function_builds_an_agent_for_each_run(self, service, factory):
        built: list[_Fails] = []

        def build() -> _Fails:
            built.append(factory.build())
            return built[-1]

        entry: AgentEntry = service.spawn(build)
        assert [agent._started for agent in built] == [True]

        _fail(service, built[0])

        assert [agent._started for agent in built] == [False, True]
        assert entry.restart_count == 1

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


class TestStop:
    @pytest.fixture
    def ended(self, monkeypatch) -> list[str]:
        """What has ended, in order: the agent, the hub, the bus, the platform."""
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
        from_config, close = PlatformFactory.from_config, Platform.close

        def open_platform(factory: PlatformFactory, config: Any) -> Platform:
            opened.append(from_config(factory, config))
            return opened[-1]

        def close_platform(platform: Platform) -> None:
            close(platform)
            opened.remove(platform)

        monkeypatch.setattr(PlatformFactory, "from_config", open_platform)
        monkeypatch.setattr(Platform, "close", close_platform)
        return opened

    def test_as_the_platform_is_opened(self, services, test_logger, opened, monkeypatch):
        opening, go = threading.Event(), threading.Event()
        from_config = PlatformFactory.from_config

        def open_slowly(factory: PlatformFactory, config: Any) -> Platform:
            opening.set()
            assert go.wait(LIMIT)
            return from_config(factory, config)

        monkeypatch.setattr(PlatformFactory, "from_config", open_slowly)
        service = PlatformService(test_logger, _config())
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
        service = PlatformService(test_logger, _config())

        service.stop()

        with pytest.raises(NotReadyError):
            services.spawn(service).wait_ready(LIMIT)
        assert opened == []


@pytest.mark.parametrize("name", ["hub-bus", "hub"])
def test_it_fails_once_its_bus_or_hub_has_ended(services, service, factory, name):
    """Its agents are stopped, and a restart policy or whoever waits for it sees it."""
    agent, stopped = factory.build(), threading.Event()
    agent.on_stop(stopped.set)
    service.spawn(agent)

    service._opened.services.remove(name)

    with pytest.raises(RuntimeError, match=f"{name} has ended"):
        services.current(service.name, timeout=LIMIT).wait(LIMIT)
    assert stopped.is_set()
    with pytest.raises(RuntimeError, match="not running"):
        service.hub.ask("a", "hi", timeout=LIMIT)


def test_a_port_in_use_fails_the_start_and_leaves_nothing_open(runtime, test_logger, monkeypatch):
    closed: list[Platform] = []
    monkeypatch.setattr(Platform, "close", lambda platform: closed.append(platform))
    services = Services.start(runtime)
    with socket.create_server(("", 0)) as taken:
        service = PlatformService(test_logger, _config(taken.getsockname()[1]))

        with pytest.raises(NotReadyError) as failed:
            services.spawn(service).wait_ready()

    assert "Address already in use" in str(failed.value.__cause__)
    assert len(closed) == 1
    assert services.tasks == ()


def test_an_agent_in_a_process_of_its_own_opens_a_platform_from_the_settings(runtime, test_logger):
    config = _config()
    config.llm = {"backends": {"local": {"model": "mine"}}}
    service = PlatformService(test_logger, config)
    Services.start(runtime).spawn(service).wait_ready()

    service.hub.start_agent("a", DotDict({"identity": {"name": "a"}, "module": __name__}))
    pid, model = service.hub.ask("a", "hi", timeout=LIMIT).response.split()
    service.stop()

    assert (int(pid) != os.getpid(), model) == (True, "mine")


def test_an_agent_with_a_bus_trait_reaches_the_others(service, factory):
    """The platform's agents use the bus of the service; this b says itself that it cannot chat."""
    asking = factory.build("a", bus={})
    for agent in (asking, factory.build("b", bus={})):
        service.spawn(agent)

    with pytest.raises(RuntimeError, match="agent b has no chat"):
        asking.require(BusTrait).ask("b", "hi", timeout=LIMIT)

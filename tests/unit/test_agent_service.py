# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for AgentService (runtime/service.py)."""

from __future__ import annotations

import asyncio
import math
import types
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from appinfra import DotDict
from appinfra.runtime import FlatTimeout, StoppedError, StopSignal, Target
from appinfra.service import DuplicateServiceError

from llm_gent.core.errors import ConfigError
from llm_gent.core.traits import BusTrait
from llm_gent.mailbox import Config as MailboxConfig
from llm_gent.platform import Config as PlatformConfig
from llm_gent.runtime.service import (
    AgentService,
    BuiltAgentService,
    OwnPlatform,
    mailbox_config_of,
    spawn_agent,
    stop_agent,
    target_of,
)


pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def task_lg():
    """The logger of the task a run is in: setup() takes it, as from a running service's task.

    The task calls a function where it is, not on a thread.
    """

    async def call(fn: Callable[..., Any], *args: Any) -> Any:
        return fn(*args)

    with patch("llm_gent.runtime.service.this_task") as this_task:
        this_task.return_value.call = call
        yield this_task.return_value.lg


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def lg():
    return MagicMock()


@pytest.fixture
def config():
    return DotDict({})


@pytest.fixture
def platform():
    """The platform of the hub's program."""
    return MagicMock()


@pytest.fixture
def given(platform):
    """What the hub gives the service: its platform, and how to reach the agent."""
    return {"platform": platform, "runs": MagicMock(), "mailbox_config": MagicMock()}


def _named(agent: MagicMock, service: AgentService) -> MagicMock:
    """``agent``, with the name its service knows it by."""
    agent.name = service.name
    return agent


@pytest.fixture
def service(lg, config, given):
    svc = AgentService(lg=lg, agent_name="test-agent", config=config, **given)
    svc.stopping = StopSignal()  # as the runtime sets it before setup()
    return svc


# =============================================================================
# __init__
# =============================================================================


class TestInit:
    def test_stores_all_args(self, lg, given):
        cfg = DotDict({"key": "val"})
        svc = AgentService(
            lg=lg,
            agent_name="my-agent",
            config=cfg,
            **given,
            variables={"v": "1"},
            factory_module="my.module",
        )
        assert svc._agent_name == "my-agent"
        assert svc._config is cfg
        assert svc._platform is given["platform"]
        assert (svc._runs, svc._mailbox_config) == (given["runs"], given["mailbox_config"])
        assert svc._variables == {"v": "1"}
        assert svc._factory_module == "my.module"

    def test_defaults(self, service):
        assert service._runner is None
        assert service._variables == {}
        assert service._factory_module == "llm_gent.agents.default"


# =============================================================================
# name property
# =============================================================================


class TestName:
    def test_returns_agent_name(self, service):
        assert service.name == "test-agent"


# =============================================================================
# setup()
# =============================================================================


class TestSetup:
    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    def test_creates_factory_agent_runner(self, mock_load_factory, mock_runner_cls, service):
        mock_factory = MagicMock()
        mock_agent = _named(MagicMock(), service)
        mock_factory.from_config.return_value = mock_agent
        mock_load_factory.return_value = mock_factory

        asyncio.run(service.setup())

        assert mock_runner_cls.call_args.kwargs["lg"] is service._lg
        mock_load_factory.assert_called_once_with(service._platform)
        mock_factory.from_config.assert_called_once_with(
            service._config, variables=service._variables
        )
        mock_agent.start.assert_called_once()
        mock_runner_cls.assert_called_once()
        assert service._runner is mock_runner_cls.return_value

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    def test_logs_with_its_tasks_logger(self, mock_load_factory, mock_runner_cls, service, task_lg):
        """In a process of its own, only the task's logger reaches the parent's handlers."""
        _named(mock_load_factory.return_value.from_config.return_value, service)

        asyncio.run(service.setup())

        assert service.lg is task_lg
        assert mock_runner_cls.call_args.kwargs["lg"] is task_lg

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    def test_the_runner_gets_the_service_it_runs_in(
        self, mock_load_factory, mock_runner_cls, service
    ):
        """It stops on the service's signal, and ends the service on a shutdown."""
        _named(mock_load_factory.return_value.from_config.return_value, service)

        asyncio.run(service.setup())

        given = mock_runner_cls.call_args.kwargs
        assert given["service"] is service
        assert given["runs"] is service._runs
        assert given["mailbox_config"] is service._mailbox_config

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    def test_failed_runner_build_stops_agent(self, mock_load_factory, mock_runner_cls, service):
        order = MagicMock()
        mock_load_factory.return_value.from_config.return_value = _named(order.agent, service)
        mock_runner_cls.side_effect = RuntimeError("bad runner")

        with pytest.raises(RuntimeError, match="bad runner"):
            asyncio.run(service.setup())

        assert [c[0] for c in order.mock_calls] == ["agent.start", "agent.stop"]
        assert service._runner is None

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    def test_an_agent_stopped_as_it_is_made_is_not_started(
        self, mock_load_factory, mock_runner_cls, service
    ):
        """That may take longer than the stop waits, which has returned by then."""
        agent = _named(MagicMock(), service)

        def make(*_: Any, **__: Any) -> Any:
            service.stopping.set()
            return agent

        mock_load_factory.return_value.from_config.side_effect = make

        with pytest.raises(StoppedError, match="agent test-agent was stopped as it started"):
            asyncio.run(service.setup())

        agent.start.assert_not_called()
        mock_runner_cls.assert_not_called()

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    def test_setup_connects_the_runner_so_ready_means_it_can_be_asked(
        self, mock_load_factory, mock_runner_cls, service
    ):
        _named(mock_load_factory.return_value.from_config.return_value, service)

        asyncio.run(service.setup())

        mock_runner_cls.return_value.connect.assert_called_once_with()

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    def test_a_failed_connect_disconnects_and_stops_the_agent(
        self, mock_load_factory, mock_runner_cls, service
    ):
        """No finalize() follows a failed setup(): it undoes what it did."""
        order = MagicMock()
        mock_load_factory.return_value.from_config.return_value = _named(order.agent, service)
        mock_runner_cls.return_value = order.runner
        order.runner.connect.side_effect = TimeoutError("no hub")

        with pytest.raises(TimeoutError, match="no hub"):
            asyncio.run(service.setup())

        calls = [c[0] for c in order.mock_calls]
        assert calls == [
            "agent.start",
            "runner.connect",
            "runner.disconnect",
            "agent.stop",
        ]

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    def test_an_agent_with_a_bus_trait_joins_once_the_hub_knows_it(
        self, mock_load_factory, mock_runner_cls, service
    ):
        """Whoever hears that it has joined may ask it at once."""
        order = MagicMock()
        mock_load_factory.return_value.from_config.return_value = _named(order.agent, service)
        mock_runner_cls.return_value = order.runner

        asyncio.run(service.setup())

        order.agent.get.assert_called_once_with(BusTrait)
        joined = call.agent.get().join(order.runner.client.return_value, service.stopping)
        assert order.mock_calls[-1] == joined
        assert call.runner.connect() in order.mock_calls

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    def test_an_agent_without_one_stays_off_the_bus(
        self, mock_load_factory, mock_runner_cls, service
    ):
        agent = _named(mock_load_factory.return_value.from_config.return_value, service)
        agent.get.return_value = None

        asyncio.run(service.setup())

        mock_runner_cls.return_value.client.assert_not_called()

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    def test_a_refused_join_fails_the_setup_and_undoes_it(
        self, mock_load_factory, mock_runner_cls, service
    ):
        agent = _named(mock_load_factory.return_value.from_config.return_value, service)
        agent.get.return_value.join.side_effect = RuntimeError("registration refused")

        with pytest.raises(RuntimeError, match="registration refused"):
            asyncio.run(service.setup())

        mock_runner_cls.return_value.disconnect.assert_called_once_with()
        agent.stop.assert_called_once_with()

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    def test_passes_schedule_interval(self, mock_load_factory, mock_runner_cls, lg, given):
        cfg = DotDict({"schedule": {"interval": "30"}})
        svc = AgentService(
            lg=lg,
            agent_name="a",
            config=cfg,
            **given,
        )
        svc.stopping = StopSignal()
        _named(mock_load_factory.return_value.from_config.return_value, svc)

        asyncio.run(svc.setup())

        call_kwargs = mock_runner_cls.call_args[1]
        assert call_kwargs["schedule_interval"] == 30.0

    @pytest.mark.parametrize("interval", ["inf", "nan", "-1", 1e12])
    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    def test_an_interval_no_wait_can_take_fails_the_setup(
        self,
        mock_load_factory,
        mock_runner_cls,
        lg,
        given,
        interval,
    ):
        """Past threading.TIMEOUT_MAX the runner's wait would raise OverflowError on every run."""
        svc = AgentService(
            lg=lg,
            agent_name="a",
            config=DotDict({"schedule": {"interval": interval}}),
            **given,
        )
        svc.stopping = StopSignal()

        with pytest.raises(ValueError, match="schedule interval"):
            asyncio.run(svc.setup())

        mock_load_factory.assert_not_called()  # refused before anything is built
        mock_runner_cls.assert_not_called()


# =============================================================================
# run()
# =============================================================================


class TestRun:
    def test_raises_when_no_runner(self, service):
        with pytest.raises(RuntimeError, match="setup.*must be called"):
            asyncio.run(service.run())

    def test_serves_through_the_runner_connected_in_setup(self, service):
        runner = MagicMock(serve=AsyncMock())
        service._runner = runner

        asyncio.run(service.run())

        runner.serve.assert_awaited_once_with()
        runner.connect.assert_not_called()


# =============================================================================
# retire()
# =============================================================================


class TestRetire:
    """A service that retires has its runner finish: its stop alone interrupts no coroutine."""

    @pytest.fixture(autouse=True)
    def running(self, service):
        """The service's run has begun."""
        service._retire = MagicMock()  # appinfra sets it then

    def test_the_runner_finishes_once_the_stop_is_set(self, service):
        order = MagicMock()
        service._retire, service._runner = order.retire, order.runner

        service.retire()

        assert order.mock_calls == [call.retire(), call.runner.finish()]

    def test_in_setup_there_is_no_runner_yet(self, service):
        service.retire()

        service._retire.assert_called_once_with()


# =============================================================================
# finalize()
# =============================================================================


class TestFinalize:
    def test_without_a_setup_does_nothing(self, service, platform):
        asyncio.run(service.finalize())

        assert platform.mock_calls == []

    def test_stops_an_agent_that_never_ran(self, service):
        """Stopped during setup(), run() is never called: finalize() stops the agent itself."""
        service._agent = MagicMock()

        asyncio.run(service.finalize())

        service._agent.stop.assert_called_once_with()

    def test_disconnects_the_runner_before_stopping_the_agent(self, service):
        order = MagicMock()
        service._runner = order.runner
        service._agent = order.agent

        asyncio.run(service.finalize())

        assert [c[0] for c in order.mock_calls] == ["runner.disconnect", "agent.stop"]

    def test_a_failed_disconnect_still_stops_the_agent(self, service):
        order = MagicMock()
        service._runner = order.runner
        service._agent = order.agent
        error = RuntimeError("zmq gone")
        order.runner.disconnect.side_effect = error

        asyncio.run(service.finalize())

        assert [c[0] for c in order.mock_calls] == ["runner.disconnect", "agent.stop"]
        service.lg.warning.assert_called_once_with(
            "runner disconnect failed", extra={"agent": service.name, "exception": error}
        )

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    def test_setup_keeps_the_agent_it_started(self, mock_load_factory, mock_runner_cls, service):
        agent = _named(mock_load_factory.return_value.from_config.return_value, service)

        asyncio.run(service.setup())

        agent.start.assert_called_once_with()
        assert service._agent is agent


# =============================================================================
# The platform: given, or the service's own
# =============================================================================


class TestPlatform:
    """The platform a service is given is its owner's to close; an OwnPlatform is the service's."""

    @pytest.fixture
    def order(self):
        """The calls of the platform opened, the agent and the runner, as they come."""
        return MagicMock()

    @pytest.fixture(autouse=True)
    def load_factory(self, order, service):
        """Has the service make its agent and its runner of mocks."""
        module = "llm_gent.runtime.service"
        with (
            patch(f"{module}.AgentService._load_factory") as load_factory,
            patch(f"{module}.ManagedAgentRunner", return_value=order.runner),
        ):
            load_factory.return_value.from_config.return_value = _named(order.agent, service)
            yield load_factory

    @pytest.fixture
    def platform_factory(self, order):
        """What an OwnPlatform is opened with."""
        with patch("llm_gent.runtime.service.PlatformFactory") as factory:
            factory.return_value.with_bus.return_value.from_config.return_value = order.platform
            yield factory

    @pytest.fixture
    def own(self, service, platform_factory):
        """The service's platform, now one that it opens."""
        service._platform = OwnPlatform(PlatformConfig(llm={"default": "x"}), MagicMock())
        return service._platform

    def test_one_given_is_used_and_left_open(self, service, platform, load_factory):
        asyncio.run(service.setup())
        asyncio.run(service.finalize())

        load_factory.assert_called_once_with(platform)
        platform.close.assert_not_called()

    def test_a_failed_setup_leaves_one_given_open(self, service, platform, load_factory):
        """Other agents are on it."""
        load_factory.return_value.from_config.side_effect = RuntimeError("bad config")

        with pytest.raises(RuntimeError, match="bad config"):
            asyncio.run(service.setup())

        platform.close.assert_not_called()

    def test_its_own_is_built_of_the_config_with_the_bus(
        self, service, own, platform_factory, load_factory, order, task_lg
    ):
        asyncio.run(service.setup())

        platform_factory.assert_called_once_with(task_lg)
        with_bus = platform_factory.return_value.with_bus
        with_bus.assert_called_once_with(own.bus)
        with_bus.return_value.from_config.assert_called_once_with(own.config)
        load_factory.assert_called_once_with(order.platform)
        order.platform.close.assert_not_called()

    def test_its_own_closes_once_the_agent_has_stopped(self, service, own, order):
        asyncio.run(service.setup())
        order.reset_mock()

        asyncio.run(service.finalize())

        calls = [c[0] for c in order.mock_calls]
        assert calls == ["runner.disconnect", "agent.stop", "platform.close"]

    def test_a_failed_setup_closes_its_own(self, service, own, load_factory, order):
        load_factory.return_value.from_config.side_effect = RuntimeError("bad config")

        with pytest.raises(RuntimeError, match="bad config"):
            asyncio.run(service.setup())

        assert [c[0] for c in order.mock_calls] == ["platform.close"]


# =============================================================================
# target_of()
# =============================================================================


class TestTargetOf:
    def test_thread_runs_here(self):
        assert target_of(DotDict({"execution": "thread"})) is Target.LOCAL

    def test_process_runs_isolated(self):
        assert target_of(DotDict({"execution": "process"})) is Target.ISOLATED

    def test_default_is_a_process(self):
        assert target_of(DotDict({})) is Target.ISOLATED


# =============================================================================
# mailbox_config_of()
# =============================================================================


class TestMailboxConfigOf:
    DEFAULT = MailboxConfig(capacity=7, accept_timeout=3.0)

    @pytest.mark.parametrize("config", [{}, {"mailbox": None}, {"mailbox": {}}])
    def test_an_agent_without_the_section_or_an_empty_one_has_the_default(self, config):
        assert mailbox_config_of(DotDict(config), self.DEFAULT) == self.DEFAULT

    def test_the_section_sets_what_it_names(self):
        config = DotDict({"mailbox": {"capacity": 2}})

        given = mailbox_config_of(config, self.DEFAULT)

        assert given == MailboxConfig(capacity=2, accept_timeout=3.0)

    @pytest.mark.parametrize(
        ("section", "why"),
        [
            ({"size": 2}, "size"),
            ({"capacity": "2"}, "str"),
            ({"capacity": -1}, "capacity must be 0 or more, not -1"),
            (2, "int"),
            (0, "int"),
        ],
    )
    def test_a_wrong_section_is_refused_by_name(self, section, why):
        with pytest.raises(ConfigError, match=f"^mailbox section: .*{why}"):
            mailbox_config_of(DotDict({"mailbox": section}), self.DEFAULT)


# =============================================================================
# spawn_agent() / stop_agent()
# =============================================================================


class TestSpawnAgent:
    def test_spawns_and_waits_until_it_runs(self, service):
        """The wait has no limit: a start takes as long as it takes."""
        services = MagicMock()
        policy = MagicMock()

        task = spawn_agent(
            services, service, target=Target.ISOLATED, restart=policy, stop_timeout=7.0
        )

        services.spawn.assert_called_once_with(service, target=Target.ISOLATED, restart=policy)
        task.wait_ready.assert_called_once_with()
        assert task is services.spawn.return_value

    def test_a_service_that_does_not_start_leaves_the_services(self, service):
        services = MagicMock()
        task = services.spawn.return_value
        task.wait_ready.side_effect = RuntimeError("setup failed")

        with pytest.raises(RuntimeError, match="setup failed"):
            spawn_agent(services, service, target=Target.LOCAL, restart=None, stop_timeout=7.0)

        services.remove.assert_called_once_with(task.name, timeout=math.inf)

    def test_a_refused_name_leaves_the_service_holding_it(self, service):
        """The refused run never started: removing its name would end another service."""
        services = MagicMock()
        task = services.spawn.return_value
        task.wait_ready.side_effect = DuplicateServiceError(task.name)

        with pytest.raises(DuplicateServiceError):
            spawn_agent(services, service, target=Target.LOCAL, restart=None, stop_timeout=7.0)

        services.remove.assert_not_called()


class TestStopAgent:
    def test_waits_for_the_service_to_end(self):
        """The cancel bounds the stop with the limit given, at every level: no kill here."""
        services = MagicMock()
        task = services.remove.return_value
        task.join.return_value = False

        stop_agent(services, "a", 7.0)

        services.remove.assert_called_once_with("a", timeout=math.inf)
        task.cancel.assert_called_once_with(FlatTimeout(7.0))
        task.join.assert_called_once_with()
        task.kill.assert_not_called()

    def test_a_service_not_there_is_done(self):
        services = MagicMock()
        services.remove.return_value = None

        stop_agent(services, "a", 7.0)

        services.remove.assert_called_once_with("a", timeout=math.inf)


# =============================================================================
# _load_factory()
# =============================================================================


class TestLoadFactory:
    def test_success(self, service):
        fake_module = types.ModuleType("fake")
        fake_factory_cls = MagicMock()
        fake_module.Factory = fake_factory_cls
        platform = MagicMock()

        with patch("importlib.import_module", return_value=fake_module) as mock_import:
            result = service._load_factory(platform)

        mock_import.assert_called_once_with(service._factory_module)
        fake_factory_cls.assert_called_once_with(platform=platform)
        assert result is fake_factory_cls.return_value

    def test_uses_module_from_config(self, lg, given):
        cfg = DotDict({"module": "custom.agents"})
        svc = AgentService(
            lg=lg,
            agent_name="a",
            config=cfg,
            **given,
        )
        fake_module = types.ModuleType("custom_agents")
        fake_module.Factory = MagicMock()

        with patch("importlib.import_module", return_value=fake_module) as mock_import:
            svc._load_factory(MagicMock())

        mock_import.assert_called_once_with("custom.agents")

    def test_import_error_wrapped(self, service):
        with (
            patch("importlib.import_module", side_effect=ImportError("no module")),
            pytest.raises(RuntimeError, match="Failed to load factory"),
        ):
            service._load_factory(MagicMock())

    def test_attribute_error_wrapped(self, service):
        fake_module = types.ModuleType("fake")
        # No Factory attribute on this module
        with (
            patch("importlib.import_module", return_value=fake_module),
            pytest.raises(RuntimeError, match="Failed to load factory"),
        ):
            service._load_factory(MagicMock())


# =============================================================================
# _extract_schedule()
# =============================================================================


class TestExtractSchedule:
    def _make_service(self, cfg, lg, given):
        """Create AgentService with the given config and standard defaults."""
        return AgentService(
            lg=lg,
            agent_name="a",
            config=cfg,
            **given,
        )

    def test_valid_interval(self, lg, given):
        svc = self._make_service(DotDict({"schedule": {"interval": 60}}), lg, given)
        assert svc._extract_schedule() == 60.0

    def test_string_interval(self, lg, given):
        svc = self._make_service(
            DotDict({"schedule": {"interval": "45"}}),
            lg,
            given,
        )
        assert svc._extract_schedule() == 45.0

    def test_no_schedule(self, service):
        assert service._extract_schedule() is None

    def test_schedule_without_interval(self, lg, given):
        svc = self._make_service(
            DotDict({"schedule": {"other": "value"}}),
            lg,
            given,
        )
        assert svc._extract_schedule() is None

    def test_non_numeric_interval(self, lg, given):
        svc = self._make_service(
            DotDict({"schedule": {"interval": "not-a-number"}}),
            lg,
            given,
        )
        assert svc._extract_schedule() is None

    def test_schedule_not_dict(self, lg, given):
        svc = self._make_service(
            DotDict({"schedule": "cron-string"}),
            lg,
            given,
        )
        assert svc._extract_schedule() is None


# =============================================================================
# BuiltAgentService
# =============================================================================


class TestBuiltAgentService:
    """The service of an agent that the program has built."""

    @pytest.fixture
    def agent(self, platform):
        agent = MagicMock(platform=platform)
        agent.name = "test-agent"
        return agent

    @pytest.fixture
    def service(self, lg, config, given, agent):
        svc = BuiltAgentService(lg, "test-agent", config, build=lambda: agent, **given)
        svc.stopping = StopSignal()
        return svc

    @pytest.fixture(autouse=True)
    def runner_cls(self):
        with patch("llm_gent.runtime.service.ManagedAgentRunner") as runner_cls:
            yield runner_cls

    def test_it_runs_the_agent_built_and_leaves_the_platform_open(
        self, service, agent, platform, runner_cls
    ):
        asyncio.run(service.setup())
        asyncio.run(service.finalize())

        assert runner_cls.call_args.kwargs["agent"] is agent
        platform.close.assert_not_called()

    def test_one_stopped_as_it_is_built_is_not_started_and_is_free_again(self, service, agent):
        """As it waits for an ask of its last run, too."""

        def build() -> Any:
            service.stopping.set()
            return agent

        service._build = build

        with pytest.raises(StoppedError, match="agent test-agent was stopped as it started"):
            asyncio.run(service.setup())

        agent.start.assert_not_called()
        agent.end_run.assert_called_once_with()

    @pytest.mark.parametrize(
        ("other", "refused"),
        [
            ({"platform": MagicMock()}, "agent test-agent was built on another platform"),
            ({"name": "b"}, "agent test-agent was built again as b"),
        ],
    )
    def test_one_that_does_not_fit_is_stopped_without_a_run(
        self, service, agent, runner_cls, other, refused
    ):
        """What a function builds for a restart may be another than at first."""
        agent.configure_mock(**other)

        with pytest.raises(ValueError, match=refused):
            asyncio.run(service.setup())

        runner_cls.assert_not_called()
        agent.stop.assert_called_once_with()

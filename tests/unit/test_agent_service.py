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
from appinfra.runtime import FlatTimeout, StopSignal, Target
from appinfra.service import DuplicateServiceError

from llm_gent.core.errors import ConfigError
from llm_gent.core.traits import BusTrait
from llm_gent.mailbox import Config as MailboxConfig
from llm_gent.runtime.service import (
    AgentService,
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
def llm_config():
    return MagicMock()


@pytest.fixture
def link():
    """What the service is given for its hub to reach the agent."""
    return {"runs": MagicMock(), "mailbox_config": MagicMock(), "bus": MagicMock()}


def _on_the_bus(platform_factory: MagicMock) -> MagicMock:
    """What ``platform_factory``'s factory gives once it has the bus: the one that builds."""
    return platform_factory.return_value.with_bus.return_value


def _named(agent: MagicMock, service: AgentService) -> MagicMock:
    """``agent``, with the name its service knows it by."""
    agent.name = service.name
    return agent


@pytest.fixture
def service(lg, config, llm_config, link):
    svc = AgentService(
        lg=lg,
        agent_name="test-agent",
        config=config,
        llm_config=llm_config,
        **link,
    )
    svc.stopping = StopSignal()  # as the runtime sets it before setup()
    return svc


# =============================================================================
# __init__
# =============================================================================


class TestInit:
    def test_stores_all_args(self, lg, llm_config, link):
        cfg = DotDict({"key": "val"})
        svc = AgentService(
            lg=lg,
            agent_name="my-agent",
            config=cfg,
            llm_config=llm_config,
            **link,
            learn_config="lc",
            variables={"v": "1"},
            factory_module="my.module",
        )
        assert svc._agent_name == "my-agent"
        assert svc._config is cfg
        assert svc._llm_config is llm_config
        assert (svc._runs, svc._mailbox_config) == (link["runs"], link["mailbox_config"])
        assert svc._learn_config == "lc"
        assert svc._variables == {"v": "1"}
        assert svc._factory_module == "my.module"

    def test_defaults(self, service):
        assert service._runner is None
        assert service._variables == {}
        assert service._learn_config is None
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
    @patch("llm_gent.runtime.service.PlatformFactory")
    def test_creates_platform_factory_agent_runner(
        self, mock_platform_factory, mock_load_factory, mock_runner_cls, service
    ):
        mock_platform = _on_the_bus(mock_platform_factory).from_config.return_value

        mock_factory = MagicMock()
        mock_agent = _named(MagicMock(), service)
        mock_factory.from_config.return_value = mock_agent
        mock_load_factory.return_value = mock_factory

        asyncio.run(service.setup())

        mock_platform_factory.assert_called_once_with(service._lg)
        assert mock_runner_cls.call_args.kwargs["lg"] is service._lg
        _on_the_bus(mock_platform_factory).from_config.assert_called_once_with(
            {"llm": service._llm_config, "memory": service._learn_config}
        )
        mock_load_factory.assert_called_once_with(mock_platform)
        mock_factory.from_config.assert_called_once_with(
            service._config, variables=service._variables
        )
        mock_agent.start.assert_called_once()
        mock_runner_cls.assert_called_once()
        assert service._runner is mock_runner_cls.return_value

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    @patch("llm_gent.runtime.service.PlatformFactory")
    def test_logs_with_its_tasks_logger(
        self, mock_platform_factory, mock_load_factory, mock_runner_cls, service, task_lg
    ):
        """In a process of its own, only the task's logger reaches the parent's handlers."""
        _named(mock_load_factory.return_value.from_config.return_value, service)

        asyncio.run(service.setup())

        assert service.lg is task_lg
        mock_platform_factory.assert_called_once_with(task_lg)

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    @patch("llm_gent.runtime.service.PlatformFactory")
    def test_the_runner_gets_the_service_it_runs_in(
        self, mock_platform_factory, mock_load_factory, mock_runner_cls, service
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
    @patch("llm_gent.runtime.service.PlatformFactory")
    def test_failed_agent_build_closes_platform(
        self, mock_platform_factory, mock_load_factory, mock_runner_cls, service
    ):
        mock_platform = _on_the_bus(mock_platform_factory).from_config.return_value
        mock_load_factory.return_value.from_config.side_effect = RuntimeError("bad config")

        with pytest.raises(RuntimeError, match="bad config"):
            asyncio.run(service.setup())

        mock_platform.close.assert_called_once()
        mock_runner_cls.assert_not_called()

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    @patch("llm_gent.runtime.service.PlatformFactory")
    def test_failed_runner_build_stops_agent_then_closes_platform(
        self, mock_platform_factory, mock_load_factory, mock_runner_cls, service
    ):
        order = MagicMock()
        _on_the_bus(mock_platform_factory).from_config.return_value = order.platform
        mock_load_factory.return_value.from_config.return_value = _named(order.agent, service)
        mock_runner_cls.side_effect = RuntimeError("bad runner")

        with pytest.raises(RuntimeError, match="bad runner"):
            asyncio.run(service.setup())

        assert [c[0] for c in order.mock_calls] == ["agent.start", "agent.stop", "platform.close"]
        assert service._runner is None

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    @patch("llm_gent.runtime.service.PlatformFactory")
    def test_setup_connects_the_runner_so_ready_means_it_can_be_asked(
        self, mock_platform_factory, mock_load_factory, mock_runner_cls, service
    ):
        _named(mock_load_factory.return_value.from_config.return_value, service)

        asyncio.run(service.setup())

        mock_runner_cls.return_value.connect.assert_called_once_with()

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    @patch("llm_gent.runtime.service.PlatformFactory")
    def test_a_failed_connect_disconnects_stops_the_agent_and_closes_the_platform(
        self, mock_platform_factory, mock_load_factory, mock_runner_cls, service
    ):
        """No finalize() follows a failed setup(): it undoes what it did."""
        order = MagicMock()
        _on_the_bus(mock_platform_factory).from_config.return_value = order.platform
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
            "platform.close",
        ]

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    @patch("llm_gent.runtime.service.PlatformFactory")
    def test_an_agent_with_a_bus_trait_joins_once_the_hub_knows_it(
        self, mock_platform_factory, mock_load_factory, mock_runner_cls, service
    ):
        """Whoever hears that it has joined may ask it at once."""
        order = MagicMock()
        mock_load_factory.return_value.from_config.return_value = _named(order.agent, service)
        mock_runner_cls.return_value = order.runner

        asyncio.run(service.setup())

        mock_platform_factory.return_value.with_bus.assert_called_once_with(service._bus)
        order.agent.get.assert_called_once_with(BusTrait)
        joined = call.agent.get().join(order.runner.client.return_value, service.stopping)
        assert order.mock_calls[-1] == joined
        assert call.runner.connect() in order.mock_calls

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    @patch("llm_gent.runtime.service.PlatformFactory")
    def test_an_agent_without_one_stays_off_the_bus(
        self, mock_platform_factory, mock_load_factory, mock_runner_cls, service
    ):
        agent = _named(mock_load_factory.return_value.from_config.return_value, service)
        agent.get.return_value = None

        asyncio.run(service.setup())

        mock_runner_cls.return_value.client.assert_not_called()

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    @patch("llm_gent.runtime.service.PlatformFactory")
    def test_a_refused_join_fails_the_setup_and_undoes_it(
        self, mock_platform_factory, mock_load_factory, mock_runner_cls, service
    ):
        agent = _named(mock_load_factory.return_value.from_config.return_value, service)
        agent.get.return_value.join.side_effect = RuntimeError("registration refused")

        with pytest.raises(RuntimeError, match="registration refused"):
            asyncio.run(service.setup())

        mock_runner_cls.return_value.disconnect.assert_called_once_with()
        agent.stop.assert_called_once_with()

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    @patch("llm_gent.runtime.service.PlatformFactory")
    def test_passes_schedule_interval(
        self, mock_platform_factory, mock_load_factory, mock_runner_cls, lg, llm_config, link
    ):
        cfg = DotDict({"schedule": {"interval": "30"}})
        svc = AgentService(
            lg=lg,
            agent_name="a",
            config=cfg,
            llm_config=llm_config,
            **link,
        )
        svc.stopping = StopSignal()
        _named(mock_load_factory.return_value.from_config.return_value, svc)

        asyncio.run(svc.setup())

        call_kwargs = mock_runner_cls.call_args[1]
        assert call_kwargs["schedule_interval"] == 30.0

    @pytest.mark.parametrize("interval", ["inf", "nan", "-1", 1e12])
    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    @patch("llm_gent.runtime.service.PlatformFactory")
    def test_an_interval_no_wait_can_take_fails_the_setup(
        self,
        mock_platform_factory,
        mock_load_factory,
        mock_runner_cls,
        lg,
        llm_config,
        link,
        interval,
    ):
        """Past threading.TIMEOUT_MAX the runner's wait would raise OverflowError on every run."""
        svc = AgentService(
            lg=lg,
            agent_name="a",
            config=DotDict({"schedule": {"interval": interval}}),
            llm_config=llm_config,
            **link,
        )
        svc.stopping = StopSignal()

        with pytest.raises(ValueError, match="schedule interval"):
            asyncio.run(svc.setup())

        mock_platform_factory.assert_not_called()  # refused before anything is built
        mock_load_factory.assert_not_called()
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
    def test_closes_platform(self, service):
        platform = MagicMock()
        service._platform = platform

        asyncio.run(service.finalize())

        platform.close.assert_called_once_with()
        assert service._platform is None

    def test_without_a_platform_does_nothing(self, service):
        asyncio.run(service.finalize())

        assert service._platform is None

    def test_stops_an_agent_that_never_ran_before_closing_its_platform(self, service):
        """Stopped during setup(), run() is never called: finalize() stops the agent itself."""
        order = MagicMock()
        service._agent = order.agent
        service._platform = order.platform

        asyncio.run(service.finalize())

        assert [c[0] for c in order.mock_calls] == ["agent.stop", "platform.close"]

    def test_disconnects_the_runner_before_stopping_the_agent(self, service):
        order = MagicMock()
        service._runner = order.runner
        service._agent = order.agent
        service._platform = order.platform

        asyncio.run(service.finalize())

        calls = [c[0] for c in order.mock_calls]
        assert calls == ["runner.disconnect", "agent.stop", "platform.close"]

    def test_a_failed_disconnect_still_stops_the_agent_and_closes_the_platform(self, service):
        order = MagicMock()
        service._runner = order.runner
        service._agent = order.agent
        service._platform = order.platform
        error = RuntimeError("zmq gone")
        order.runner.disconnect.side_effect = error

        asyncio.run(service.finalize())

        calls = [c[0] for c in order.mock_calls]
        assert calls == ["runner.disconnect", "agent.stop", "platform.close"]
        service.lg.warning.assert_called_once_with(
            "runner disconnect failed", extra={"agent": service.name, "exception": error}
        )

    @patch("llm_gent.runtime.service.ManagedAgentRunner")
    @patch("llm_gent.runtime.service.AgentService._load_factory")
    @patch("llm_gent.runtime.service.PlatformFactory")
    def test_setup_keeps_the_agent_it_started(
        self, mock_platform_factory, mock_load_factory, mock_runner_cls, service
    ):
        agent = _named(mock_load_factory.return_value.from_config.return_value, service)

        asyncio.run(service.setup())

        agent.start.assert_called_once_with()
        assert service._agent is agent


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

    def test_uses_module_from_config(self, lg, llm_config, link):
        cfg = DotDict({"module": "custom.agents"})
        svc = AgentService(
            lg=lg,
            agent_name="a",
            config=cfg,
            llm_config=llm_config,
            **link,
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
    def _make_service(self, cfg, lg, llm_config, link):
        """Create AgentService with the given config and standard defaults."""
        return AgentService(
            lg=lg,
            agent_name="a",
            config=cfg,
            llm_config=llm_config,
            **link,
        )

    def test_valid_interval(self, lg, llm_config, link):
        svc = self._make_service(DotDict({"schedule": {"interval": 60}}), lg, llm_config, link)
        assert svc._extract_schedule() == 60.0

    def test_string_interval(self, lg, llm_config, link):
        svc = self._make_service(
            DotDict({"schedule": {"interval": "45"}}),
            lg,
            llm_config,
            link,
        )
        assert svc._extract_schedule() == 45.0

    def test_no_schedule(self, service):
        assert service._extract_schedule() is None

    def test_schedule_without_interval(self, lg, llm_config, link):
        svc = self._make_service(
            DotDict({"schedule": {"other": "value"}}),
            lg,
            llm_config,
            link,
        )
        assert svc._extract_schedule() is None

    def test_non_numeric_interval(self, lg, llm_config, link):
        svc = self._make_service(
            DotDict({"schedule": {"interval": "not-a-number"}}),
            lg,
            llm_config,
            link,
        )
        assert svc._extract_schedule() is None

    def test_schedule_not_dict(self, lg, llm_config, link):
        svc = self._make_service(
            DotDict({"schedule": "cron-string"}),
            lg,
            llm_config,
            link,
        )
        assert svc._extract_schedule() is None

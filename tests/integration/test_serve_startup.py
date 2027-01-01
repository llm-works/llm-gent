# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The platform of ``llm-gent serve``, and a signal that reaches it while its agents start."""

import signal
import socket
from collections.abc import Generator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from appinfra import DotDict
from appinfra.app.core.shutdown import ShutdownManager
from appinfra.service import SetupError

from llm_gent import MemoryTrait, Platform
from llm_gent.cli.tools.serve import ServeTool
from llm_gent.hub import Hub
from llm_gent.runtime.server.config import AgentServerConfig

from ._ports import bind_on_a_free_port
from .test_hub import _echo_config


pytestmark = pytest.mark.integration


@pytest.fixture
def app_signal_handlers() -> Generator[None]:
    """The signal handlers an appinfra App has in place when it runs a tool."""
    manager = ShutdownManager()
    manager.register_signal_handlers()
    yield
    manager.restore_signal_handlers()


@pytest.fixture(autouse=True)
def tool(monkeypatch, test_logger) -> None:
    """The tool as an App runs it, without arguments."""
    monkeypatch.setattr(ServeTool, "lg", test_logger)
    monkeypatch.setattr(ServeTool, "_parse_env_vars", MagicMock(return_value={}))


def test_the_agents_of_the_config_run_on_one_platform_that_ends_with_the_server(monkeypatch):
    """They can be asked, on a thread and in a process, and have the variables given with ``-e``."""
    variables = {"FIRST": "a", "SECOND": "b"}
    monkeypatch.setattr(ServeTool, "_parse_env_vars", MagicMock(return_value=variables))

    def serve(port: int) -> tuple[Hub, Platform]:
        config = AgentServerConfig.from_dict({"hub": {"router_port": port, "stop_timeout": 5.0}})
        with ServeTool()._running_platform(config) as service:
            for variable, execution in (("FIRST", "thread"), ("SECOND", "process")):
                name = variables[variable]
                service.hub.start_agent(name, _echo_config("{{" + variable + "}}", execution))
                answer = service.hub.ask(name, "hello", timeout=20.0)
                assert answer.response == f"{name}: hello"
            return service.hub, service.platform

    hub, platform = bind_on_a_free_port(serve)

    assert platform._closed
    assert hub._services is None


def test_the_memory_of_the_learn_section_is_opened_at_the_start(
    pg_isolated, pg_test_config, pg_test_schema
):
    """In the schema that the section names, on the database that it names."""
    learn = {"db": dict(pg_test_config), "schema": {"name": pg_test_schema}}

    def serve(port: int) -> str:
        config = AgentServerConfig.from_dict({"hub": {"router_port": port}, "learn": learn})
        with ServeTool()._running_platform(config) as service:
            return service.platform.traits.require(MemoryTrait)._schema

    assert bind_on_a_free_port(serve) == pg_test_schema


def test_a_bus_port_in_use_is_what_the_server_fails_with():
    """The App reports the error itself, not its cause."""
    with socket.create_server(("", 0)) as taken:
        config = AgentServerConfig.from_dict({"hub": {"router_port": taken.getsockname()[1]}})

        with (
            pytest.raises(SetupError, match="Address already in use"),
            ServeTool()._running_platform(config),
        ):
            pytest.fail("it runs")


@pytest.mark.usefixtures("app_signal_handlers")
def test_sigterm_while_agents_start_stops_the_hub(monkeypatch):
    """The hub's stop runs to its end, a second SIGTERM or not, and the server never starts."""
    stop_hub, stopped = Hub.stop, []

    def stop(hub: Hub, reason: str = "") -> None:
        signal.raise_signal(signal.SIGTERM)
        running = hub._services is not None
        stop_hub(hub, reason)
        if running:  # else a stop before has ended it
            stopped.append(hub._services)

    monkeypatch.setattr(Hub, "stop", stop)
    run_server = MagicMock()
    monkeypatch.setattr(ServeTool, "_apply_cli_overrides", MagicMock())
    start_agents = MagicMock(side_effect=lambda *_: signal.raise_signal(signal.SIGTERM))
    monkeypatch.setattr(ServeTool, "_start_agents", start_agents)
    monkeypatch.setattr(ServeTool, "_log_startup", MagicMock())
    monkeypatch.setattr(ServeTool, "_run_server", run_server)

    def serve(port: int) -> None:
        config = DotDict({"hub": {"router_port": port}})
        monkeypatch.setattr(ServeTool, "app", SimpleNamespace(config=config))
        with pytest.raises(KeyboardInterrupt):
            ServeTool().run()

    bind_on_a_free_port(serve)

    assert stopped == [None]
    run_server.assert_not_called()

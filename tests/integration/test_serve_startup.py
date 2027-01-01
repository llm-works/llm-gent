# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The platform of ``llm-gent serve``, and what ends the server."""

import signal
import socket
import threading
from collections.abc import Generator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import zmq
from appinfra import DotDict
from appinfra.app.core.shutdown import ShutdownManager
from appinfra.service import Services

from llm_gent import MemoryTrait, Platform
from llm_gent.cli.tools.serve import ServeTool
from llm_gent.core.platform.service import RunningPlatform
from llm_gent.hub import Hub
from llm_gent.runtime.server.config import AgentServerConfig
from llm_gent.runtime.server.protocol.management import StopAgentRequest, StopAgentResponse
from llm_gent.runtime.service import stop_agent

from ._ports import bind_on_a_free_port
from ._zmq import holds, send_until
from .test_hub import _echo_config


# A deadlock fails its test, by ending the test process: a stuck thread could not be ended
pytestmark = [pytest.mark.integration, pytest.mark.timeout(60, method="thread")]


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
        with ServeTool()._create_platform(config) as platform:
            hub = platform.hub
            for variable, execution in (("FIRST", "thread"), ("SECOND", "process")):
                name = variables[variable]
                hub.start_agent(name, _echo_config("{{" + variable + "}}", execution))
                assert hub.ask(name, "hello", timeout=20.0).response == f"{name}: hello"
            return hub, platform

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
        with ServeTool()._create_platform(config) as platform:
            return platform.traits.require(MemoryTrait)._schema

    assert bind_on_a_free_port(serve) == pg_test_schema


def test_a_bus_port_in_use_is_what_the_server_fails_with():
    """The App reports the error itself, not its cause."""
    with socket.create_server(("", 0)) as taken:
        config = AgentServerConfig.from_dict({"hub": {"router_port": taken.getsockname()[1]}})

        with pytest.raises(zmq.ZMQError, match="Address already in use"):
            ServeTool()._create_platform(config)


@pytest.fixture
def server(monkeypatch) -> MagicMock:
    """Stands in for the web server, which runs in a process of its own; it has no requests."""
    never = threading.Event()

    def recv(timeout: float) -> None:
        never.wait(timeout)
        raise TimeoutError

    server = MagicMock(is_running=True)
    server.inbox.recv.side_effect = recv
    monkeypatch.setattr(ServeTool, "_build_server", MagicMock(return_value=server))
    return server


@pytest.mark.usefixtures("app_signal_handlers")
def test_sigterm_during_a_request_lets_it_finish_then_ends_the_server(server, monkeypatch):
    """The request has the agent's turn, which the hub's stop waits for: the handler must not."""

    def stop(services: Services, name: str, timeout: float) -> None:
        if threading.current_thread() is threading.main_thread():  # not in the hub's own stop
            signal.raise_signal(signal.SIGTERM)
        stop_agent(services, name, timeout)

    monkeypatch.setattr("llm_gent.hub.hub.stop_agent", stop)
    server.inbox.recv.side_effect = [("key", StopAgentRequest(id="1", agent_name="a"))]

    def serve(port: int) -> RunningPlatform:
        config = AgentServerConfig.from_dict({"hub": {"router_port": port, "stop_timeout": 5.0}})
        with ServeTool()._create_platform(config) as platform:
            platform.hub.start_agent("a", _echo_config("a", "thread"))
            ServeTool()._run_server(config, platform)
        return platform

    platform = bind_on_a_free_port(serve)

    reply = StopAgentResponse(id="1", name="a", status="stopped")
    server.inbox.reply.assert_called_once_with("key", reply)
    server.stop.assert_called_once_with()
    assert not platform.running


@pytest.mark.usefixtures("app_signal_handlers")
def test_sigterm_while_the_web_server_starts_is_no_failure(server):
    """The platform may have ended by the time that the requests are to be taken."""

    def serve(port: int) -> None:
        config = AgentServerConfig.from_dict({"hub": {"router_port": port}})
        with ServeTool()._create_platform(config) as platform:

            def start() -> None:
                signal.raise_signal(signal.SIGTERM)
                send_until(lambda: None, holds(lambda: not platform.running))

            server.start_subprocess.side_effect = start
            ServeTool()._run_server(config, platform)

    bind_on_a_free_port(serve)

    server.inbox.recv.assert_not_called()
    server.stop.assert_called_once_with()


@pytest.mark.usefixtures("server", "app_signal_handlers")
def test_the_server_fails_once_the_bus_has_ended():
    """With no agent of another program to be reached, it is not to look healthy."""

    def serve(port: int) -> None:
        config = AgentServerConfig.from_dict({"hub": {"router_port": port}})
        with ServeTool()._create_platform(config) as platform:
            platform._service._opened.services.remove("hub-bus")
            ServeTool()._run_server(config, platform)

    with pytest.raises(RuntimeError, match="hub-bus has ended"):
        bind_on_a_free_port(serve)


@pytest.mark.usefixtures("app_signal_handlers")
def test_sigterm_while_agents_start_stops_the_hub(monkeypatch):
    """The hub's stop runs to its end, a second SIGTERM or not, and the server never starts."""
    end_hub, stopped = Hub.finalize, []

    def finalize(hub: Hub) -> None:
        signal.raise_signal(signal.SIGTERM)
        end_hub(hub)
        stopped.append(hub._services)

    monkeypatch.setattr(Hub, "finalize", finalize)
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

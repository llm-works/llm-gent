# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The platform of ``llm-gent serve``, and what ends the server."""

import signal
import socket
import threading
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, TypeVar
from unittest.mock import MagicMock

import httpx
import pytest
import zmq
from appinfra import DotDict
from appinfra.app.core.shutdown import ShutdownManager

from llm_gent import MemoryTrait, Platform
from llm_gent.cli.tools.serve import ServeTool
from llm_gent.hub import Hub
from llm_gent.server.config import AgentServerConfig
from llm_gent.server.service import WebService

from ._web import health, held_ask, on_free_ports
from ._zmq import holds, send_until
from .test_hub import _Echo, _echo_config


# A deadlock fails its test, by ending the test process: a stuck thread could not be ended
pytestmark = [pytest.mark.integration, pytest.mark.timeout(60, method="thread")]

T = TypeVar("T")

#: Seconds until what hangs fails its test.
LIMIT = 20.0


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


def _serve(use: Callable[[AgentServerConfig], T], **sections: Any) -> T:
    """``use`` of a config of the server, on free ports, with more ``sections``."""
    return on_free_ports(
        lambda http, hub: use(
            AgentServerConfig.from_dict({"server": http, "hub": hub, **sections}),
        )
    )


def _terminate() -> None:
    """A SIGTERM to this process, which Python handles on its main thread."""
    main = threading.main_thread().ident
    assert main is not None
    signal.pthread_kill(main, signal.SIGTERM)


def test_the_agents_of_the_config_run_on_one_platform_that_ends_with_the_server(monkeypatch):
    """They can be asked, on a thread and in a process, and have the variables given with ``-e``."""
    variables = {"FIRST": "a", "SECOND": "b"}
    monkeypatch.setattr(ServeTool, "_parse_env_vars", MagicMock(return_value=variables))

    def use(config: AgentServerConfig) -> tuple[Hub, Platform]:
        with ServeTool()._create_platform(config) as platform:
            hub = platform.hub
            for variable, execution in (("FIRST", "thread"), ("SECOND", "process")):
                name = variables[variable]
                hub.start_agent(name, _echo_config("{{" + variable + "}}", execution))
                assert hub.ask(name, "hello", timeout=LIMIT).response == f"{name}: hello"
            return hub, platform

    hub, platform = _serve(use)

    assert platform._closed
    assert hub._services is None


def test_the_memory_of_the_learn_section_is_opened_at_the_start(
    pg_isolated, pg_test_config, pg_test_schema
):
    """In the schema that the section names, on the database that it names."""

    def use(config: AgentServerConfig) -> str:
        with ServeTool()._create_platform(config) as platform:
            return platform.traits.require(MemoryTrait)._schema

    learn = {"db": dict(pg_test_config), "schema": {"name": pg_test_schema}}
    assert _serve(use, learn=learn) == pg_test_schema


def test_a_bus_port_in_use_is_what_the_server_fails_with():
    """The App reports the error itself, not its cause."""
    with socket.create_server(("", 0)) as taken:
        config = AgentServerConfig.from_dict({"hub": {"router_port": taken.getsockname()[1]}})

        with pytest.raises(zmq.ZMQError, match="Address already in use"):
            ServeTool()._create_platform(config)


def _terminate_during_an_ask(url: str, before: Any) -> list[str]:
    """Have agent "a" asked, then the server end, twice; the lines of the agent's reply.

    ``before`` is what has handled a SIGTERM until the server waits for one.
    """
    with httpx.Client(base_url=url, timeout=LIMIT) as http, held_ask(http) as reply:
        waits = holds(lambda: signal.getsignal(signal.SIGTERM) is not before)
        send_until(lambda: None, waits, timeout=LIMIT)
        _terminate()
        send_until(lambda: None, holds(lambda: health(http) == 503), timeout=LIMIT)
        _terminate()
        _Echo.release.set()
        return list(reply)


@pytest.mark.usefixtures("app_signal_handlers")
def test_sigterm_during_an_ask_lets_it_finish_then_ends_the_server():
    """A second one changes nothing."""

    def use(config: AgentServerConfig) -> list[str]:
        url = f"http://127.0.0.1:{config.server.port}"
        before = signal.getsignal(signal.SIGTERM)
        with ServeTool()._create_platform(config) as platform, ThreadPoolExecutor(1) as threads:
            platform.hub.start_agent("a", _echo_config("a", "thread"))
            asked = threads.submit(_terminate_during_an_ask, url, before)
            ServeTool()._wait_for_the_end(platform)
            assert not platform.running
            return asked.result(LIMIT)

    assert "event: answer" in _serve(use)


@pytest.mark.usefixtures("app_signal_handlers")
def test_the_server_fails_once_the_bus_has_ended():
    """With no agent of another program to be reached, it is not to look healthy."""

    def use(config: AgentServerConfig) -> None:
        with ServeTool()._create_platform(config) as platform:
            platform._service._opened.services.remove("hub-bus")
            ServeTool()._wait_for_the_end(platform)

    with pytest.raises(RuntimeError, match="hub-bus has ended"):
        _serve(use)


@pytest.mark.usefixtures("app_signal_handlers")
def test_sigterm_while_the_web_server_starts_leaves_nothing_open(monkeypatch):
    """Its ports are free again."""
    start = WebService.setup

    def interrupted(web: WebService) -> None:
        _terminate()
        assert web.stopping.wait(LIMIT)
        start(web)

    def use(config: AgentServerConfig) -> None:
        with monkeypatch.context() as patched:
            patched.setattr(WebService, "setup", interrupted)
            with pytest.raises(KeyboardInterrupt):
                ServeTool()._create_platform(config)
        ServeTool()._create_platform(config).close()

    _serve(use)


@pytest.mark.usefixtures("app_signal_handlers")
def test_sigterm_while_agents_start_stops_the_hub(monkeypatch):
    """The hub's stop runs to its end, a second SIGTERM or not."""
    end_hub, stopped = Hub.finalize, []

    def finalize(hub: Hub) -> None:
        _terminate()
        end_hub(hub)
        stopped.append(hub._services)

    monkeypatch.setattr(Hub, "finalize", finalize)
    wait = MagicMock()
    monkeypatch.setattr(ServeTool, "_apply_cli_overrides", MagicMock())
    start_agents = MagicMock(side_effect=lambda *_: signal.raise_signal(signal.SIGTERM))
    monkeypatch.setattr(ServeTool, "_start_agents", start_agents)
    monkeypatch.setattr(ServeTool, "_log_startup", MagicMock())
    monkeypatch.setattr(ServeTool, "_wait_for_the_end", wait)

    def start(http: dict[str, Any], hub: dict[str, Any]) -> None:
        config = DotDict({"server": http, "hub": hub})
        monkeypatch.setattr(ServeTool, "app", SimpleNamespace(config=config))
        with pytest.raises(KeyboardInterrupt):
            ServeTool().run()

    on_free_ports(start)

    assert stopped == [None]
    wait.assert_not_called()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""What ``llm-gent serve`` runs its hub on, and a signal that reaches it while its agents start."""

import signal
from collections.abc import Generator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from appinfra import DotDict
from appinfra.app.core.shutdown import ShutdownManager
from appinfra.runtime import NotRunningError, Target

from llm_gent.cli.tools.serve import ServeTool
from llm_gent.hub import Hub
from llm_gent.runtime.server import AgentServerConfig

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


def test_the_hub_runs_on_what_serve_opens_for_it_and_closes_after_it():
    """Its agents can be asked, on a thread and in a process; then all of it ends."""

    def serve(port: int) -> Hub:
        config = AgentServerConfig.from_dict({"hub": {"router_port": port, "stop_timeout": 5.0}})
        with ServeTool()._running_hub(config) as hub:
            for name, execution in (("a", "thread"), ("b", "process")):
                hub.start_agent(name, _echo_config(name, execution))
                assert hub.ask(name, "hello", timeout=20.0).response == f"{name}: hello"
            assert not hub._platform._closed
            for name in ("a", "b"):  # else the grace period is waited out for nothing
                hub.stop_agent(name)
        return hub

    hub = bind_on_a_free_port(serve)

    assert hub._platform._closed
    with pytest.raises(NotRunningError):
        hub._runtime.spawn(MagicMock(), target=Target.LOCAL)


@pytest.mark.usefixtures("app_signal_handlers")
def test_sigterm_while_agents_start_stops_the_hub(monkeypatch):
    """The hub's stop runs to its end, a second SIGTERM or not, and the server never starts."""
    hub = MagicMock(spec=Hub)
    stopped = MagicMock()

    def stop() -> None:
        signal.raise_signal(signal.SIGTERM)
        stopped()

    hub.stop.side_effect = stop
    run_server = MagicMock()
    monkeypatch.setattr(ServeTool, "_apply_cli_overrides", MagicMock())
    monkeypatch.setattr(ServeTool, "_create_hub", MagicMock(return_value=hub))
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

    stopped.assert_called_once_with()
    run_server.assert_not_called()

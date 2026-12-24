# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A signal that reaches ``llm-gent serve`` while its agents start."""

import signal
from collections.abc import Generator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from appinfra import DotDict
from appinfra.app.core.shutdown import ShutdownManager

from llm_gent.cli.tools.serve import ServeTool
from llm_gent.hub import Hub


pytestmark = pytest.mark.integration


@pytest.fixture
def app_signal_handlers() -> Generator[None]:
    """The signal handlers an appinfra App has in place when it runs a tool."""
    manager = ShutdownManager()
    manager.register_signal_handlers()
    yield
    manager.restore_signal_handlers()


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
    monkeypatch.setattr(ServeTool, "app", SimpleNamespace(config=DotDict({})))
    monkeypatch.setattr(ServeTool, "_apply_cli_overrides", MagicMock())
    monkeypatch.setattr(ServeTool, "_create_hub", MagicMock(return_value=hub))
    start_agents = MagicMock(side_effect=lambda *_: signal.raise_signal(signal.SIGTERM))
    monkeypatch.setattr(ServeTool, "_start_agents", start_agents)
    monkeypatch.setattr(ServeTool, "_log_startup", MagicMock())
    monkeypatch.setattr(ServeTool, "_run_server", run_server)

    with pytest.raises(KeyboardInterrupt):
        ServeTool().run()

    stopped.assert_called_once_with()
    run_server.assert_not_called()

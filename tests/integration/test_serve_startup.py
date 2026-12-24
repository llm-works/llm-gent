# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""A signal that reaches ``llm-gent serve`` while its agents start."""

import signal
from collections.abc import Generator
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from appinfra import DotDict

from llm_gent.cli.tools.serve import ServeTool
from llm_gent.hub import Hub


pytestmark = pytest.mark.integration


@pytest.fixture
def harmless_sigterm() -> Generator[None]:
    """Keep a SIGTERM that nothing handles from ending the test run."""
    previous = signal.signal(signal.SIGTERM, MagicMock())
    yield
    signal.signal(signal.SIGTERM, previous)


@pytest.mark.usefixtures("harmless_sigterm")
def test_sigterm_while_agents_start_stops_the_hub(monkeypatch):
    """The hub is stopped, so no agent process is left behind, and the server never starts."""
    hub = MagicMock(spec=Hub)
    run_server = MagicMock()
    monkeypatch.setattr(ServeTool, "app", SimpleNamespace(config=DotDict({})))
    monkeypatch.setattr(ServeTool, "_apply_cli_overrides", MagicMock())
    monkeypatch.setattr(ServeTool, "_create_hub", MagicMock(return_value=hub))
    start_agents = MagicMock(side_effect=lambda *_: signal.raise_signal(signal.SIGTERM))
    monkeypatch.setattr(ServeTool, "_start_agents", start_agents)
    monkeypatch.setattr(ServeTool, "_log_startup", MagicMock())
    monkeypatch.setattr(ServeTool, "_run_server", run_server)

    with pytest.raises(SystemExit) as exit_info:
        ServeTool().run()

    assert exit_info.value.code == 128 + signal.SIGTERM
    hub.stop.assert_called_once_with()
    run_server.assert_not_called()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Settings of the serve config reach the hub and the server."""

from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from llm_gent.cli.tools.serve import ServeTool
from llm_gent.hub import HubConfig
from llm_gent.runtime.server import AgentServerConfig
from llm_gent.runtime.server.config import HubConfigYAML


pytestmark = pytest.mark.unit


class TestStopTimeout:
    def test_a_configured_one_reaches_the_hub(self):
        assert ServeTool._hub_config(HubConfigYAML(stop_timeout=12.0)).stop_timeout == 12.0

    def test_left_out_it_is_the_hubs_default(self):
        assert ServeTool._hub_config(HubConfigYAML()).stop_timeout == HubConfig().stop_timeout

    def test_zero_is_refused(self):
        with pytest.raises(ValidationError):
            HubConfigYAML(stop_timeout=0)


def test_response_timeout_is_how_long_a_route_waits_for_the_hub(monkeypatch):
    monkeypatch.setattr(ServeTool, "lg", MagicMock())
    config = AgentServerConfig.from_dict({"server": {"response_timeout": 77.0}})

    server = ServeTool()._build_server(config)

    assert server.config.ipc.response_timeout == 77.0

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Settings of the serve config reach the hub and the server."""

from unittest.mock import MagicMock

import pytest
from appinfra.app.fastapi import Lazy
from pydantic import ValidationError

from llm_gent.bus.transport import CoordinatorBusConfig, WorkerBusConfig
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


class TestLostAfter:
    """Every program needs the same value: the hub's own bus, and those that ask it for theirs."""

    def test_a_configured_one_reaches_the_hubs_bus(self):
        assert ServeTool._hub_config(HubConfigYAML(lost_after=12.0)).bus.lost_after == 12.0

    def test_left_out_it_is_every_bus_s_default(self):
        given = ServeTool._hub_config(HubConfigYAML()).bus.lost_after

        assert given == CoordinatorBusConfig().lost_after == WorkerBusConfig().lost_after

    def test_the_other_programs_are_told(self, monkeypatch):
        monkeypatch.setattr(ServeTool, "lg", MagicMock())
        routes = MagicMock(wraps=Lazy)
        monkeypatch.setattr("llm_gent.cli.tools.serve.Lazy", routes)

        ServeTool()._build_server(AgentServerConfig.from_dict({"hub": {"lost_after": 12.0}}))

        [bus] = [c.args[1] for c in routes.call_args_list if len(c.args) > 1]
        assert bus["lost_after"] == 12.0


def test_response_timeout_is_how_long_a_route_waits_for_the_hub(monkeypatch):
    monkeypatch.setattr(ServeTool, "lg", MagicMock())
    config = AgentServerConfig.from_dict({"server": {"response_timeout": 77.0}})

    server = ServeTool()._build_server(config)

    assert server.config.ipc.response_timeout == 77.0

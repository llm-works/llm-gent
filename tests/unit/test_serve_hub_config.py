# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Settings of the serve config reach the hub and the server."""

from unittest.mock import MagicMock

import pytest
from appinfra.app.fastapi import Lazy

from llm_gent.cli.tools.serve import ServeTool
from llm_gent.hub import HubConfig
from llm_gent.runtime.server.config import AgentServerConfig


pytestmark = pytest.mark.unit


def test_the_hub_section_reaches_the_platform_service(monkeypatch):
    monkeypatch.setattr(ServeTool, "_parse_env_vars", MagicMock(return_value={}))
    hub = {"stop_timeout": 12.0, "bind_host": "127.0.0.1", "mailbox": {"capacity": 3}}

    config = ServeTool()._platform_config(AgentServerConfig.from_dict({"hub": hub}))

    assert config.hub == HubConfig.model_validate(hub)


def test_the_other_programs_are_told_when_the_hubs_bus_takes_one_for_gone(monkeypatch):
    monkeypatch.setattr(ServeTool, "lg", MagicMock())
    routes = MagicMock(wraps=Lazy)
    monkeypatch.setattr("llm_gent.cli.tools.serve.Lazy", routes)

    ServeTool()._build_server(AgentServerConfig.from_dict({"hub": {"lost_after": 12.0}}))

    [bus] = [c.args[1] for c in routes.call_args_list if len(c.args) > 1]
    assert bus["lost_after"] == 12.0


@pytest.mark.parametrize("schema", [{"name": "agents", "enforce": True}, None])
def test_the_memory_schema_of_the_learn_section_reaches_the_platform(monkeypatch, schema):
    """Left out it is None, and the platform's default holds."""
    monkeypatch.setattr(ServeTool, "_parse_env_vars", MagicMock(return_value={}))
    learn = {"db": {"url": "postgresql://localhost/x"}} | ({"schema": schema} if schema else {})

    config = ServeTool()._platform_config(AgentServerConfig.from_dict({"learn": learn}))

    assert config.memory["schema"] == schema


def test_response_timeout_is_how_long_a_route_waits_for_the_hub(monkeypatch):
    monkeypatch.setattr(ServeTool, "lg", MagicMock())
    config = AgentServerConfig.from_dict({"server": {"response_timeout": 77.0}})

    server = ServeTool()._build_server(config)

    assert server.config.ipc.response_timeout == 77.0

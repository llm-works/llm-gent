# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Settings of the serve config reach the hub and the web server."""

from typing import Any
from unittest.mock import MagicMock

import pytest
from appinfra.app.fastapi import ApiConfig, Lazy, Server, UvicornConfig
from pydantic import ValidationError

from llm_gent.cli.tools.serve import ServeTool
from llm_gent.hub import HubConfig
from llm_gent.platform import PlatformServiceConfig
from llm_gent.server.config import AgentServerConfig
from llm_gent.server.protocol.management import SPARE_PLACES
from llm_gent.server.service import WebService


pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def no_arguments(monkeypatch) -> None:
    """The command line gives no variables."""
    monkeypatch.setattr(ServeTool, "_parse_env_vars", MagicMock(return_value={}))


@pytest.fixture
def lazy(monkeypatch) -> MagicMock:
    """Notes the routes that the web server is to build."""
    lazy = MagicMock(wraps=Lazy)
    monkeypatch.setattr("llm_gent.server.service.Lazy", lazy)
    return lazy


def _platform_config(raw: dict[str, Any]) -> PlatformServiceConfig:
    """The settings of the platform that the serve config ``raw`` gives."""
    return ServeTool()._platform_config(AgentServerConfig.from_dict(raw))


def _web_server(config: PlatformServiceConfig) -> Server:
    """The web server that a platform's settings give, not started."""
    assert config.http is not None
    return WebService(MagicMock(), config.http, MagicMock(), config.hub)._builder().build()


def _routes(lazy: MagicMock) -> dict[str, tuple[Any, ...]]:
    """What each of the routes' factories is called with, by its name."""
    return {c.args[0].rpartition(":")[2]: c.args[1:] for c in lazy.call_args_list}


def test_the_hub_section_reaches_the_platform_service():
    hub = {"stop_timeout": 12.0, "bind_host": "127.0.0.1", "mailbox": {"capacity": 3}}

    assert _platform_config({"hub": hub}).hub == HubConfig.model_validate(hub)


@pytest.mark.parametrize("schema", [{"name": "agents", "enforce": True}, None])
def test_the_memory_schema_of_the_learn_section_reaches_the_platform(schema):
    """Left out it is None, and the platform's default holds."""
    learn = {"db": {"url": "postgresql://localhost/x"}} | ({"schema": schema} if schema else {})

    assert _platform_config({"learn": learn}).memory["schema"] == schema


def test_the_server_section_is_the_address_that_the_platform_serves_at():
    http = _platform_config({"server": {"host": "127.0.0.1", "port": 8123}}).http

    assert (http.host, http.port) == ("127.0.0.1", 8123)


def test_every_setting_of_the_server_section_reaches_the_platform():
    section = {"auto_restart": False, "max_restarts": 1, "uvicorn": {"backlog": 9}}

    http = _platform_config({"server": section}).http

    assert http == ApiConfig(
        port=8080, auto_restart=False, max_restarts=1, uvicorn=UvicornConfig(backlog=9)
    )


def test_a_server_setting_that_is_not_known_is_refused():
    with pytest.raises(ValidationError, match=r"server\.prot"):
        _platform_config({"server": {"prot": 1}})


@pytest.mark.parametrize("raw", [{}, {"server": {}}, {"server": None}])
def test_the_default_port_is_the_one_that_the_cli_asks_at(raw):
    assert _platform_config(raw).http.port == 8080


def test_an_empty_uvicorn_section_means_the_defaults():
    """As an included file has it in which every setting is commented out."""
    assert _platform_config({"server": {"uvicorn": None}}).http.uvicorn == UvicornConfig()


@pytest.mark.parametrize("value", [False, [], "off"], ids=repr)
@pytest.mark.parametrize("name", ["server", "server.uvicorn"])
def test_a_server_section_that_is_no_section_is_refused(name, value):
    """Not taken for an empty one: ``server: false`` would serve at the default address."""
    raw = {"server": value if name == "server" else {"uvicorn": value}}

    with pytest.raises(ValidationError, match=rf"\n{name}\n"):
        _platform_config(raw)


def test_a_port_that_nothing_would_tell_is_refused():
    with pytest.raises(ValidationError, match="port must not be 0"):
        _platform_config({"server": {"port": 0}})


def test_response_timeout_is_how_long_a_route_waits_for_the_hub():
    server = _web_server(_platform_config({"server": {"response_timeout": 77.0}}))

    assert server.config.ipc.response_timeout == 77.0


def test_a_response_timeout_that_would_be_ignored_is_refused():
    """The one of ``ipc`` is the web server's own, which the one next to it sets."""
    with pytest.raises(ValidationError, match=r"set response_timeout, not ipc\.response_timeout"):
        _platform_config({"server": {"ipc": {"response_timeout": 300.0}}})


def test_the_same_response_timeout_twice_is_taken():
    section = {"response_timeout": 77.0, "ipc": {"response_timeout": 77.0}}

    assert _platform_config({"server": section}).http.response_timeout == 77.0


@pytest.mark.parametrize(
    "section",
    [
        {"uvicorn": {"limit_max_requests": 2}},
        {"uvicorn": {"limit_max_requests": 2, "workers": 2}, "auto_restart": False},
    ],
    ids=["one worker", "no restarts"],
)
def test_a_limit_of_requests_that_would_end_the_workers_for_good_is_refused(section):
    with pytest.raises(ValidationError, match=r"uvicorn\.workers of 2 or more, and auto_restart"):
        _platform_config({"server": section})


def test_a_limit_of_requests_is_taken_where_workers_stand_in_for_each_other():
    section = {"uvicorn": {"limit_max_requests": 2, "workers": 2}}

    assert _platform_config({"server": section}).http.uvicorn.limit_max_requests == 2


@pytest.mark.parametrize(("section", "limit"), [({"ipc": {"max_pending": 7}}, 7), ({}, 100)])
def test_max_pending_is_how_many_requests_agents_may_have_under_way(section, limit):
    """The places that they leave free come on top."""
    server = _web_server(_platform_config({"server": section}))

    assert server.config.ipc.max_pending == limit + SPARE_PLACES


def test_the_other_programs_are_told_when_the_hubs_bus_takes_one_for_gone(lazy):
    _web_server(_platform_config({"hub": {"router_port": 5001, "lost_after": 12.0}}))

    assert _routes(lazy)["create_bus_routes"] == ({"router_port": 5001, "lost_after": 12.0},)


def test_a_hub_that_no_other_program_can_join_tells_none_how_to(lazy):
    """As a platform may have it; the serve config refuses such a hub."""
    _web_server(PlatformServiceConfig(http=ApiConfig(), hub=HubConfig(router_port=0)))

    assert list(_routes(lazy)) == ["create_management_routes"]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The settings of the hub: the same in a program and in the config file of the server."""

import math

import pytest
from appinfra import DotDict
from pydantic import ValidationError

from llm_gent import PlatformServiceConfig
from llm_gent.bus.transport import CoordinatorBusConfig, WorkerBusConfig
from llm_gent.hub import HubConfig
from llm_gent.mailbox import Config as MailboxConfig
from llm_gent.runtime.server.config import AgentServerConfig


pytestmark = pytest.mark.unit


def _of_a_program(hub: dict) -> HubConfig:
    return PlatformServiceConfig.model_validate(DotDict({"hub": hub})).hub


def _of_the_server(hub: dict) -> HubConfig:
    return AgentServerConfig.from_dict(DotDict({"hub": hub})).hub


@pytest.fixture(params=[_of_a_program, _of_the_server])
def parse(request):
    """Reads a ``hub`` section, as a program or the server does."""
    return request.param


def test_each_setting_of_the_hub_can_be_set(parse):
    given = {
        "router_port": 6000,
        "bind_host": "127.0.0.1",
        "lost_after": 12.0,
        "mailbox": {"capacity": 3},
        "dead_timeout": 1.0,
        "health_check_interval": 2.0,
        "max_restarts": 0,
        "restart_window": 4.0,
        "shutdown_grace_secs": 0.0,
        "stop_timeout": 5.0,
    }
    assert set(given) == set(HubConfig.model_fields)

    config = parse(given)

    assert config.model_dump() == given | {"mailbox": MailboxConfig(capacity=3).__dict__}


@pytest.mark.parametrize(
    "wrong",
    [
        {"stop_timeuot": 5},
        {"pub_port": 5556},
        {"bus": {"router_port": 6000}},
        {"mailbox": {"capcity": 3}},
        {"mailbox": {"capacity": -1}},
        {"router_port": 70000},
        {"lost_after": 0},
        {"lost_after": math.nan},
        {"stop_timeout": 0},
        {"stop_timeout": -5},
        {"shutdown_grace_secs": -1},
        {"max_restarts": -1},
    ],
)
def test_a_wrong_key_or_value_is_refused_by_its_name(parse, wrong):
    [name] = wrong

    with pytest.raises(ValidationError, match=name):
        parse(wrong)


def test_any_free_port_is_for_a_program_only():
    """The server tells other programs the port that is set, whichever the bus gets."""
    assert _of_a_program({"router_port": 0}).router_port == 0

    with pytest.raises(ValidationError, match="router_port"):
        _of_the_server({"router_port": 0})


def test_its_bus_has_the_bus_s_settings():
    config = HubConfig(router_port=6000, bind_host="127.0.0.1", lost_after=math.inf)

    assert config.bus_config() == CoordinatorBusConfig(6000, "127.0.0.1", math.inf)


def test_left_out_the_bus_s_settings_are_every_bus_s_defaults():
    config = HubConfig().bus_config()

    assert config == CoordinatorBusConfig()
    assert (config.router_port, config.lost_after) == (
        WorkerBusConfig().router_port,
        WorkerBusConfig().lost_after,
    )


def test_a_program_s_config_has_no_other_sections():
    """``learn`` is the server's name for ``memory``: dropped, the agents would have no memory."""
    with pytest.raises(ValidationError, match="learn"):
        PlatformServiceConfig.model_validate({"learn": {"db": {}}})

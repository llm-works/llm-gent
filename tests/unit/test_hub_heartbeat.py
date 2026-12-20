# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for the hub's heartbeat service."""

from unittest.mock import MagicMock

import pytest
from appinfra.service import ScheduledService

from llm_gent.bus.protocol import HeartbeatRequest
from llm_gent.hub.heartbeat import HeartbeatService


pytestmark = pytest.mark.unit


@pytest.fixture
def bus():
    return MagicMock()


@pytest.fixture
def service(bus):
    return HeartbeatService(MagicMock(), bus, interval=30.0)


class TestHeartbeatService:
    def test_is_a_scheduled_service_at_the_interval(self, service):
        assert isinstance(service, ScheduledService)
        assert service.interval == 30.0
        assert service.name == "hub-heartbeat"

    def test_each_tick_broadcasts_a_heartbeat_request(self, service, bus):
        service.tick()
        service.tick()

        sent = [c.args[0] for c in bus.broadcast.call_args_list]
        assert len(sent) == 2
        assert all(isinstance(m, HeartbeatRequest) for m in sent)
        assert sent[0].round_id != sent[1].round_id

    def test_a_failed_broadcast_is_logged_and_the_next_tick_goes_on(self, service, bus):
        """A tick that raised would fail the service: a bus error is logged instead."""
        error = RuntimeError("bus down")
        bus.broadcast.side_effect = [error, None]

        service.tick()
        service.tick()

        service.lg.warning.assert_called_once_with(
            "heartbeat broadcast failed", extra={"exception": error}
        )
        assert bus.broadcast.call_count == 2

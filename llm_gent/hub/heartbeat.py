# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The hub's heartbeat: a HeartbeatRequest broadcast to other programs' agents at an interval."""

from __future__ import annotations

from uuid import uuid4

from appinfra.log import Logger
from appinfra.service import ScheduledService

from ..bus.protocol import HeartbeatRequest
from ..bus.transport import ZMQCoordinatorBus


class HeartbeatService(ScheduledService):
    """Broadcasts a HeartbeatRequest every ``interval`` seconds, answered with an agent's stats."""

    NAME = "hub-heartbeat"

    def __init__(self, lg: Logger, bus: ZMQCoordinatorBus, interval: float) -> None:
        self._lg = lg
        self._bus = bus
        self.interval = interval

    @property
    def name(self) -> str:
        """The service's name in the hub's Services."""
        return self.NAME

    def tick(self) -> None:
        """Broadcast one round; a bus error is logged, so the next round still goes."""
        round_id = uuid4().hex[:12]
        try:
            self._bus.broadcast(HeartbeatRequest(round_id=round_id))
        except Exception as e:
            self._lg.warning("heartbeat broadcast failed", extra={"exception": e})
            return
        self._lg.trace("heartbeat broadcast", extra={"round_id": round_id})

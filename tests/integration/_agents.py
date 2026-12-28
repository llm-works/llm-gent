# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""An agent on a bus without a runner: the test answers what comes to its Inbox."""

from __future__ import annotations

from typing import Any

from appinfra.runtime import Chan, Inbox, InboxConfig, StopSignal

from llm_gent.bus.client import Membership
from llm_gent.bus.protocol import Message, RegisterRequest
from llm_gent.bus.transport import ZMQCoordinatorBus, ZMQWorkerBus


LIMIT = 10.0
"""Seconds a wait may take before the test fails."""


class BusAgent:
    """Agent ``name`` of the program whose bus is ``bus``; it leaves once nothing refers to it."""

    def __init__(
        self, bus: ZMQCoordinatorBus | ZMQWorkerBus, name: str, max_pending: int = 100
    ) -> None:
        self.client = bus.client(name)
        self.inbox = Inbox(InboxConfig(max_pending=max_pending))
        self.notices: Chan[Message] = Chan(None)
        self._membership: Membership | None = None

    def join(self, timeout: float = LIMIT, **fields: Any) -> BusAgent:
        """Register the agent, with ``fields``, and return it."""
        request = RegisterRequest(agent_id=self.client.name, **fields)
        self._membership = self.client.join(
            request, self.inbox.client(), self.notices, timeout, StopSignal()
        )
        return self

    def leave(self, timeout: float = LIMIT) -> None:
        """Take it off the bus; the hub knows then, unless ``timeout`` passed."""
        assert self._membership is not None
        self._membership.leave(timeout)

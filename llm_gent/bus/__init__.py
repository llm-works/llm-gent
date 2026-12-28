# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Agent communication bus for swarm orchestration.

Each program has one bus. Its agents and the hub talk to it over its Inbox;
ZMQ, with an envelope protocol, is only between programs.
"""

from .client import HUB, Client, Link, Membership
from .protocol import (
    AgentJoined,
    AgentLeft,
    AgentStats,
    Envelope,
    ErrorReport,
    ErrorRequest,
    ErrorResponse,
    HeartbeatRequest,
    HeartbeatResponse,
    Message,
    MessageTier,
    RegisterRequest,
    RegisterResponse,
    Request,
    Response,
    ShutdownNotice,
    UnregisterRequest,
    UnregisterResponse,
)
from .transport import (
    CoordinatorBusConfig,
    WorkerBusConfig,
    ZMQCoordinatorBus,
    ZMQWorkerBus,
)


__all__ = [
    # Client
    "HUB",
    "Client",
    "Link",
    "Membership",
    # Protocol
    "AgentJoined",
    "AgentLeft",
    "AgentStats",
    "Envelope",
    "ErrorReport",
    "ErrorRequest",
    "ErrorResponse",
    "HeartbeatRequest",
    "HeartbeatResponse",
    "Message",
    "MessageTier",
    "RegisterRequest",
    "RegisterResponse",
    "Request",
    "Response",
    "ShutdownNotice",
    "UnregisterRequest",
    "UnregisterResponse",
    # Transport
    "CoordinatorBusConfig",
    "WorkerBusConfig",
    "ZMQCoordinatorBus",
    "ZMQWorkerBus",
]

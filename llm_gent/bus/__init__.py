# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Agent communication bus for swarm orchestration.

Each process has one bus. Its agents and the hub talk to it over Chans; ZMQ,
with an envelope protocol, is only between programs.
"""

from .client import HUB, Client, Mailbox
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
    BusError,
    BusTimeoutError,
    CoordinatorBusConfig,
    WorkerBusConfig,
    ZMQCoordinatorBus,
    ZMQWorkerBus,
)


__all__ = [
    # Client
    "HUB",
    "Client",
    "Mailbox",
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
    "BusError",
    "BusTimeoutError",
    "CoordinatorBusConfig",
    "WorkerBusConfig",
    "ZMQCoordinatorBus",
    "ZMQWorkerBus",
]

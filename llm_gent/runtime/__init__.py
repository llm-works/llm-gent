# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Runtime infrastructure for operating agents.

This package provides the operational infrastructure for running agents:
- AgentRunner: External agent gateway to the swarm
- ManagedAgentRunner: Internal runner for hub-managed agents
- Handler: Protocol for request dispatch callbacks
- AgentHandler: An Agent as the Handler of an AgentRunner
"""

from .answer import Answer
from .handler import Handler
from .messages import AgentMessage, AgentResponse, MessageType
from .runner import AgentHandler, AgentRunner, ManagedAgentRunner


__all__ = [
    "Answer",
    "AgentHandler",
    "AgentRunner",
    "Handler",
    "ManagedAgentRunner",
    # Messages
    "AgentMessage",
    "AgentResponse",
    "MessageType",
]

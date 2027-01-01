# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Protocol messages for agent management API.

These messages enable IPC between the FastAPI subprocess and the main
process, where the hub runs.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import Field

from ...bus import protocol as bus
from .base import Message, Request, Response


SPARE_PLACES = 16
"""Requests under way at once beyond the configured limit, which those to an agent leave free.

An agent may take long to answer: ``/health``, the listing and a stop still get through.
"""


# =============================================================================
# Health
# =============================================================================


class MgmtHealthRequest(Request):
    """Management health check request."""

    message_type: ClassVar[str] = "mgmt_health_request"


class MgmtHealthResponse(Response):
    """Management health check response."""

    message_type: ClassVar[str] = "mgmt_health_response"

    status: str = Field(description="Server status")
    agent_count: int = Field(description="Number of registered agents")


# =============================================================================
# List Agents
# =============================================================================


class ListAgentsRequest(Request):
    """List all agents request."""

    message_type: ClassVar[str] = "list_agents_request"


class AgentInfoData(Response):
    """Agent information data (used in responses)."""

    message_type: ClassVar[str] = "agent_info_data"

    name: str
    status: str
    cycle_count: int
    last_run: str | None
    error: str | None
    schedule_interval: int | None


class ListAgentsResponse(Response):
    """List all agents response."""

    message_type: ClassVar[str] = "list_agents_response"

    agents: list[dict[str, Any]] = Field(default_factory=list)


# =============================================================================
# Get Agent
# =============================================================================


class GetAgentRequest(Request):
    """Get agent information request."""

    message_type: ClassVar[str] = "get_agent_request"

    agent_name: str = Field(description="Name of the agent")


class GetAgentResponse(Response):
    """Get agent information response."""

    message_type: ClassVar[str] = "get_agent_response"

    name: str = ""
    status: str = ""
    cycle_count: int = 0
    last_run: str | None = None
    error: str | None = None
    schedule_interval: int | None = None


# =============================================================================
# Start Agent
# =============================================================================


class StartAgentRequest(Request):
    """Start agent request."""

    message_type: ClassVar[str] = "start_agent_request"

    agent_name: str = Field(description="Name of the agent to start")


class StartAgentResponse(Response):
    """Start agent response."""

    message_type: ClassVar[str] = "start_agent_response"

    name: str = ""
    status: str = ""
    cycle_count: int = 0
    last_run: str | None = None
    error: str | None = None
    schedule_interval: int | None = None


# =============================================================================
# Stop Agent
# =============================================================================


class StopAgentRequest(Request):
    """Stop agent request."""

    message_type: ClassVar[str] = "stop_agent_request"

    agent_name: str = Field(description="Name of the agent to stop")


class StopAgentResponse(Response):
    """Stop agent response."""

    message_type: ClassVar[str] = "stop_agent_response"

    name: str = ""
    status: str = ""
    cycle_count: int = 0
    last_run: str | None = None
    error: str | None = None
    schedule_interval: int | None = None


# =============================================================================
# What an agent answers itself
# =============================================================================


class ForwardRequest(Message):
    """A request for agent ``agent_name``, forwarded to it unchanged, as the bus carries it.

    The reply is the agent's own: to a streamed ask its ``AskProgress`` chunks,
    then its ``AskResponse``; to any other request the one response.
    """

    message_type: ClassVar[str] = "forward_request"

    agent_name: str = Field(description="Name of the agent")
    request: bus.Request = Field(description="An ask, feedback, or one for a route of its own")

    @property
    def id(self) -> str:
        """The request's id, which every chunk of its reply carries."""
        return self.request.id


# =============================================================================
# Failures
# =============================================================================


class FailedResponse(Response):
    """A request that has failed here, in no agent, and the HTTP status that says how."""

    message_type: ClassVar[str] = "failed_response"

    success: bool = False
    status: int = Field(description="HTTP status")

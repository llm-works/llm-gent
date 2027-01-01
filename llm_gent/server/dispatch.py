# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""What the hub answers to the requests of the management routes."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

from appinfra.runtime import StoppedError

from ..bus import protocol as bus
from ..hub import AgentEntry, Hub
from .protocol.base import Request, Response
from .protocol.management import (
    AskAgentRequest,
    FeedbackAgentRequest,
    FeedbackAgentResponse,
    GetAgentRequest,
    GetAgentResponse,
    GetInsightsRequest,
    GetInsightsResponse,
    ListAgentsRequest,
    ListAgentsResponse,
    MgmtHealthRequest,
    MgmtHealthResponse,
    StartAgentRequest,
    StartAgentResponse,
    StopAgentRequest,
    StopAgentResponse,
)


class Dispatcher:
    """Answers the management routes' requests through ``hub``, on the caller's thread.

    An agent has ``timeout`` seconds for each chunk of its reply.
    """

    def __init__(self, hub: Hub, timeout: float) -> None:
        self._hub = hub
        self._timeout = timeout

    def replies(self, request: Request | AskAgentRequest) -> Generator[Response | bus.Response]:
        """The reply to ``request``: an ask's chunk by chunk, as the agent sends it, else one.

        A failure to get it, such as an unknown agent, is its last chunk.

        Raises:
            StoppedError: The caller's task was stopped meanwhile.
        """
        if isinstance(request, AskAgentRequest):
            yield from self._ask(request)
        else:
            yield self._reply(request)

    def _ask(self, request: AskAgentRequest) -> Generator[bus.Response]:
        """The agent's reply to the ask that ``request`` carries."""
        name = request.agent_name
        try:
            yield from self._hub.forward(name, request.ask, self._timeout)
        except StoppedError:
            raise
        except KeyError:
            yield bus.AskResponse(id=request.id, success=False, error=_not_found(name))
        except Exception as e:
            yield bus.AskResponse(id=request.id, success=False, error=str(e))

    def _reply(self, request: Request) -> Response:
        """The one response to any other request."""
        match request:
            case MgmtHealthRequest():
                count = self._hub.registry.count
                return MgmtHealthResponse(id=request.id, status="ok", agent_count=count)
            case ListAgentsRequest():
                agents = [_info(entry) for entry in self._hub.registry.list_agents()]
                return ListAgentsResponse(id=request.id, agents=agents)
            case GetAgentRequest():
                return self._get_agent(request)
            case StartAgentRequest():
                # A start needs the agent's config, which the request does not carry
                error = "Dynamic start not yet supported via HTTP"
                return StartAgentResponse(id=request.id, success=False, error=error)
            case StopAgentRequest():
                return self._stop_agent(request)
            case FeedbackAgentRequest():
                return self._feedback(request)
            case GetInsightsRequest():
                insights = self._hub.get_insights(request.agent_name, limit=request.limit)
                return GetInsightsResponse(id=request.id, insights=insights)
        error = f"Unknown message type: {request.message_type}"
        return Response(id=request.id, success=False, error=error)

    def _get_agent(self, request: GetAgentRequest) -> Response:
        """What the hub knows of one agent."""
        entry = self._hub.registry.get(request.agent_name)
        if entry is None:
            error = _not_found(request.agent_name)
            return GetAgentResponse(id=request.id, success=False, error=error)
        return GetAgentResponse(id=request.id, **_info(entry))

    def _stop_agent(self, request: StopAgentRequest) -> Response:
        """Stop an agent; answered once it has ended."""
        name = request.agent_name
        try:
            self._hub.stop_agent(name)
        except KeyError:
            return StopAgentResponse(id=request.id, success=False, error=_not_found(name))
        return StopAgentResponse(id=request.id, name=name, status="stopped")

    def _feedback(self, request: FeedbackAgentRequest) -> Response:
        """Pass feedback on to an agent; answered once it has taken it."""
        name = request.agent_name
        try:
            self._hub.feedback(name, request.message, timeout=self._timeout)
        except StoppedError:
            raise
        except KeyError:
            return FeedbackAgentResponse(id=request.id, success=False, error=_not_found(name))
        except Exception as e:
            return FeedbackAgentResponse(id=request.id, success=False, error=str(e))
        return FeedbackAgentResponse(id=request.id)


def _not_found(name: str) -> str:
    """The error for an agent that the hub does not know."""
    return f"Agent not found: {name}"


def _info(entry: AgentEntry) -> dict[str, Any]:
    """An agent of the registry, as the routes tell it."""
    return {
        "name": entry.id,
        "status": entry.health.value,
        "cycle_count": entry.stats.ticks,
        "last_run": entry.last_run.isoformat() if entry.last_run else None,
        "error": entry.error,
        "schedule_interval": int(entry.schedule_interval) if entry.schedule_interval else None,
    }

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""What the hub answers to the requests of the management routes."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

from ..bus import protocol as bus
from ..hub import AgentEntry, AgentType, Hub
from .protocol.base import Request, Response
from .protocol.management import (
    FailedResponse,
    ForwardRequest,
    GetAgentRequest,
    GetAgentResponse,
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

    def replies(self, request: Request | ForwardRequest) -> Generator[Response | bus.Response]:
        """The reply to ``request``: an agent's chunk by chunk, as it sends it, else the one.

        An agent that is unknown, cannot be asked or says nothing in time is a failed response, its
        last chunk; any other failure is raised.

        Raises:
            StoppedError: The caller's task was stopped meanwhile.
        """
        if isinstance(request, ForwardRequest):
            yield from self._forward(request)
        else:
            yield self._reply(request)

    def _forward(self, request: ForwardRequest) -> Generator[Response | bus.Response]:
        """The agent's reply to the request that ``request`` carries, if it answers over HTTP."""
        name = request.agent_name
        entry = self._hub.registry.get(name)
        if entry is not None and (refusal := _refusal(request.id, entry)) is not None:
            yield refusal
            return
        try:
            yield from self._hub.forward(name, request.request, self._timeout)
        except KeyError:
            yield _not_found(request.id, name)
        except TimeoutError:
            yield FailedResponse(id=request.id, status=504, error="no answer in time")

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
        error = f"Unknown message type: {request.message_type}"
        return Response(id=request.id, success=False, error=error)

    def _get_agent(self, request: GetAgentRequest) -> Response:
        """What the hub knows of one agent."""
        entry = self._hub.registry.get(request.agent_name)
        if entry is None:
            return _not_found(request.id, request.agent_name)
        return GetAgentResponse(id=request.id, **_info(entry))

    def _stop_agent(self, request: StopAgentRequest) -> Response:
        """Stop an agent; answered once it has ended."""
        name = request.agent_name
        try:
            self._hub.stop_agent(name)
        except KeyError:
            return _not_found(request.id, name)
        return StopAgentResponse(id=request.id, name=name, status="stopped")


def _refusal(request_id: str, entry: AgentEntry) -> FailedResponse | None:
    """The response for an agent that cannot be asked over HTTP, or not now; None if it can."""
    # First, as only a run tells whether the agent answers over HTTP
    if entry.agent_type is AgentType.INJECTED and entry.run is None:
        return FailedResponse(id=request_id, status=503, error=f"agent {entry.id} is not running")
    if not entry.http:
        error = f"agent {entry.id} does not answer over HTTP: it has no HTTPTrait"
        return FailedResponse(id=request_id, status=404, error=error)
    return None


def _not_found(request_id: str, name: str) -> FailedResponse:
    """The response for an agent that the hub does not know."""
    return FailedResponse(id=request_id, status=404, error=f"Agent not found: {name}")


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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Agent management routes.

REST API for managing agent lifecycle via the hub.
Routes use IPC to communicate with the main process, where the hub runs.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import contextmanager
from typing import Any, cast
from uuid import uuid4

from appinfra.runtime import BacklogError, StoppedError
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..bus import protocol as bus
from .protocol.management import (
    SPARE_PLACES,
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


# ============================================================================
# Response Models (for OpenAPI docs)
# ============================================================================


class AgentInfoResponse(BaseModel):
    """Agent information response."""

    name: str
    status: str
    cycle_count: int
    last_run: str | None
    error: str | None
    schedule_interval: int | None


class AgentListResponse(BaseModel):
    """List of agents response."""

    agents: list[AgentInfoResponse]


class AskRequest(BaseModel):
    """Ask question request; ``session`` continues a session an earlier response returned.

    ``kwargs`` are keyword arguments of the agent's own ``ask``, passed through unread.
    """

    question: str
    session: str | None = None
    kwargs: dict[str, Any] = {}


class AskResponse(BaseModel):
    """Ask question response; ``session`` is the session the question ran in."""

    response: str
    session: str


class FeedbackRequest(BaseModel):
    """Feedback request."""

    message: str


class FeedbackResponse(BaseModel):
    """Feedback response."""

    success: bool


class InsightResponse(BaseModel):
    """Single insight from agent."""

    success: bool
    content: str
    parsed: dict[str, Any] | None
    iterations: int


class InsightsResponse(BaseModel):
    """List of insights response."""

    insights: list[InsightResponse]


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    agent_count: int


# ============================================================================
# Helpers
# ============================================================================


def _check_response(resp: Any, agent_name: str | None = None) -> None:
    """Check IPC response and raise HTTP exceptions as needed."""
    if not resp.success:
        error = resp.error or "Unknown error"
        if agent_name and "not found" in error.lower():
            raise HTTPException(status_code=404, detail=f"Agent not found: {agent_name}")
        # Internal IPC errors (from exception handling) are server errors
        if "internal server error" in error.lower():
            raise HTTPException(status_code=500, detail=error)
        # Business logic errors (e.g., "not running", "invalid transition") are client errors
        raise HTTPException(status_code=400, detail=error)


async def _submit(request: Request, message: Any, *, spare: int = 0) -> Any:
    """The hub's response to ``message``; one to an agent leaves ``spare`` places free."""
    _require_place(request, spare)
    with _no_answer_as_http_error():
        return await request.app.state.ipc_channel.submit(message)


def _require_place(request: Request, spare: int) -> None:
    """Refuse a request while no more than ``spare`` places are free among those under way."""
    status = request.app.state.ipc_channel.health_status
    if status["pending_requests"] >= status["max_pending"] - spare:
        detail = "too many requests under way"
        raise HTTPException(status_code=503, detail=detail, headers={"Retry-After": "1"})


@contextmanager
def _no_answer_as_http_error() -> Iterator[None]:
    """Raise as an HTTP error that the hub has not answered."""
    try:
        yield
    except StoppedError:
        raise HTTPException(status_code=503, detail="the server is stopping") from None
    except TimeoutError:
        raise HTTPException(status_code=504, detail="no answer in time") from None


# ============================================================================
# Route Handlers
# ============================================================================


async def _health(request: Request) -> HealthResponse:
    """Health check endpoint."""
    req = MgmtHealthRequest(id=str(uuid4()))
    resp = await _submit(request, req)
    resp = cast(MgmtHealthResponse, resp)
    _check_response(resp)
    return HealthResponse(status=resp.status, agent_count=resp.agent_count)


async def _list_agents(request: Request) -> AgentListResponse:
    """List all registered agents."""
    req = ListAgentsRequest(id=str(uuid4()))
    resp = await _submit(request, req)
    resp = cast(ListAgentsResponse, resp)
    _check_response(resp)
    return AgentListResponse(agents=[AgentInfoResponse(**a) for a in resp.agents])


async def _get_agent(name: str, request: Request) -> AgentInfoResponse:
    """Get agent information by name."""
    req = GetAgentRequest(id=str(uuid4()), agent_name=name)
    resp = await _submit(request, req)
    resp = cast(GetAgentResponse, resp)
    _check_response(resp, name)
    return AgentInfoResponse(
        name=resp.name,
        status=resp.status,
        cycle_count=resp.cycle_count,
        last_run=resp.last_run,
        error=resp.error,
        schedule_interval=resp.schedule_interval,
    )


async def _start_agent(name: str, request: Request) -> AgentInfoResponse:
    """Start an agent process."""
    req = StartAgentRequest(id=str(uuid4()), agent_name=name)
    resp = await _submit(request, req)
    resp = cast(StartAgentResponse, resp)
    _check_response(resp, name)
    return AgentInfoResponse(
        name=resp.name,
        status=resp.status,
        cycle_count=resp.cycle_count,
        last_run=resp.last_run,
        error=resp.error,
        schedule_interval=resp.schedule_interval,
    )


async def _stop_agent(name: str, request: Request) -> AgentInfoResponse:
    """Stop an agent process."""
    req = StopAgentRequest(id=str(uuid4()), agent_name=name)
    resp = await _submit(request, req)
    resp = cast(StopAgentResponse, resp)
    _check_response(resp, name)
    return AgentInfoResponse(
        name=resp.name,
        status=resp.status,
        cycle_count=resp.cycle_count,
        last_run=resp.last_run,
        error=resp.error,
        schedule_interval=resp.schedule_interval,
    )


def _ask_request(name: str, body: AskRequest, *, stream: bool) -> AskAgentRequest:
    """The IPC request for an ask of agent ``name``."""
    return AskAgentRequest(agent_name=name, ask=bus.AskRequest(stream=stream, **body.model_dump()))


async def _ask_agent(name: str, body: AskRequest, request: Request) -> AskResponse:
    """Ask an agent a question."""
    resp = await _submit(request, _ask_request(name, body, stream=False), spare=SPARE_PLACES)
    resp = cast(bus.AskResponse, resp)
    _check_response(resp, name)
    return AskResponse(response=resp.response, session=resp.session)


async def _ask_agent_stream(name: str, body: AskRequest, request: Request) -> StreamingResponse:
    """Ask as ``/ask`` does, streaming the ask's steps as server-sent events.

    Events: ``step`` (``name``, ``data``) while the agent works, then
    ``answer`` (``response``, ``session``), or ``error`` (``detail``) when the
    ask fails after a step. A failure before any step is an HTTP error, as
    from ``/ask``.
    """
    _require_place(request, SPARE_PLACES)
    chunks = request.app.state.ipc_channel.stream(_ask_request(name, body, stream=True))
    with _no_answer_as_http_error():
        first = await anext(chunks)
    if not isinstance(first, bus.AskProgress) and not first.success:
        await chunks.aclose()
        _check_response(first, name)
    return StreamingResponse(_sse(first, chunks), media_type="text/event-stream")


async def _sse(first: Any, rest: AsyncGenerator[Any]) -> AsyncIterator[str]:
    """The chunks of a streamed ask's reply, as server-sent events; ``rest`` closed at the end."""
    try:
        yield _chunk_event(first)
        async for chunk in rest:
            yield _chunk_event(chunk)
    except (StoppedError, TimeoutError, BacklogError) as e:  # the rest does not come
        yield _event("error", {"detail": str(e) or "no answer in time"})
    finally:
        await rest.aclose()


def _chunk_event(chunk: Any) -> str:
    """One chunk of a streamed ask's reply as a server-sent event."""
    if isinstance(chunk, bus.AskProgress):
        return _event("step", {"name": chunk.name, "data": chunk.data})
    if chunk.success:
        return _event("answer", {"response": chunk.response, "session": chunk.session})
    return _event("error", {"detail": chunk.error or "Unknown error"})


def _event(kind: str, data: dict[str, Any]) -> str:
    """A server-sent event."""
    return f"event: {kind}\ndata: {json.dumps(data)}\n\n"


async def _feedback_agent(name: str, body: FeedbackRequest, request: Request) -> FeedbackResponse:
    """Send feedback to an agent."""
    req = FeedbackAgentRequest(id=str(uuid4()), agent_name=name, message=body.message)
    resp = await _submit(request, req, spare=SPARE_PLACES)
    resp = cast(FeedbackAgentResponse, resp)
    _check_response(resp, name)
    return FeedbackResponse(success=True)


async def _get_insights(name: str, request: Request, limit: int = 10) -> InsightsResponse:
    """Get recent insights from an agent."""
    req = GetInsightsRequest(id=str(uuid4()), agent_name=name, limit=limit)
    resp = await _submit(request, req)
    resp = cast(GetInsightsResponse, resp)
    _check_response(resp, name)
    return InsightsResponse(insights=[InsightResponse(**i) for i in resp.insights])


# ============================================================================
# Route Factory
# ============================================================================


def create_bus_routes(config: dict[str, Any]) -> APIRouter:
    """A router whose ``GET /bus/config`` answers ``config``: how to join the hub's bus."""
    router = APIRouter(tags=["Bus"])

    @router.get("/bus/config")
    async def get_bus_config() -> dict[str, Any]:
        """Return bus connection config for external agents."""
        return config

    return router


def create_management_routes() -> APIRouter:
    """Create a fresh API router for agent management endpoints.

    Returns a new router instance each time, allowing safe mounting
    to multiple apps or test isolation.

    Routes use IPC to communicate with the main process, where the hub runs.
    """
    router = APIRouter(tags=["Agent Management"])

    router.add_api_route("/health", _health, methods=["GET"], response_model=HealthResponse)
    router.add_api_route("/agents", _list_agents, methods=["GET"], response_model=AgentListResponse)
    router.add_api_route(
        "/agents/{name}", _get_agent, methods=["GET"], response_model=AgentInfoResponse
    )
    router.add_api_route(
        "/agents/{name}/start", _start_agent, methods=["POST"], response_model=AgentInfoResponse
    )
    router.add_api_route(
        "/agents/{name}/stop", _stop_agent, methods=["POST"], response_model=AgentInfoResponse
    )
    router.add_api_route(
        "/agents/{name}/ask", _ask_agent, methods=["POST"], response_model=AskResponse
    )
    router.add_api_route("/agents/{name}/ask/stream", _ask_agent_stream, methods=["POST"])
    router.add_api_route(
        "/agents/{name}/feedback",
        _feedback_agent,
        methods=["POST"],
        response_model=FeedbackResponse,
    )
    router.add_api_route(
        "/agents/{name}/insights", _get_insights, methods=["GET"], response_model=InsightsResponse
    )

    return router

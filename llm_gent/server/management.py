# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The routes of the platform's web server.

REST API for the agents of its hub: to list and stop them, and to reach those that answer over
HTTP, also at routes of their own.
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
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from pydantic_core import from_json

from ..bus import protocol as bus
from ..core.traits.builtin.http import METHODS
from .protocol.management import (
    SPARE_PLACES,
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


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    agent_count: int


# ============================================================================
# Helpers
# ============================================================================


def _check_response(resp: Any) -> None:
    """Raise a failed response as an HTTP error."""
    if not resp.success:
        raise HTTPException(status_code=_status(resp), detail=resp.error or "Unknown error")


def _status(failed: Any) -> int:
    """The HTTP status of a failed response: 400 if the failure is the agent's own."""
    if isinstance(failed, FailedResponse):
        return failed.status
    if isinstance(failed, bus.Response) and failed.not_asked:
        return 503
    if isinstance(failed, bus.Response) and failed.timed_out:
        return 504
    return 400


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
    _check_response(resp)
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
    _check_response(resp)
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
    _check_response(resp)
    return AgentInfoResponse(
        name=resp.name,
        status=resp.status,
        cycle_count=resp.cycle_count,
        last_run=resp.last_run,
        error=resp.error,
        schedule_interval=resp.schedule_interval,
    )


async def _forward(request: Request, name: str, message: bus.Request) -> Any:
    """The response of agent ``name`` to ``message``; the spare places stay free meanwhile."""
    forward = ForwardRequest(agent_name=name, request=message)
    resp = await _submit(request, forward, spare=SPARE_PLACES)
    _check_response(resp)
    return resp


async def _ask_agent(name: str, body: AskRequest, request: Request) -> AskResponse:
    """Ask an agent a question."""
    resp: bus.AskResponse = await _forward(request, name, bus.AskRequest(**body.model_dump()))
    return AskResponse(response=resp.response, session=resp.session)


async def _ask_agent_stream(name: str, body: AskRequest, request: Request) -> StreamingResponse:
    """Ask as ``/ask`` does, streaming the ask's steps as server-sent events.

    Events: ``step`` (``name``, ``data``) while the agent works, then
    ``answer`` (``response``, ``session``), or ``error`` (``detail``) when the
    ask fails after a step. A failure before any step is an HTTP error, as
    from ``/ask``.
    """
    _require_place(request, SPARE_PLACES)
    ask = bus.AskRequest(stream=True, **body.model_dump())
    chunks = request.app.state.ipc_channel.stream(ForwardRequest(agent_name=name, request=ask))
    with _no_answer_as_http_error():
        first = await anext(chunks)
    if not isinstance(first, bus.AskProgress) and not first.success:
        await chunks.aclose()
        _check_response(first)
    return StreamingResponse(_sse(first, chunks), media_type="text/event-stream")


async def _sse(first: Any, rest: AsyncGenerator[Any]) -> AsyncIterator[str]:
    """The chunks of a streamed ask's reply, as server-sent events; ``rest`` closed at the end."""
    try:
        yield _chunk_event(first)
        async for chunk in rest:
            yield _chunk_event(chunk)
    except TimeoutError:
        yield _event("error", {"detail": "no answer in time"})
    except (StoppedError, BacklogError) as e:  # the rest does not come
        yield _event("error", {"detail": str(e)})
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
    await _forward(request, name, bus.FeedbackRequest(message=body.message))
    return FeedbackResponse(success=True)


async def _agent_route(name: str, path: str, request: Request) -> JSONResponse:
    """A route of the agent's own, which answers with a status and a JSON body."""
    message = bus.HTTPRequest(
        method=request.method,
        path=f"/{path}",
        query=dict(request.query_params),
        body=await _json_body(request),
    )
    resp: bus.HTTPResponse = await _forward(request, name, message)
    return JSONResponse(resp.body, status_code=resp.status)


async def _json_body(request: Request) -> Any:
    """The JSON value that ``request`` brings; None if it brings nothing."""
    body = await request.body()
    if not body:
        return None
    sent_as = request.headers.get("content-type", "")
    if not _is_json(sent_as):
        detail = f"the body is not JSON: it was sent as {sent_as or 'no Content-Type'}"
        raise HTTPException(status_code=422, detail=detail)
    try:
        # Refuses, unlike json.loads(), what could not be sent on as JSON
        return from_json(body, allow_inf_nan=False)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=f"the body is not JSON: {e}") from None


def _is_json(content_type: str) -> bool:
    """Whether a body of ``content_type`` is JSON, as FastAPI has it for the other routes."""
    kind, _, subtype = content_type.partition(";")[0].strip().lower().partition("/")
    return kind == "application" and (subtype == "json" or subtype.endswith("+json"))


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
    # Last: the ones above come first. Left out of the API's description, as only the agent knows it
    router.add_api_route(
        "/agents/{name}/{path:path}", _agent_route, methods=[*METHODS], include_in_schema=False
    )

    return router

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Tests for management routes.

Requests go through httpx's ASGI transport on the test's own event loop: every handler is
``async def``, so no worker thread runs.
"""

from collections.abc import AsyncIterator
from typing import ClassVar
from unittest.mock import DEFAULT, AsyncMock

import httpx
import pytest
from appinfra.app.fastapi.runtime.ipc import IPCChannel
from appinfra.runtime import BacklogError, StoppedError
from fastapi import FastAPI

from llm_gent.bus.protocol import (
    AskProgress,
    AskResponse,
    FeedbackRequest,
    FeedbackResponse,
    HTTPRequest,
    HTTPResponse,
    Response,
)
from llm_gent.core.traits.builtin.http import METHODS, PLATFORM_ROUTES
from llm_gent.server.management import create_management_routes
from llm_gent.server.protocol.management import (
    SPARE_PLACES,
    FailedResponse,
    GetAgentResponse,
    ListAgentsResponse,
    MgmtHealthResponse,
    StartAgentResponse,
    StopAgentResponse,
)


pytestmark = pytest.mark.unit

NOT_FOUND = FailedResponse(id="1", status=404, error="Agent not found: nonexistent")


def _client(app: FastAPI) -> httpx.AsyncClient:
    """An HTTP client calling ``app`` in-process."""
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def _submit_contract(request, timeout=None):
    """``IPCChannel.submit``'s contract: the request first, carrying the id its reply gets."""
    if not hasattr(request, "id"):
        raise ValueError("Request must have an 'id' attribute")
    return DEFAULT


@pytest.fixture
def mock_ipc_channel():
    """An IPC channel that takes requests as appinfra's does and replies its return_value."""
    channel = AsyncMock(spec=IPCChannel)
    channel.submit.side_effect = _submit_contract
    channel.health_status = {"pending_requests": 0, "max_pending": 1 + SPARE_PLACES}
    return channel


@pytest.fixture
def app(mock_ipc_channel):
    """Create FastAPI app with routes and mock IPC channel."""
    app = FastAPI()
    app.state.ipc_channel = mock_ipc_channel
    app.include_router(create_management_routes())
    return app


@pytest.fixture
async def client(app) -> AsyncIterator[httpx.AsyncClient]:
    """Create test client."""
    async with _client(app) as client:
        yield client


class TestHealthRoute:
    """Tests for /health endpoint."""

    async def test_health_returns_ok(self, client, mock_ipc_channel):
        """Health endpoint returns ok status."""
        mock_ipc_channel.submit.return_value = MgmtHealthResponse(
            id="1", status="ok", agent_count=0
        )

        response = await client.get("/health")

        assert response.status_code == 200
        assert response.json() == {"status": "ok", "agent_count": 0}

    async def test_health_includes_agent_count(self, client, mock_ipc_channel):
        """Health endpoint includes agent count."""
        mock_ipc_channel.submit.return_value = MgmtHealthResponse(
            id="1", status="ok", agent_count=3
        )

        response = await client.get("/health")

        assert response.json()["agent_count"] == 3


class TestListAgentsRoute:
    """Tests for GET /agents endpoint."""

    async def test_list_empty(self, client, mock_ipc_channel):
        """List returns empty when no agents."""
        mock_ipc_channel.submit.return_value = ListAgentsResponse(id="1", agents=[])

        response = await client.get("/agents")

        assert response.status_code == 200
        assert response.json() == {"agents": []}

    async def test_list_returns_agents(self, client, mock_ipc_channel):
        """List returns all agents."""
        mock_ipc_channel.submit.return_value = ListAgentsResponse(
            id="1",
            agents=[
                {
                    "name": "agent1",
                    "status": "idle",
                    "cycle_count": 0,
                    "last_run": None,
                    "error": None,
                    "schedule_interval": None,
                },
                {
                    "name": "agent2",
                    "status": "running",
                    "cycle_count": 5,
                    "last_run": None,
                    "error": None,
                    "schedule_interval": None,
                },
            ],
        )

        response = await client.get("/agents")

        data = response.json()
        assert len(data["agents"]) == 2
        assert data["agents"][0]["name"] == "agent1"
        assert data["agents"][1]["name"] == "agent2"


class TestGetAgentRoute:
    """Tests for GET /agents/{name} endpoint."""

    async def test_get_existing_agent(self, client, mock_ipc_channel):
        """Get returns agent info."""
        mock_ipc_channel.submit.return_value = GetAgentResponse(
            id="1",
            name="test-agent",
            status="running",
            cycle_count=10,
            last_run=None,
            error=None,
            schedule_interval=None,
        )

        response = await client.get("/agents/test-agent")

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "test-agent"
        assert data["status"] == "running"

    async def test_get_nonexistent_agent(self, client, mock_ipc_channel):
        """Get returns 404 for nonexistent agent."""
        mock_ipc_channel.submit.return_value = NOT_FOUND

        response = await client.get("/agents/nonexistent")

        assert response.status_code == 404


class TestStartAgentRoute:
    """Tests for POST /agents/{name}/start endpoint."""

    async def test_start_agent(self, client, mock_ipc_channel):
        """Start transitions agent to running."""
        mock_ipc_channel.submit.return_value = StartAgentResponse(
            id="1",
            name="test",
            status="running",
            cycle_count=0,
            last_run=None,
            error=None,
            schedule_interval=None,
        )

        response = await client.post("/agents/test/start")

        assert response.status_code == 200
        assert response.json()["status"] == "running"

    async def test_start_nonexistent(self, client, mock_ipc_channel):
        """Start returns 404 for nonexistent agent."""
        mock_ipc_channel.submit.return_value = NOT_FOUND

        response = await client.post("/agents/nonexistent/start")

        assert response.status_code == 404

    async def test_start_invalid_state(self, client, mock_ipc_channel):
        """Start returns 400 for invalid state transition."""
        mock_ipc_channel.submit.return_value = StartAgentResponse(
            id="1", success=False, error="Invalid transition"
        )

        response = await client.post("/agents/test/start")

        assert response.status_code == 400


class TestStopAgentRoute:
    """Tests for POST /agents/{name}/stop endpoint."""

    async def test_stop_agent(self, client, mock_ipc_channel):
        """Stop transitions agent to stopped."""
        mock_ipc_channel.submit.return_value = StopAgentResponse(
            id="1",
            name="test",
            status="stopped",
            cycle_count=0,
            last_run=None,
            error=None,
            schedule_interval=None,
        )

        response = await client.post("/agents/test/stop")

        assert response.status_code == 200
        assert response.json()["status"] == "stopped"

    async def test_stop_nonexistent(self, client, mock_ipc_channel):
        """Stop returns 404 for nonexistent agent."""
        mock_ipc_channel.submit.return_value = NOT_FOUND

        response = await client.post("/agents/nonexistent/stop")

        assert response.status_code == 404


class TestAskAgentRoute:
    """Tests for POST /agents/{name}/ask endpoint."""

    async def test_ask_agent(self, client, mock_ipc_channel):
        """Ask returns agent response."""
        mock_ipc_channel.submit.return_value = AskResponse(id="1", response="Agent response")

        response = await client.post("/agents/test/ask", json={"question": "What time is it?"})

        assert response.status_code == 200
        assert response.json()["response"] == "Agent response"

    async def test_ask_carries_the_session(self, client, mock_ipc_channel):
        """The session goes to the agent, and the one the answer ran in comes back."""
        mock_ipc_channel.submit.return_value = AskResponse(
            id="1", response="Agent response", session="s-1"
        )

        response = await client.post(
            "/agents/test/ask", json={"question": "q", "session": "s-1", "kwargs": {"job": "j-1"}}
        )

        assert response.json()["session"] == "s-1"
        sent = mock_ipc_channel.submit.call_args[0][0]
        ask = sent.request
        assert (sent.agent_name, sent.id) == ("test", ask.id)
        assert (ask.session, ask.kwargs, ask.stream) == ("s-1", {"job": "j-1"}, False)

    async def test_ask_of_an_agent_without_chat_is_a_client_error(self, client, mock_ipc_channel):
        mock_ipc_channel.submit.return_value = AskResponse(
            id="1", success=False, error="agent test has no chat"
        )

        response = await client.post("/agents/test/ask", json={"question": "q"})

        assert response.status_code == 400

    async def test_ask_in_an_unknown_session_is_a_client_error(self, client, mock_ipc_channel):
        """An unknown session is a 400, not a missing agent."""
        mock_ipc_channel.submit.return_value = AskResponse(
            id="1", success=False, error="no session s-x"
        )

        response = await client.post("/agents/test/ask", json={"question": "q", "session": "s-x"})

        assert response.status_code == 400

    @pytest.mark.parametrize("error", ["model not found", "the model: internal server error"])
    async def test_an_agents_error_is_passed_on_whatever_it_says(
        self, client, mock_ipc_channel, error
    ):
        """Its text does not pick the status: no 404 for an agent that is there, no 500."""
        mock_ipc_channel.submit.return_value = AskResponse(id="1", success=False, error=error)

        response = await client.post("/agents/test/ask", json={"question": "q"})

        assert (response.status_code, response.json()) == (400, {"detail": error})

    async def test_a_failure_of_the_server_is_no_agents(self, client, mock_ipc_channel):
        failed = FailedResponse(id="1", status=500, error="Internal server error")
        mock_ipc_channel.submit.return_value = failed

        response = await client.post("/agents/test/ask", json={"question": "q"})

        assert response.status_code == 500

    async def test_ask_nonexistent(self, client, mock_ipc_channel):
        """Ask returns 404 for nonexistent agent."""
        mock_ipc_channel.submit.return_value = NOT_FOUND

        response = await client.post("/agents/nonexistent/ask", json={"question": "test"})

        assert response.status_code == 404

    async def test_ask_not_running(self, client, mock_ipc_channel):
        """Ask returns 400 for non-running agent."""
        mock_ipc_channel.submit.return_value = AskResponse(
            id="1", success=False, error="Agent not running"
        )

        response = await client.post("/agents/test/ask", json={"question": "test"})

        assert response.status_code == 400


def _stream(*chunks):
    """An IPC channel's ``stream`` replaying ``chunks`` under the request's id; its requests.

    An exception among them is raised in its place.
    """
    sent: list = []

    async def stream(request, timeout=None):
        sent.append(request)
        for chunk in chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk.model_copy(update={"id": request.id})

    return stream, sent


class TestAskStreamRoute:
    """Tests for POST /agents/{name}/ask/stream: the ask's steps as server-sent events."""

    async def test_the_steps_then_the_answer_stream_as_sse(self, client, mock_ipc_channel):
        mock_ipc_channel.stream, sent = _stream(
            AskProgress(id="", name="model_call", data={"iteration": 1}),
            AskResponse(id="", response="hello", session="s-1"),
        )

        response = await client.post("/agents/test/ask/stream", json={"question": "q"})

        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.text == (
            'event: step\ndata: {"name": "model_call", "data": {"iteration": 1}}\n\n'
            'event: answer\ndata: {"response": "hello", "session": "s-1"}\n\n'
        )
        assert sent[0].request.stream is True

    async def test_a_failure_before_any_step_is_an_http_error(self, client, mock_ipc_channel):
        mock_ipc_channel.stream, _ = _stream(NOT_FOUND)

        response = await client.post("/agents/ghost/ask/stream", json={"question": "q"})

        assert response.status_code == 404

    async def test_a_failure_after_a_step_is_an_error_event(self, client, mock_ipc_channel):
        mock_ipc_channel.stream, _ = _stream(
            AskProgress(id="", name="model_call"),
            AskResponse(id="", success=False, error="oops"),
        )

        response = await client.post("/agents/test/ask/stream", json={"question": "q"})

        assert response.text.endswith('event: error\ndata: {"detail": "oops"}\n\n')

    @pytest.mark.parametrize(
        ("error", "detail"),
        [
            (StoppedError("the server is stopping"), "the server is stopping"),
            (BacklogError("too slow"), "too slow"),
            (TimeoutError("channel not ready"), "no answer in time"),
        ],
    )
    async def test_a_reply_that_breaks_off_after_a_step_is_one_too(
        self, client, mock_ipc_channel, error, detail
    ):
        mock_ipc_channel.stream, _ = _stream(AskProgress(id="", name="model_call"), error)

        response = await client.post("/agents/test/ask/stream", json={"question": "q"})

        assert response.text.endswith(f'event: error\ndata: {{"detail": "{detail}"}}\n\n')


class TestNoAnswer:
    """The hub does not answer: the status says whether to try again."""

    TO_AN_AGENT: ClassVar = [
        ("/agents/test/ask", {"question": "q"}),
        ("/agents/test/ask/stream", {"question": "q"}),
        ("/agents/test/feedback", {"message": "ok"}),
        ("/agents/test/notes", {"text": "hi"}),
    ]

    @pytest.mark.parametrize(
        ("error", "status"),
        [(StoppedError("the server is stopping"), 503), (TimeoutError(), 504)],
    )
    @pytest.mark.parametrize(("path", "body"), TO_AN_AGENT)
    async def test_a_stop_and_a_timeout(self, client, mock_ipc_channel, path, body, error, status):
        mock_ipc_channel.submit.side_effect = error
        mock_ipc_channel.stream, _ = _stream(error)

        assert (await client.post(path, json=body)).status_code == status

    @pytest.mark.parametrize(
        ("why", "status"), [({"timed_out": True}, 504), ({"not_asked": True}, 503), ({}, 400)]
    )
    @pytest.mark.parametrize(("path", "body"), TO_AN_AGENT)
    async def test_what_the_hub_says_of_the_agent(
        self, client, mock_ipc_channel, path, body, why, status
    ):
        """It may give an agent up before the web server does, or not reach it at all."""
        failed = Response(id="1", success=False, error="no word", **why)
        mock_ipc_channel.submit.return_value = failed
        mock_ipc_channel.stream, _ = _stream(failed)

        response = await client.post(path, json=body)

        assert (response.status_code, response.json()) == (status, {"detail": "no word"})

    @pytest.mark.parametrize(("path", "body"), TO_AN_AGENT)
    async def test_past_the_limit_no_agent_is_asked(self, client, mock_ipc_channel, path, body):
        mock_ipc_channel.health_status["pending_requests"] = 1
        mock_ipc_channel.stream, sent = _stream()

        response = await client.post(path, json=body)

        assert (response.status_code, response.headers["retry-after"]) == (503, "1")
        assert (sent, mock_ipc_channel.submit.call_count) == ([], 0)

    async def test_past_the_limit_the_rest_has_the_spare_places(self, client, mock_ipc_channel):
        healthy = MgmtHealthResponse(id="1", status="ok", agent_count=1)
        mock_ipc_channel.submit.return_value = healthy

        statuses = []
        for pending in (SPARE_PLACES, 1 + SPARE_PLACES):
            mock_ipc_channel.health_status["pending_requests"] = pending
            statuses.append((await client.get("/health")).status_code)

        assert statuses == [200, 503]


class TestFeedbackRoute:
    """Tests for POST /agents/{name}/feedback endpoint."""

    async def test_feedback(self, client, mock_ipc_channel):
        """Feedback returns success."""
        mock_ipc_channel.submit.return_value = FeedbackResponse(id="1")

        response = await client.post("/agents/test/feedback", json={"message": "Good job!"})

        assert response.status_code == 200
        assert response.json()["success"] is True
        sent = mock_ipc_channel.submit.call_args[0][0]
        assert sent.agent_name == "test"
        assert sent.request == FeedbackRequest(id=sent.id, message="Good job!")

    async def test_feedback_nonexistent(self, client, mock_ipc_channel):
        """Feedback returns 404 for nonexistent agent."""
        mock_ipc_channel.submit.return_value = NOT_FOUND

        response = await client.post("/agents/nonexistent/feedback", json={"message": "test"})

        assert response.status_code == 404


class TestAnAgentsOwnRoutes:
    """Every other path under /agents/{name} is the agent's: it gets the request as it is."""

    @pytest.fixture
    def reply(self, mock_ipc_channel):
        """What the agent answers."""
        mock_ipc_channel.submit.return_value = HTTPResponse(id="1", status=409, body={"a": [1]})

    @pytest.mark.parametrize("method", METHODS)
    async def test_the_request_goes_to_the_agent(self, client, mock_ipc_channel, reply, method):
        url = "/agents/test/v1/notes/a%20b?limit=5&tag=x"

        response = await client.request(method, url, json={"text": "hi"})

        assert (response.status_code, response.json()) == (409, {"a": [1]})
        sent = mock_ipc_channel.submit.call_args[0][0]
        assert sent.agent_name == "test"
        assert sent.request == HTTPRequest(
            id=sent.id,
            method=method,
            path="/v1/notes/a b",
            query={"limit": "5", "tag": "x"},
            body={"text": "hi"},
        )

    async def test_one_without_a_body(self, client, mock_ipc_channel, reply):
        await client.get("/agents/test/notes")

        assert mock_ipc_channel.submit.call_args[0][0].request.body is None

    @pytest.mark.parametrize(
        "body",
        [
            b"hi",
            b"\xff",
            b"[" * 5000 + b"]" * 5000,
            b'{"text": "\\ud800"}',
            b'{"n": NaN}',
            b"[-Infinity]",
        ],
        ids=["text", "no UTF-8", "too deep", "half a character pair", "not a number", "infinite"],
    )
    async def test_a_body_that_is_no_json_is_refused(self, client, mock_ipc_channel, reply, body):
        """Nor does one reach the agent that could not be sent on, or back, as JSON."""
        headers = {"Content-Type": "application/json"}
        response = await client.post("/agents/test/notes", content=body, headers=headers)

        assert response.status_code == 422
        assert response.json()["detail"].startswith("the body is not JSON: ")
        mock_ipc_channel.submit.assert_not_called()

    @pytest.mark.parametrize("kind", ["text/plain", "application/x-www-form-urlencoded", None])
    async def test_json_that_is_not_sent_as_such_is_refused(
        self, client, mock_ipc_channel, reply, kind
    ):
        """As it is at the platform's routes, such as the one for feedback."""
        headers = {"Content-Type": kind} if kind else {}
        for path in ("/agents/test/feedback", "/agents/test/notes"):
            response = await client.post(path, content=b'{"message": "hi"}', headers=headers)

            assert response.status_code == 422, path
        assert (kind or "no Content-Type") in response.json()["detail"]
        mock_ipc_channel.submit.assert_not_called()

    @pytest.mark.parametrize(
        "kind", ["application/json; charset=utf-8", "Application/JSON", "application/vnd.api+json"]
    )
    async def test_every_kind_of_json_goes_to_the_agent(
        self, client, mock_ipc_channel, reply, kind
    ):
        headers = {"Content-Type": kind}
        await client.post("/agents/test/notes", content=b'{"text": "hi"}', headers=headers)

        assert mock_ipc_channel.submit.call_args[0][0].request.body == {"text": "hi"}

    async def test_an_agent_that_is_not_there(self, client, mock_ipc_channel):
        mock_ipc_channel.submit.return_value = NOT_FOUND

        assert (await client.get("/agents/nonexistent/notes")).status_code == 404

    def test_the_rest_are_the_ones_an_agent_cannot_have(self):
        """What the trait refuses an agent is what the web server answers itself."""
        own = "/agents/{name}/{path:path}"
        routes = {
            (method, route.path.removeprefix("/agents/{name}"))
            for route in create_management_routes().routes
            if route.path.startswith("/agents/{name}/") and route.path != own
            for method in route.methods
        }

        assert routes == PLATFORM_ROUTES

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Real requests to the web servers: an agent's own, and the one of ``llm-gent serve``."""

import contextlib
import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
from appinfra import DotDict
from appinfra.runtime import Runtime
from fastapi import APIRouter

from llm_gent.cli.tools.serve import ServeTool
from llm_gent.core.traits.builtin.http import HTTPConfig, HTTPTrait

from ._hub import hub_on_a_free_port
from ._ports import serve_on_a_free_port
from ._zmq import holds, send_until
from .test_hub import _echo_config, _start_server


pytestmark = [pytest.mark.integration, pytest.mark.timeout(60, method="thread")]


class _Handler:
    """Completes every query with itself; fails on "fail"."""

    def complete(self, query: str, system_prompt: str | None) -> SimpleNamespace:
        if query == "fail":
            raise RuntimeError("no completion")
        return SimpleNamespace(id="r-1", content=f"about {query}", model="m", tokens_used=3)


def _own_routes() -> APIRouter:
    """Routes an agent brings itself: "/own"."""
    router = APIRouter()
    router.add_api_route("/own", lambda: "its own")
    return router


@contextlib.contextmanager
def _served(agent: SimpleNamespace) -> Generator[httpx.Client]:
    """A client of the agent's server, which runs meanwhile."""

    def serve(port: int) -> HTTPTrait:
        trait = HTTPTrait(agent, HTTPConfig(port=port), _Handler())  # type: ignore[arg-type]
        trait.on_start()
        return trait

    trait = serve_on_a_free_port(serve)
    try:
        with httpx.Client(base_url=trait.url or "", timeout=10.0) as client:
            yield client
    finally:
        trait.on_stop()


class TestAnAgentsServer:
    """``HTTPTrait`` serves the agent it belongs to."""

    @pytest.fixture
    def http(self, test_logger) -> Generator[httpx.Client]:
        """A client of the agent's server."""
        with _served(SimpleNamespace(name="a", lg=test_logger)) as client:
            yield client

    def test_routes_of_the_agents_own_are_served(self, test_logger):
        agent = SimpleNamespace(name="a", lg=test_logger, create_routes=_own_routes)

        with _served(agent) as client:
            assert client.get("/own").json() == "its own"

    def test_its_health_names_the_agent(self, http):
        assert http.get("/v1/health").json()["agent_name"] == "a"

    def test_a_completion_is_the_handlers(self, http):
        response = http.post("/v1/complete", json={"id": "1", "query": "cats"})

        assert response.json()["content"] == "about cats"

    def test_a_failed_completion_is_a_server_error(self, http):
        response = http.post("/v1/complete", json={"id": "1", "query": "fail"})

        assert (response.status_code, response.json()["detail"]) == (500, "no completion")


class TestServe:
    """``llm-gent serve`` answers for the agents of its hub."""

    @pytest.fixture
    def http(self, test_logger, monkeypatch) -> Generator[httpx.Client]:
        """A client of the server, whose hub has one agent, "a", which completes three cycles."""
        monkeypatch.setattr(ServeTool, "lg", test_logger)
        with contextlib.ExitStack() as started:  # stops what has started, also when a step fails
            runtime = started.enter_context(Runtime(test_logger))
            hub, bus_port = started.enter_context(hub_on_a_free_port(runtime))
            hub.start_agent("a", DotDict(_echo_config("a", "thread") | {"own_cycles": True}))
            server, url = _start_server(bus_port)
            started.callback(server.stop)
            stopped = threading.Event()
            with ThreadPoolExecutor(1) as pool, httpx.Client(base_url=url, timeout=10.0) as client:
                loop = pool.submit(ServeTool()._ipc_loop, hub, server.inbox, 10.0, stopped.is_set)
                yield client
                stopped.set()
                loop.result(10.0)

    def test_its_agents_are_listed(self, http):
        assert [a["name"] for a in http.get("/agents").json()["agents"]] == ["a"]

    def test_an_agents_status_cycles_and_last_run_are_told(self, http):
        send_until(
            lambda: None, holds(lambda: http.get("/agents/a").json().get("cycle_count") == 3)
        )

        agent = http.get("/agents/a").json()
        assert agent["status"] == "healthy"
        assert agent["last_run"] is not None

    def test_an_ask_is_answered_by_the_agent(self, http):
        response = http.post("/agents/a/ask", json={"question": "hello"})

        assert response.json() == {"response": "a: hello", "session": "s"}

    def test_a_streamed_ask_gives_the_steps_then_the_answer(self, http):
        response = http.post("/agents/a/ask/stream", json={"question": "hello"})

        events = [line for line in response.text.splitlines() if line.startswith("event: ")]
        assert events == ["event: step", "event: answer"]

    def test_an_unknown_agent_is_not_found(self, http):
        assert http.post("/agents/b/ask", json={"question": "hello"}).status_code == 404
        assert http.post("/agents/b/stop").status_code == 404

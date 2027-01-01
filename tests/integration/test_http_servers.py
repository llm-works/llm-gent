# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Real requests to the web servers: an agent's own, and the platform's."""

import contextlib
import os
import signal
import socket
from collections.abc import Generator
from types import SimpleNamespace

import httpx
import pytest
from appinfra import DotDict
from appinfra.app.fastapi import StartError
from appinfra.runtime import Runtime
from appinfra.service import Services
from fastapi import APIRouter

from llm_gent import PlatformFactory, RunningPlatform
from llm_gent.bus.transport import ZMQWorkerBus
from llm_gent.core.traits.builtin.http import HTTPConfig, HTTPTrait
from llm_gent.runtime import AgentRunner
from tests.unit.test_runner import MockHandler

from ._ports import bind_on_a_free_port, serve_on_a_free_port
from ._web import health, held_ask, served_platform
from ._zmq import holds, send_until
from .test_hub import _Echo, _echo_config


pytestmark = [pytest.mark.integration, pytest.mark.timeout(60, method="thread")]

#: Seconds until what hangs fails its test.
LIMIT = 20.0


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


class TestThePlatforms:
    """A platform with ``http`` settings answers for the agents of its hub, at one address."""

    @pytest.fixture
    def served(self, test_logger) -> Generator[tuple[RunningPlatform, httpx.Client]]:
        """A platform with one agent, "a", which completes three cycles, and a client of it."""
        with (
            served_platform(test_logger) as (platform, url),
            httpx.Client(base_url=url, timeout=LIMIT) as client,
        ):
            platform.hub.start_agent(
                "a", DotDict(_echo_config("a", "thread") | {"own_cycles": True})
            )
            yield platform, client

    @pytest.fixture
    def platform(self, served) -> RunningPlatform:
        return served[0]

    @pytest.fixture
    def http(self, served) -> httpx.Client:
        return served[1]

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

    def test_an_agent_takes_feedback(self, http):
        response = http.post("/agents/a/feedback", json={"message": "well done"})

        assert (response.status_code, response.json()) == (200, {"success": True})

    def test_an_agent_is_stopped(self, http):
        response = http.post("/agents/a/stop")

        assert (response.status_code, response.json()["status"]) == (200, "stopped")
        assert http.post("/agents/a/ask", json={"question": "hello"}).status_code == 404

    def test_the_others_are_answered_while_one_agent_works(self, platform, http):
        platform.hub.start_agent("b", _echo_config("b", "process"))

        with held_ask(http):
            assert http.get("/health").json() == {"status": "ok", "agent_count": 2}
            answer = http.post("/agents/b/ask", json={"question": "hello"}).json()

        assert answer["response"] == "b: hello"

    def test_its_stop_lets_an_ask_finish_and_takes_no_other(self, platform, http):
        with held_ask(http) as reply:
            platform.retire()
            send_until(lambda: None, holds(lambda: health(http) == 503))
            assert platform.running

            _Echo.release.set()

            assert "event: answer" in reply
            platform.wait()

    def test_an_agent_of_another_program_joins_with_no_more_than_its_url(
        self, platform, http, test_logger
    ):
        with Runtime(test_logger) as rt:
            services = Services.start(rt)
            bus = ZMQWorkerBus.discover(test_logger, str(http.base_url))
            services.spawn(bus)
            services.spawn(AgentRunner(test_logger, MockHandler(), "other", bus)).wait_ready()

            response = http.post("/agents/other/ask", json={"question": "hi"})

        assert response.json()["response"] == "test answer"


def test_past_the_limit_of_requests_under_way_no_agent_is_asked(test_logger):
    """The health and a stop still get through."""
    limit = {"max_pending": 1}
    with (
        served_platform(test_logger, ipc=limit) as (platform, url),
        httpx.Client(base_url=url, timeout=LIMIT) as http,
    ):
        for name in ("a", "b"):
            platform.hub.start_agent(name, _echo_config(name, "thread"))

        with held_ask(http):
            refused = http.post("/agents/b/ask", json={"question": "hello"})
            assert (refused.status_code, refused.headers["retry-after"]) == (503, "1")
            assert http.get("/health").status_code == 200
            assert http.post("/agents/b/stop").status_code == 200


def _kill_the_web_server(platform: RunningPlatform) -> None:
    """Kill its process; returns once that has ended."""
    run = platform._service._opened.web._server
    os.kill(run.process.detail().pid, signal.SIGKILL)
    assert run.join(LIMIT)


def test_a_web_server_that_dies_is_back_at_the_same_address(test_logger):
    with (
        served_platform(test_logger, restart_delay=0.01) as (platform, url),
        httpx.Client(base_url=url, timeout=LIMIT) as http,
    ):
        _kill_the_web_server(platform)

        send_until(lambda: None, holds(lambda: health(http) == 200), timeout=LIMIT)


def test_a_web_server_down_for_good_ends_the_platform_with_an_error(test_logger):
    with (
        pytest.raises(RuntimeError, match="web has ended"),
        served_platform(test_logger, auto_restart=False) as (platform, _),
    ):
        _kill_the_web_server(platform)
        platform.wait()


def test_a_port_in_use_fails_the_start_and_leaves_nothing_open(test_logger):
    """The port of the bus, which has started before, is free again."""
    with socket.create_server(("127.0.0.1", 0)) as taken:
        web_port = taken.getsockname()[1]

        def start(bus_port: int) -> None:
            http = {"host": "127.0.0.1", "port": web_port}
            hub = {"router_port": bus_port, "shutdown_grace_secs": 0.0}
            with pytest.raises(StartError, match="address already in use"):
                PlatformFactory(test_logger).create({"hub": hub, "http": http})
            with PlatformFactory(test_logger).create({"hub": hub}):
                pass

        bind_on_a_free_port(start)

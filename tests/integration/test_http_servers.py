# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""Real requests to a platform's web server, and through it to the agents of its hub."""

import os
import signal
import socket
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from appinfra import DotDict
from appinfra.app.fastapi import StartError
from appinfra.log import Logger
from appinfra.runtime import Runtime
from appinfra.service import Services
from llm_infer.client import ChatResponse, EmbeddingClient, EmbeddingResult
from llm_infer.client import Factory as LLMClientFactory

from llm_gent import HTTPBinding, PlatformFactory, RunningPlatform
from llm_gent.bus.transport import ZMQWorkerBus
from llm_gent.core._platform import factory as platform_factory
from llm_gent.runtime import AgentRunner
from tests.unit.test_runner import MockHandler

from ._ports import bind_on_a_free_port
from ._web import health, held_ask, served_platform
from ._zmq import holds, send_until
from .test_hub import _Echo, _echo_config, _echo_note


pytestmark = [pytest.mark.integration, pytest.mark.timeout(60, method="thread")]

#: Seconds until what hangs fails its test.
LIMIT = 20.0


@contextmanager
def _join(lg: Logger, url: str, name: str, http: HTTPBinding | None) -> Generator[None]:
    """An agent ``name`` of another program, which knows no more of the platform than its URL."""
    with Runtime(lg) as rt:
        services = Services.start(rt)
        bus = ZMQWorkerBus.discover(lg, url)
        services.spawn(bus)
        services.spawn(AgentRunner(lg, MockHandler(), name, bus, http=http)).wait_ready()
        yield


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

    def test_an_agent_of_another_program_is_asked_too(self, http, test_logger):
        with _join(test_logger, str(http.base_url), "other", HTTPBinding(test_logger)):
            response = http.post("/agents/other/ask", json={"question": "hi"})

        assert response.json()["response"] == "test answer"

    @pytest.mark.parametrize("place", ["thread", "process", "another program"])
    def test_an_agents_own_route_is_called_where_the_agent_is(
        self, platform, http, test_logger, place
    ):
        with ExitStack() as stack:
            if place == "another program":
                routes = HTTPBinding(test_logger)
                routes.route("PUT", "/notes/{day}", _echo_note)
                stack.enter_context(_join(test_logger, str(http.base_url), "b", routes))
            else:
                platform.hub.start_agent("b", _echo_config("b", place))

            noted = http.put("/agents/b/notes/may%201?draft=1", json={"text": "hi"})
            refused = http.put("/agents/b/notes/monday", json="taken")
            unknown = http.get("/agents/b/notes/monday")

        called_with = {"args": {"draft": "1", "day": "may 1"}, "body": {"text": "hi"}}
        assert (noted.status_code, noted.json()) == (200, called_with)
        assert (refused.status_code, refused.json()) == (409, {"detail": "there is one"})
        detail = "the agent has no route GET /notes/monday"
        assert (unknown.status_code, unknown.json()) == (404, {"detail": detail})

    @pytest.mark.parametrize("place", ["the hub's program", "another program"])
    def test_one_without_the_trait_is_only_listed_and_stopped(
        self, platform, http, test_logger, place
    ):
        with ExitStack() as stack:
            if place == "another program":
                stack.enter_context(_join(test_logger, str(http.base_url), "b", None))
            else:
                platform.hub.start_agent("b", DotDict(_echo_config("b", "thread") | {"http": None}))

            answers = [
                http.post("/agents/b/ask", json={"question": "hello"}),
                http.post("/agents/b/ask/stream", json={"question": "hello"}),
                http.post("/agents/b/feedback", json={"message": "well done"}),
                http.put("/agents/b/notes/monday", json="hi"),
            ]
            assert {(a.status_code, a.json()["detail"]) for a in answers} == {
                (404, "agent b does not answer over HTTP: it has no HTTPTrait")
            }
            assert http.get("/agents/b").json()["status"] == "healthy"
            assert http.post("/agents/b/stop").json()["status"] == "stopped"


@pytest.fixture
def default_agent(
    test_logger, pg_isolated, pg_test_config, pg_test_schema, monkeypatch
) -> Generator[httpx.Client]:
    """A client of a default agent, its model scripted, with a memory in which all is alike."""
    alike = EmbeddingResult([1.0, 0.0, 0.0], "m", 3, None)
    embedder = MagicMock(spec=EmbeddingClient, model="m", **{"embed.return_value": alike})
    monkeypatch.setattr(platform_factory, "_embedder", lambda *_: embedder)
    llm = LLMClientFactory(test_logger).scripted(lambda _request: ChatResponse(content="Hello!"))
    memory = {"db": dict(pg_test_config), "schema": {"name": pg_test_schema}}
    with served_platform(test_logger, llm, memory) as (platform, url):
        config = {"identity": {"name": "d"}, "execution": "thread", "http": {}}
        tools = {"remember": {}, "recall": {}}  # they give it a memory
        platform.hub.start_agent("d", DotDict(config | {"tools": tools}))
        with httpx.Client(base_url=f"{url}/agents/d", timeout=LIMIT) as client:
            yield client


def test_every_route_of_the_default_agent_answers(default_agent):
    """Its memory keeps what it is told, and a completion can be given feedback on."""

    def call(method: str, path: str, **given: Any) -> Any:
        response = default_agent.request(method, path, **given)
        assert response.status_code == 200, response.text
        return response.json()

    completed = call("POST", "/v1/complete", json={"query": "Hi"})
    assert completed["content"] == "Hello!"
    feedback = {"response_id": completed["response_id"], "signal": "positive"}
    assert call("POST", "/v1/feedback", json=feedback) == {"success": True}

    fact_id = call("POST", "/v1/remember", json={"fact": "Likes tea", "category": "taste"})[
        "fact_id"
    ]
    [found] = call("POST", "/v1/recall", json={"query": "drinks"})["facts"]
    assert found == {
        "fact_id": fact_id,
        "content": "Likes tea",
        "category": "taste",
        "similarity": 1.0,
    }
    assert call("DELETE", f"/v1/facts/{fact_id}") == {"success": True}
    assert call("POST", "/v1/recall", json={"query": "drinks"}) == {"facts": []}

    assert call("GET", "/insights", params={"limit": 3}) == {"insights": []}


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

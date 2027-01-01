# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The HTTP trait: an agent opts in with it, and answers requests at routes of its own."""

import math
from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock

import pytest
from appinfra.runtime import StoppedError
from pydantic import BaseModel

from llm_gent import HTTPBinding, HTTPCall, HTTPError, HTTPTrait
from llm_gent.agents.default import Factory as DefaultFactory
from llm_gent.bus.protocol import HTTPRequest
from llm_gent.core.agent import Agent
from llm_gent.core.errors import ConfigError
from llm_gent.server.config import AgentServerConfig
from tests.helpers import make_platform, make_test_logger


pytestmark = pytest.mark.unit

LG = make_test_logger()


@pytest.fixture
def lg() -> MagicMock:
    """The agent's logger."""
    return MagicMock()


@pytest.fixture
def http(lg) -> HTTPBinding:
    """An agent's binding, without routes."""
    return HTTPBinding(lg)


def _answer(
    http: HTTPBinding, method: str, path: str, body: Any = None, **query: str
) -> tuple[int, Any]:
    """The status and the body that a request gets."""
    request = HTTPRequest(method=method, path=path, query=query, body=body)
    response = http.answer(request)
    assert (response.id, response.success) == (request.id, True)
    return response.status, response.body


class _Score(BaseModel):
    """What a route may return."""

    score: float


class TestRoutes:
    def test_a_route_gets_the_parameters_and_the_body(self, http):
        http.route("PUT", "/notes/{day}", lambda call: [call.args, call.body])

        answer = _answer(http, "PUT", "/notes/monday", {"text": "hi"}, draft="1")

        assert answer == (200, [{"day": "monday", "draft": "1"}, {"text": "hi"}])

    def test_a_parameter_of_the_path_wins_over_the_querys(self, http):
        http.route("GET", "/notes/{day}", lambda call: call.args["day"])

        assert _answer(http, "GET", "/notes/monday", day="friday") == (200, "monday")

    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("GET", "/other"),
            ("POST", "/notes/monday"),
            ("GET", "/notes/"),
            ("GET", "/notes/monday/first"),
            ("GET", "/v1xnotes"),
            ("GET", "/v1.notes\n"),
        ],
    )
    def test_without_a_route_the_status_is_404(self, http, method, path):
        for route in ("/notes/{day}", "/v1.notes"):
            http.route("GET", route, lambda _: "found")

        detail = f"the agent has no route {method} {path}"
        assert _answer(http, method, path) == (404, {"detail": detail})

    def test_the_first_that_matches_is_called(self, http):
        http.route("GET", "/notes/latest", lambda _: "latest")
        http.route("GET", "/notes/{day}", lambda _: "day")

        assert _answer(http, "GET", "/notes/latest") == (200, "latest")

    def test_one_for_the_same_method_and_path_replaces_it(self, http):
        for answer in ("old", "new"):
            http.route("GET", "/notes", MagicMock(return_value=answer))

        assert _answer(http, "GET", "/notes") == (200, "new")

    def test_its_result_is_sent_as_json(self, http):
        @dataclass
        class Found:
            score: float

        class Notes(BaseModel):
            found: list[Found]

        http.route("GET", "/notes", lambda _: Notes(found=[Found(0.5)]))

        assert _answer(http, "GET", "/notes") == (200, {"found": [{"score": 0.5}]})

    @pytest.mark.parametrize(
        "wrap", [lambda score: {"score": score}, lambda score: _Score(score=score)]
    )
    def test_a_number_that_json_does_not_have_is_null(self, http, wrap):
        http.route("GET", "/score", lambda _: wrap(math.nan))

        assert _answer(http, "GET", "/score") == (200, {"score": None})

    @pytest.mark.parametrize("path", ["/start", "/stop", "/ask", "/ask/stream", "/feedback"])
    def test_the_platforms_routes_are_refused(self, http, path):
        with pytest.raises(ValueError, match=f"POST {path} is the same for every agent"):
            http.route("POST", path, lambda _: None)

        http.route("GET", path, lambda _: "its own")
        assert _answer(http, "GET", path) == (200, "its own")

    @pytest.mark.parametrize(
        ("method", "path", "error"),
        [
            ("get", "/notes", "a route's method is one of GET, .*, not 'get'"),
            ("HEAD", "/notes", "not 'HEAD'"),
            ("GET", "notes", "starts with a slash, unlike 'notes'"),
            ("GET", "/{day}/{day}", "cannot be '/{day}/{day}'"),
            ("GET", "/{1st}", "cannot be '/{1st}'"),
        ],
    )
    def test_what_no_request_could_reach_is_refused(self, http, method, path, error):
        with pytest.raises(ValueError, match=error):
            http.route(method, path, lambda _: None)


class TestFailures:
    def test_an_http_error_gives_its_status_and_detail(self, http, lg):
        http.route("GET", "/notes", MagicMock(side_effect=HTTPError(409, {"busy": math.inf})))

        assert _answer(http, "GET", "/notes") == (409, {"detail": {"busy": None}})
        lg.warning.assert_not_called()

    @pytest.mark.parametrize("status", [200, 302, 600])
    def test_its_status_is_an_errors(self, status):
        with pytest.raises(ValueError, match=f"from 400 to 599, not {status}"):
            HTTPError(status, "fine")

    def test_any_other_failure_is_logged_and_not_told(self, http, lg):
        failure = RuntimeError("secret")
        http.route("GET", "/notes", MagicMock(side_effect=failure))

        assert _answer(http, "GET", "/notes") == (500, {"detail": "the agent has failed to answer"})
        extra = {"method": "GET", "path": "/notes", "exception": failure}
        lg.warning.assert_called_once_with("http route failed", extra=extra)

    def test_a_result_that_is_no_json_is_such_a_failure(self, http, lg):
        http.route("GET", "/notes", lambda _: object())

        assert _answer(http, "GET", "/notes")[0] == 500
        lg.warning.assert_called_once()

    def test_a_stop_of_its_task_ends_the_request(self, http):
        http.route("GET", "/notes", MagicMock(side_effect=StoppedError("stopped")))

        with pytest.raises(StoppedError):
            _answer(http, "GET", "/notes")


class _Note(BaseModel):
    """What the routes below take."""

    day: int
    text: str = ""


class TestParsing:
    def test_the_arguments_and_the_body_as_a_model(self):
        call = HTTPCall({"day": "3"}, {"day": 4, "text": "hi"})

        assert call.args_as(_Note) == _Note(day=3)
        assert call.body_as(_Note) == _Note(day=4, text="hi")

    @pytest.mark.parametrize(
        ("body", "where"), [({"day": "x"}, ["day"]), ({}, ["day"]), (None, []), ([1], [])]
    )
    def test_what_does_not_fit_is_a_422_that_says_why(self, http, body, where):
        http.route("POST", "/notes", lambda call: call.body_as(_Note))

        status, answer = _answer(http, "POST", "/notes", body)

        assert status == 422
        assert [error["loc"] for error in answer["detail"]] == [where]


class _Noted(Agent):
    """An agent whose class has a route."""

    def define_routes(self, http: HTTPBinding) -> None:
        """Tell its name."""
        http.route("GET", "/name", lambda _: self.name)


class TestBinding:
    """Each agent has its own routes; the trait on the platform is one for all."""

    @staticmethod
    def _agent(kind: type[Agent], name: str) -> Agent:
        return kind(LG, make_platform(LG), {"identity": {"name": name}})

    def test_an_agents_class_defines_its_routes(self):
        for name in ("a", "b"):
            agent = self._agent(_Noted, name)
            agent.use(HTTPTrait)

            assert _answer(agent.require(HTTPTrait), "GET", "/name") == (200, name)

    def test_an_agent_adds_to_them(self):
        one, other = self._agent(Agent, "a"), self._agent(Agent, "b")
        for agent in (one, other):
            agent.use(HTTPTrait)

        one.require(HTTPTrait).route("GET", "/name", lambda _: "a")

        assert _answer(one.require(HTTPTrait), "GET", "/name") == (200, "a")
        assert _answer(other.require(HTTPTrait), "GET", "/name")[0] == 404

    def test_an_agent_that_does_not_use_it_has_none(self):
        assert self._agent(_Noted, "a").get(HTTPTrait) is None


class TestConfig:
    """A prompt agent's ``http`` section gives it the trait."""

    @staticmethod
    def _agent(**sections: Any) -> Agent:
        return DefaultFactory(make_platform(LG)).from_config(
            {"identity": {"name": "a"}, **sections}
        )

    @pytest.mark.parametrize(
        ("sections", "used"),
        [({"http": {}}, True), ({"http": None}, False), ({}, False)],
        ids=["empty section", "null", "no section"],
    )
    def test_the_section_binds_it(self, sections, used):
        assert self._agent(**sections).has(HTTPTrait) is used

    @pytest.mark.parametrize(
        "sections",
        [{}, {"traits": {"required": []}}, {"traits": {"required": ["http"]}}],
        ids=["alone", "trait not required", "trait required"],
    )
    def test_the_section_has_no_settings(self, sections):
        """An address in it would be ignored: it is the web server's."""
        with pytest.raises(ConfigError, match="http section has no settings"):
            self._agent(http={"port": 8081}, **sections)

    @pytest.mark.parametrize("kind", ["prompt", "programmatic"])
    def test_the_server_passes_the_section_on(self, kind):
        raw = {"type": kind, "task": {"description": "answer"}, "http": {}}
        config = AgentServerConfig.from_dict({"agents": {"a": raw}}).agents["a"]

        assert config.factory_config("a")["http"] == {}

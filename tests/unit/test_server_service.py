# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The web service answering requests from the HTTP process: the agent's reply, as is."""

from unittest.mock import MagicMock

import pytest
from appinfra.app.fastapi import ApiConfig
from appinfra.runtime import StoppedError

from llm_gent.bus.protocol import AskProgress, AskRequest, AskResponse
from llm_gent.bus.protocol import Response as BusResponse
from llm_gent.hub import HubConfig
from llm_gent.server.protocol.management import (
    FailedResponse,
    ForwardRequest,
    GetAgentRequest,
    MgmtHealthRequest,
    StopAgentRequest,
    StopAgentResponse,
)
from llm_gent.server.service import WebService


pytestmark = pytest.mark.unit

RESPONSE_TIMEOUT = 45.0

NOT_FOUND = FailedResponse(id="r-1", status=404, error="Agent not found: a")
FAILED = FailedResponse(id="r-1", status=500, error="Internal server error")


@pytest.fixture
def hub() -> MagicMock:
    return MagicMock()


@pytest.fixture
def web(hub) -> WebService:
    """The service as setup() leaves it, with nothing that runs."""
    config = ApiConfig(response_timeout=RESPONSE_TIMEOUT)
    service = WebService(MagicMock(), config, hub, HubConfig(stop_timeout=3.0))
    service._requests, service._services, service._taking = MagicMock(), MagicMock(), MagicMock()
    return service


def _answer(web: WebService, request, *, caller_leaves: bool = False) -> list:
    """The replies that ``request`` gets, the last of them final."""
    inbox = MagicMock()
    inbox.reply.return_value = not caller_leaves
    web._answer(inbox, "key", request)
    calls = inbox.reply.call_args_list
    assert {c.args[0] for c in calls} == {"key"}
    assert [c.kwargs["final"] for c in calls] == [False] * (len(calls) - 1) + [not caller_leaves]
    return [c.args[1] for c in calls]


def _told(inbox: MagicMock) -> str:
    """What the caller of a request is told that the stop has ended."""
    inbox.reply.assert_not_called()
    [call] = inbox.fail.call_args_list
    key, error = call.args
    assert (key, type(error)) == ("key", StoppedError)
    return str(error)


def _ask() -> ForwardRequest:
    ask = AskRequest(id="r-1", question="q", stream=True)
    return ForwardRequest(agent_name="a", request=ask)


class TestToAnAgent:
    """An ask, feedback and a request for a route of the agent's own all go the same way."""

    def test_every_chunk_of_the_agents_reply_goes_to_the_caller(self, web, hub):
        """The hub waits for each no longer than the server's caller does."""
        reply = [
            AskProgress(id="r-1", name="model_call"),
            AskResponse(id="r-1", response="hello", session="s-1"),
        ]
        hub.forward.return_value = iter(reply)
        req = _ask()

        assert _answer(web, req) == reply
        hub.forward.assert_called_once_with("a", req.request, RESPONSE_TIMEOUT)

    def test_one_that_does_not_answer_over_http_is_not_asked(self, web, hub):
        hub.registry.get.return_value.http = False

        [reply] = _answer(web, _ask())

        assert (reply.id, reply.status) == ("r-1", 404)
        assert reply.error == "agent a does not answer over HTTP: it has no HTTPTrait"
        hub.forward.assert_not_called()

    def test_a_caller_that_leaves_ends_the_agents_reply(self, web, hub):
        """The bus is told, as the reply is closed: nothing reads its further chunks."""
        closed = MagicMock()

        def steps():
            try:
                while True:
                    yield AskProgress(id="r-1", name="model_call")
            finally:
                closed()

        hub.forward.return_value = steps()

        assert len(_answer(web, _ask(), caller_leaves=True)) == 1
        closed.assert_called_once_with()

    def test_an_unknown_agent_is_not_found(self, web, hub):
        hub.registry.get.return_value = None
        hub.forward.side_effect = KeyError("Agent not found: a")

        assert _answer(web, _ask()) == [NOT_FOUND]

    def test_a_failure_while_the_agent_replies_is_its_last_chunk(self, web, hub):
        def failing():
            yield AskProgress(id="r-1", name="model_call")
            raise TimeoutError("no reply")

        hub.forward.return_value = failing()

        replies = _answer(web, _ask())

        assert replies[-1] == BusResponse(id="r-1", success=False, error="no reply")


class TestOtherRequests:
    @pytest.mark.parametrize("request_", [GetAgentRequest, StopAgentRequest])
    def test_an_unknown_agent_is_not_found(self, web, hub, request_):
        hub.registry.get.return_value = None
        hub.stop_agent.side_effect = KeyError("a")

        assert _answer(web, request_(id="r-1", agent_name="a")) == [NOT_FOUND]

    def test_a_stop_is_answered_once_the_agent_has_ended(self, web, hub):
        request = StopAgentRequest(id="r-1", agent_name="a")

        assert _answer(web, request) == [StopAgentResponse(id="r-1", name="a", status="stopped")]
        hub.stop_agent.assert_called_once_with("a")

    def test_an_unexpected_failure_is_logged_and_not_told(self, web, hub):
        hub.stop_agent.side_effect = failure = RuntimeError("secret")
        inbox = MagicMock()

        web._answer(inbox, "key", StopAgentRequest(id="r-1", agent_name="a"))

        inbox.reply.assert_called_once_with("key", FAILED)
        assert web._lg.error.call_args.kwargs["extra"] == {"exception": failure}


class TestTheStop:
    def test_who_waits_for_a_request_that_it_ends_is_told(self, web, hub):
        hub.forward.side_effect = StoppedError("task 7 is stopped")
        inbox = MagicMock()

        web._answer(inbox, "key", _ask())

        assert _told(inbox) == "the server is stopping"

    def test_no_request_starts_any_more(self, web):
        web.finalize()
        inbox = MagicMock()

        web._start(inbox, "key", MgmtHealthRequest(id="r-1"))

        web._requests.spawn.assert_not_called()
        assert _told(inbox) == "the server is stopping"

    def test_a_request_that_a_cancel_keeps_from_starting_is_refused(self, web):
        """The runtime's end cancels the task before the service's own stop begins."""
        web._requests.spawn.side_effect = StoppedError("the parent is stopped")
        inbox = MagicMock()

        web._start(inbox, "key", MgmtHealthRequest(id="r-1"))

        assert _told(inbox) == "the server is stopping"

    def test_the_web_server_runs_until_the_requests_have_ended(self, web):
        order = MagicMock()
        for name in ("_requests", "_services", "_taking"):
            order.attach_mock(getattr(web, name), name)

        web.finalize()

        joins = [name for name, *_ in order.mock_calls if name.endswith(".join")]
        assert joins == [
            "_requests.join",
            "_requests.cancel().join",
            "_services.cancel().join",
            "_taking.cancel().join",
        ]
        web._requests.join.assert_called_once_with(3.0)
        web._lg.warning.assert_not_called()

    def test_requests_past_its_limit_are_given_up(self, web):
        web._requests = MagicMock(tasks=("one", "two"))
        web._requests.join.return_value = False

        web.finalize()

        web._requests.cancel.assert_called_once_with()
        assert web._lg.warning.call_args.kwargs["extra"] == {"requests": 2}


def test_a_request_that_gets_no_thread_fails_alone(web):
    web._requests.spawn.side_effect = RuntimeError("can't start new thread")
    inbox = MagicMock()

    web._start(inbox, "key", MgmtHealthRequest(id="r-1"))

    inbox.reply.assert_called_once_with("key", FAILED)


class TestTheEndOfTheWebServer:
    """``run()`` returns at a stop, and fails once the web server is down for good."""

    @pytest.fixture
    def server(self, web) -> MagicMock:
        """The web server's first run, after which no other follows."""
        web._server = MagicMock()
        web._services.current.return_value = None
        web.stopping = MagicMock(**{"is_set.return_value": False})
        return web._server

    def test_its_failure_is_raised(self, web, server):
        server.wait.side_effect = OSError("gone")

        with pytest.raises(OSError, match="gone"):
            web.run()

    def test_an_end_without_a_failure_is_one_too(self, web, server):
        with pytest.raises(RuntimeError, match="the web server has ended"):
            web.run()

    def test_the_last_of_its_runs_counts(self, web, server):
        again = MagicMock(**{"wait.side_effect": OSError("again")})
        web._services.current.side_effect = [again, None]

        with pytest.raises(OSError, match="again"):
            web.run()

    def test_a_stop_is_no_failure(self, web, server):
        web._services.current.side_effect = StoppedError("stopped")

        web.run()

        server.wait.assert_not_called()

    def test_a_cancel_that_reaches_the_web_server_first_is_none_either(self, web, server):
        web.stopping.is_set.return_value = True

        web.run()

        server.wait.assert_not_called()

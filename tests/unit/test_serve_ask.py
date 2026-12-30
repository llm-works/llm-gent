# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-gent Authors

"""The gateway's main process answering asks from the HTTP process: the agent's reply, as is."""

from unittest.mock import MagicMock

import pytest

from llm_gent.bus.protocol import AskProgress, AskRequest, AskResponse
from llm_gent.cli.tools.serve import ServeTool
from llm_gent.runtime.server.protocol.management import (
    AskAgentRequest,
    FeedbackAgentRequest,
    FeedbackAgentResponse,
)


pytestmark = pytest.mark.unit

RESPONSE_TIMEOUT = 45.0


def _serve(hub, request, *, caller_leaves: bool = False) -> list:
    """The replies the main process gives to ``request``, the last of them final."""
    inbox = MagicMock()
    inbox.recv.return_value = ("key", request)
    inbox.reply.return_value = not caller_leaves
    is_shutdown = MagicMock(side_effect=[False, True])
    ServeTool()._ipc_loop(hub, inbox, RESPONSE_TIMEOUT, is_shutdown)
    calls = inbox.reply.call_args_list
    assert {c.args[0] for c in calls} == {"key"}
    assert [c.kwargs["final"] for c in calls] == [False] * (len(calls) - 1) + [not caller_leaves]
    return [c.args[1] for c in calls]


def _ask() -> AskAgentRequest:
    return AskAgentRequest(agent_name="a", ask=AskRequest(id="r-1", question="q", stream=True))


class TestServeAsk:
    def test_every_chunk_of_the_agents_reply_goes_to_the_caller(self):
        """The hub waits for each no longer than the server's caller does."""
        reply = [
            AskProgress(id="r-1", name="model_call"),
            AskResponse(id="r-1", response="hello", session="s-1"),
        ]
        hub = MagicMock()
        hub.forward.return_value = iter(reply)
        req = _ask()

        assert _serve(hub, req) == reply
        hub.forward.assert_called_once_with("a", req.ask, RESPONSE_TIMEOUT)

    def test_a_caller_that_leaves_ends_the_agents_reply(self):
        """The bus is told, as the reply is closed: nothing reads its further chunks."""
        closed = MagicMock()

        def steps():
            try:
                while True:
                    yield AskProgress(id="r-1", name="model_call")
            finally:
                closed()

        hub = MagicMock()
        hub.forward.return_value = steps()

        assert len(_serve(hub, _ask(), caller_leaves=True)) == 1
        closed.assert_called_once_with()

    def test_an_unknown_agent_is_not_found(self):
        hub = MagicMock()
        hub.forward.side_effect = KeyError("Agent not found: a")

        [reply] = _serve(hub, _ask())

        assert (reply.id, reply.success, reply.error) == ("r-1", False, "Agent not found: a")

    def test_a_failure_while_the_agent_replies_is_its_last_chunk(self):
        def failing():
            yield AskProgress(id="r-1", name="model_call")
            raise TimeoutError("no reply")

        hub = MagicMock()
        hub.forward.return_value = failing()

        replies = _serve(hub, _ask())

        assert replies[-1] == AskResponse(id="r-1", success=False, error="no reply")


def test_feedback_waits_no_longer_for_the_agent_than_its_caller_does():
    hub, inbox = MagicMock(), MagicMock()
    inbox.recv.return_value = ("key", FeedbackAgentRequest(id="r-1", agent_name="a", message="ok"))

    ServeTool()._ipc_loop(hub, inbox, RESPONSE_TIMEOUT, MagicMock(side_effect=[False, True]))

    hub.feedback.assert_called_once_with("a", "ok", timeout=RESPONSE_TIMEOUT)
    inbox.reply.assert_called_once_with("key", FeedbackAgentResponse(id="r-1"))
